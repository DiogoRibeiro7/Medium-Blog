"""Adaptive kernel selection for LGT; alignment versus independent fidelity.

Fit-only geometry selects each adaptive step. A separate validation sample
selects checkpoints. Independent discrimination blocks are diagnostics only.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from flow import Geometry, Lift, Step, energy, geometry, moments, rbf

Array = NDArray[np.float64]
Process = Literal['Gaussian', 'Mixture']
Row = dict[str, str | int | float]
PROCESSES = ('Gaussian', 'Mixture')
DIMS, SEEDS = (2, 8), (11, 23, 37, 51, 79)
WIDTHS, BUDGETS = (.2, .5, 1., 2., 4.), (4, 8, 12)
N, N_VAL, N_TEST, N_FIT, N_PROBE, RELEASE = 256, 512, 512, 192, 256, 256
RANK, RIDGE = 24, 1e-3
BLOCKS, BLOCK_N = 24, 32
MODE_MASS = float(.85*ndtr(-1.5/.45)+.15*ndtr(2.5/.55))
FIXED = tuple(f'Fixed {w:g}' for w in WIDTHS)
ADAPTIVE = ('Ratio', 'Guarded ratio', 'Projected power')
PATHS = (*FIXED, 'Annealed LGT', 'Annealed mean-only', *ADAPTIVE)
CONTROLS = ('Gaussian', 'GMM', 'KDE', 'Oracle')


def simulate(process: Process, rng: np.random.Generator, n: int, d: int) -> Array:
    """Gaussian control or asymmetric curved mixture plus nuisance coordinates."""
    if process not in PROCESSES or n < 1 or d < 2:
        raise ValueError('Invalid simulation configuration')
    z = rng.normal(size=(n, d))
    if process == 'Gaussian':
        z[:,1] = .65*z[:,0]+.75*z[:,1]
        return z
    x = np.where(rng.random(n)<.15, 2.5+.55*z[:,0], -1.5+.45*z[:,0])
    z[:,1] = .45*x*x+.30*z[:,1]
    z[:,0] = x
    return z


def discrimination_blocks(process: Process, rng: np.random.Generator, d: int,
                          mu: Array, sd: Array) -> tuple[Array, Array, Array]:
    """Independent target reference, null and alternative blocks.

    The alternative replaces coordinate two by an independent population draw
    of that coordinate; all one-coordinate marginals are preserved.
    """
    n = BLOCKS*BLOCK_N
    ref, null, alt, independent = (simulate(process,rng,n,d) for _ in range(4))
    alt[:,1] = independent[:,1]
    def scale(v: Array) -> Array:
        return ((v-mu)/sd).reshape(BLOCKS,BLOCK_N,d)
    return scale(ref),scale(null),scale(alt)


def discrimination(lift: Lift, blocks: tuple[Array,Array,Array]) -> tuple[float,float,float]:
    """Finite feature MMD V-statistic on independent reference/query blocks.

    Shared reference within each pair makes this a descriptive ranking
    diagnostic, not an independent-row hypothesis test.
    """
    def feature_means(x: Array) -> Array:
        z = rbf(x.reshape(-1,x.shape[-1]),lift.landmarks,lift.sigma) @ lift.basis
        return z.reshape(len(x),x.shape[1],-1).mean(axis=1)
    ref, null, alt = map(feature_means,blocks)
    s0 = np.sum((null-ref)**2,axis=1); s1 = np.sum((alt-ref)**2,axis=1)
    auc = roc_auc_score(np.r_[np.zeros(len(s0)),np.ones(len(s1))],np.r_[s0,s1])
    return float(auc),float(s0.mean()),float(s1.mean())


@dataclass(frozen=True)
class Candidate:
    """One width's field, geometry and objective at the current fitted cloud."""
    width: float
    lift: Lift
    field: Step
    geom: Geometry


def build_candidate(train: Array, landmarks: Array, x: Array, scale: float,
                    width: float, mean_only: bool) -> Candidate:
    """Construct the field and fit-only alignment statistic."""
    lift = Lift.build(train,landmarks,scale*width,RIDGE)
    field = lift.field(x,mean_only)
    return Candidate(width,lift,field,geometry(field,x))


def select_candidate(candidates: list[Candidate], policy: str) -> Candidate:
    """Geometry-only selection; never uses validation/discrimination/test scores."""
    if not candidates or policy not in ADAPTIVE:
        raise ValueError('Unknown policy or empty candidate set')
    if policy == 'Projected power':
        return max(candidates,key=lambda c:(c.geom.projected,-c.width))
    eligible = candidates
    if policy == 'Guarded ratio':
        limit = .5*max(c.geom.desired for c in candidates)
        eligible = [c for c in candidates if c.geom.desired >= limit]
    return max(eligible,key=lambda c:(c.geom.ratio,-c.width))


def requested_width(policy: str, attempt: int) -> float:
    """Prespecified fixed or three-stage annealed schedule."""
    if not 1<=attempt<=BUDGETS[-1]:
        raise ValueError('Invalid attempt')
    if policy.startswith('Fixed '):
        return float(policy.split()[1])
    if policy in ('Annealed LGT','Annealed mean-only'):
        return (1.,.5,.2)[(attempt-1)//4]
    raise ValueError('Unknown fixed policy')


def accept_step(candidate: Candidate, x: Array, mean_only: bool) -> tuple[Step|None,float,float,int]:
    """Backtrack on current representation's finite-feature objective."""
    initial = candidate.lift.objective(x,mean_only)
    v = candidate.field.velocity(x); tau=1.
    for i in range(12):
        after = candidate.lift.objective(x+tau*v,mean_only)
        if after<=initial+1e-12:
            f=candidate.field
            return Step(f.landmarks,f.sigma,f.a,f.c,tau),initial,after,i
        tau *= .5
    return None,initial,initial,12


def evaluate(release: Array, train: Array, test: Array, mu: Array, sd: Array,
             process: Process, close_threshold: float) -> dict[str,float]:
    """Independent global/structured fidelity and separate proximity diagnostics."""
    raw=release*sd+mu
    nn=cdist(release,train).min(axis=1)
    return dict(test_energy=energy(release,test), structured_energy=energy(release[:,:2],test[:,:2]),
                train_energy=energy(release,train), mode_error=abs(float(np.mean(raw[:,0]>0))-(.5 if process=='Gaussian' else MODE_MASS)),
                close=float(np.mean(nn<close_threshold)),exact=float(np.mean(nn<=1e-10)))


def gmm_sample(model: GaussianMixture,rng: np.random.Generator,n: int) -> Array:
    """Draw independent records from the selected full-covariance mixture."""
    ids=rng.choice(model.n_components,size=n,p=model.weights_)
    out=np.empty((n,model.means_.shape[1]))
    for i,(m,s) in enumerate(zip(model.means_,model.covariances_)):
        mask=ids==i; out[mask]=rng.multivariate_normal(m,s,int(mask.sum()))
    return out


def fit_gmm(train: Array,val: Array,seed: int) -> tuple[GaussianMixture,Array]:
    """Select components using validation energy, independent of final draws."""
    candidates=[]
    for k in (1,2,4,8):
        model=GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,
                              n_init=3,max_iter=400,random_state=seed).fit(train)
        if not model.converged_: raise RuntimeError(f'GMM {k} did not converge')
        probe=gmm_sample(model,np.random.default_rng(seed+1),N_PROBE)
        candidates.append((energy(probe,val),k,model,probe))
    _,_,model,probe=min(candidates,key=lambda v:v[:2])
    return model,probe


def kde_sample(train: Array,rng: np.random.Generator,n: int,h: float) -> Array:
    """Sample Gaussian kernel estimator with a fixed isotropic bandwidth."""
    return train[rng.integers(len(train),size=n)]+h*rng.normal(size=(n,train.shape[1]))


def choose(rows: list[Row], policy: str) -> Row:
    """Validation-only checkpoint selection, with zero and fixed-grid options."""
    candidates=[r for r in rows if r['method']=='Gaussian' or r['method']==policy or
                (policy=='Fixed best' and r['method'] in FIXED)]
    return min(candidates,key=lambda r:(float(r['validation_energy']),int(r['attempts']),str(r['method'])))


def run() -> tuple[list[Row],list[Row],list[Row],list[Row]]:
    """Fresh independent groups; common data, particles and landmarks within each."""
    rows: list[Row]=[]; selected: list[Row]=[]; logs: list[Row]=[]; initial: list[Row]=[]
    for process,d,seed in product(PROCESSES,DIMS,SEEDS):
        ss=np.random.SeedSequence([20261208,1101,PROCESSES.index(process),d,seed])
        rng,land_rng,disc_rng,kde_rng=(np.random.default_rng(s) for s in ss.spawn(4))
        train,val,test,oracle=(simulate(process,rng,n,d) for n in (N,N_VAL,N_TEST,RELEASE))
        mu,sd=train.mean(axis=0),train.std(axis=0)
        blocks=discrimination_blocks(process,disc_rng,d,mu,sd)
        train,val,test,oracle=((x-mu)/sd for x in (train,val,test,oracle))
        scale=float(np.median(pdist(train))); m,s=moments(train,1e-5)
        fit,probe,release=(rng.multivariate_normal(m,s,n) for n in (N_FIT,N_PROBE,RELEASE))
        landmarks=[train[land_rng.choice(N,RANK,replace=False)] for _ in range(BUDGETS[-1])]
        close_threshold=float(np.quantile(cdist(val,train).min(axis=1),.05))
        ids=dict(process=process,dimension=d,seed=seed)
        # Diagnostics are precomputed but never passed to selection.
        disc={(i,w):discrimination(Lift.build(train,l,scale*w,RIDGE),blocks)
              for i,l in enumerate(landmarks,1) for w in WIDTHS}
        group: list[Row]=[]
        def record(method: str, setting: str, attempts: int, z: Array, y: Array, history: list[Row]) -> None:
            avg=lambda k:float(np.mean([float(r[k]) for r in history])) if history else 0.
            desired=sum(float(r['desired']) for r in history)
            group.append(dict(**ids,method=method,setting=setting,attempts=attempts,
                accepted=sum(int(r['accepted']) for r in history),candidate_evaluations=sum(int(r['candidates']) for r in history),
                mean_width=avg('width'),mean_ratio=avg('ratio'),pooled_ratio=sum(float(r['projected']) for r in history)/desired if desired>1e-14 else 0.,
                mean_desired=avg('desired'),mean_projected=avg('projected'),mean_disc_auc=avg('disc_auc'),
                validation_energy=energy(z,val),**evaluate(y,train,test,mu,sd,process,close_threshold)))
        record('Gaussian','fixed',0,probe,release,[])
        model,gp=fit_gmm(train,val,seed)
        record('GMM',str(model.n_components),0,gp,gmm_sample(model,np.random.default_rng(seed+2),RELEASE),[])
        kseed=int(kde_rng.integers(2**32-1))
        h=min((.10,.20,.40,.80),key=lambda h:energy(kde_sample(train,np.random.default_rng(kseed),N_PROBE,h),val))
        record('KDE',f'{h:g}',0,kde_sample(train,np.random.default_rng(kseed),N_PROBE,h),kde_sample(train,kde_rng,RELEASE,h),[])
        record('Oracle','known',0,(simulate(process,rng,N_PROBE,d)-mu)/sd,oracle,[])
        for w in WIDTHS:
            c=build_candidate(train,landmarks[0],fit,scale,w,False)
            da,d0,d1=disc[1,w]
            initial.append(dict(**ids,width=w,desired=c.geom.desired,projected=c.geom.projected,ratio=c.geom.ratio,
                                objective=c.lift.objective(fit,False),disc_auc=da,disc_null=d0,disc_alt=d1))
        for policy in PATHS:
            x,z,y=fit.copy(),probe.copy(),release.copy(); history: list[Row]=[]
            mean_only=policy=='Annealed mean-only'
            for i,l in enumerate(landmarks,1):
                widths=WIDTHS if policy in ADAPTIVE else (requested_width(policy,i),)
                candidates=[build_candidate(train,l,x,scale,w,mean_only) for w in widths]
                chosen=select_candidate(candidates,policy) if policy in ADAPTIVE else candidates[0]
                step,before,after,backtracks=accept_step(chosen,x,mean_only)
                if step is not None:
                    x,z,y=step.apply(x),step.apply(z),step.apply(y)
                da,d0,d1=disc[i,chosen.width]
                row=dict(**ids,method=policy,attempt=i,width=chosen.width,candidates=len(candidates),
                         desired=chosen.geom.desired,projected=chosen.geom.projected,ratio=chosen.geom.ratio,
                         objective_before=before,objective_after=after,accepted=int(step is not None),
                         tau=step.tau if step is not None else 0.,backtracks=backtracks,
                         disc_auc=da,disc_null=d0,disc_alt=d1)
                history.append(row); logs.append(row)
                if i in BUDGETS: record(policy,'path',i,z,y,history)
        for policy in (*PATHS,'Fixed best'):
            selected.append(dict(requested=policy,**choose(group,policy)))
        rows.extend(group)
        print(f'{process} d={d} seed={seed}: {len(group)} rows, {len(PATHS)*BUDGETS[-1]} attempted steps',flush=True)
    return rows,selected,logs,initial


def write(path: Path,rows: list[Row]) -> None:
    """Write stable numerical evidence without timing or nondeterministic metadata."""
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.10g}' if isinstance(v,float) else v for k,v in row.items()})


def summary(rows: list[Row], selected: list[Row], logs: list[Row], initial: list[Row]) -> None:
    """Five-seed means; no inference from dependent step/configuration rows."""
    metrics=('test_energy','structured_energy','mode_error','close','mean_ratio','mean_desired','mean_projected','mean_disc_auc','mean_width')
    for p,d in product(PROCESSES,DIMS):
        print(f'\n{p} d={d}: terminal geometry and fidelity')
        print(f'{"method":22s} '+' '.join(f'{k:>17s}' for k in metrics))
        for method in (*CONTROLS,*PATHS):
            a=[r for r in rows if r['process']==p and r['dimension']==d and r['method']==method and r['attempts']==(0 if method in CONTROLS else BUDGETS[-1])]
            print(f'{method:22s} '+' '.join(f'{np.mean([float(r[k]) for r in a]):17.6g}' for k in metrics))
        print('  validation-selected: method, mean test/structured/sign error, chosen attempts (five seeds)')
        for policy in ('Fixed best','Annealed LGT','Annealed mean-only',*ADAPTIVE):
            a=[r for r in selected if r['process']==p and r['dimension']==d and r['requested']==policy]
            print(f'  {policy:22s} '+ '/'.join(f'{np.mean([float(r[k]) for r in a]):.6g}' for k in ('test_energy','structured_energy','mode_error'))+'; '+','.join(str(r['attempts']) for r in a))
        print('  initial width candidates: width, ratio / desired / projected / discrimination AUC')
        for w in WIDTHS:
            a=[r for r in initial if r['process']==p and r['dimension']==d and r['width']==w]
            print(f'  {w:g}: '+' / '.join(f'{np.mean([float(r[k]) for r in a]):.6g}' for k in ('ratio','desired','projected','disc_auc')))
    print(f'\nAttempt rows={len(logs)}; rejected updates={sum(1-int(r["accepted"]) for r in logs)}; backtracks={sum(int(r["backtracks"]) for r in logs)}')


def figures(rows: list[Row],selected: list[Row],logs: list[Row],initial: list[Row],out: Path) -> None:
    """Four original figures; no inference from repeated step-level measurements."""
    out.mkdir(exist_ok=True)
    policies=('Annealed LGT','Annealed mean-only',*ADAPTIVE)
    labels=('Anneal','Mean','Ratio','Guard','Power')
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for ax,(p,d) in zip(axes.flat,product(PROCESSES,DIMS)):
        a=[r for r in initial if r['process']==p and r['dimension']==d]
        ax2=ax.twinx()
        ax.plot(WIDTHS,[np.mean([float(r['ratio']) for r in a if r['width']==w]) for w in WIDTHS],'-o',label='Weighted ratio')
        ax.plot(WIDTHS,[np.mean([float(r['disc_auc']) for r in a if r['width']==w]) for w in WIDTHS],':^',color='tab:green',label='Discrimination AUC')
        ax2.plot(WIDTHS,[np.mean([float(r['desired']) for r in a if r['width']==w]) for w in WIDTHS],'--s',color='tab:orange',label='Desired power')
        ax.set(xscale='log',title=f'{p}, d={d}',xlabel='Bandwidth / median distance',ylabel='Ratio / AUC',ylim=(0,1.02))
        ax.set_xticks(WIDTHS,[f'{w:g}' for w in WIDTHS]); ax.minorticks_off()
        ax2.set(yscale='log',ylabel='Desired power');ax.grid(alpha=.2)
        if ax is axes[0,0]:
            lines, labels1=ax.get_legend_handles_labels(); lines2, labels2=ax2.get_legend_handles_labels()
            ax.legend(lines+lines2,labels1+labels2,loc='lower right',fontsize=7)
    fig.savefig(out/'alignment-scale.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for ax,(p,d) in zip(axes.flat,product(PROCESSES,DIMS)):
        a=[r for r in logs if r['process']==p and r['dimension']==d]
        for m,l in zip(policies,labels):
            ax.plot(range(1,13),[np.mean([float(r['width']) for r in a if r['method']==m and r['attempt']==i]) for i in range(1,13)],marker='.',label=l)
        ax.set(title=f'{p}, d={d}',xlabel='Attempt',ylabel='Mean width multiplier',ylim=(0,4.2));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.savefig(out/'adaptive-widths.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for ax,(p,d) in zip(axes.flat,product(PROCESSES,DIMS)):
        a=[r for r in rows if r['process']==p and r['dimension']==d and r['attempts']==12]
        for m,l in zip(policies,labels):
            b=[r for r in a if r['method']==m]
            ax.scatter([float(r['mean_ratio']) for r in b],[float(r['structured_energy']) for r in b],label=l,s=26)
        ax.set(title=f'{p}, d={d}',xlabel='Mean selected-step lifting ratio',ylabel='Held-out structured energy');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.savefig(out/'alignment-fidelity.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    for ax,(p,d) in zip(axes.flat,product(PROCESSES,DIMS)):
        a=[r for r in rows if r['process']==p and r['dimension']==d and r['method'] in CONTROLS]
        b=[r for r in selected if r['process']==p and r['dimension']==d]
        items=[(m,[r for r in a if r['method']==m]) for m in CONTROLS]+[(m,[r for r in b if r['requested']==m]) for m in ('Fixed best',*policies)]
        for j,(m,v) in enumerate(items):
            z=[float(r['test_energy']) for r in v];ax.scatter([j]*len(z),z,s=16,alpha=.7);ax.hlines(np.mean(z),j-.22,j+.22)
        ax.set(title=f'{p}, d={d}',ylabel='Held-out energy');ax.set_xticks(range(len(items)),['Gauss','GMM','KDE','Oracle','Fixed best',*labels],rotation=45,ha='right');ax.grid(alpha=.2)
    fig.savefig(out/'validation-fidelity.png',dpi=130);plt.close(fig)


def main() -> None:
    rows,selected,logs,initial=run();out=Path(__file__).parent
    for name,records in [('results.csv',rows),('selected.csv',selected),('steps.csv',logs),('initial.csv',initial)]:write(out/name,records)
    summary(rows,selected,logs,initial);figures(rows,selected,logs,initial,out/'figures')
    from figures_print import print_figures
    print_figures(rows, selected, logs, initial, out/'figures'/'print', processes=PROCESSES, dims=DIMS, widths=WIDTHS,
                  adaptive=ADAPTIVE, controls=CONTROLS)


if __name__=='__main__': main()
