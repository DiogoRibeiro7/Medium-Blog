"""Factorial generalisation and memorisation benchmark for finite LGT.

All observations are simulated. Candidate selection uses validation energy only.
Test outcomes for the full grid are reported as descriptive sensitivity results.
"""
from __future__ import annotations

import csv
from itertools import combinations, product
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
from flow import checkpoints, energy, moments

Array = NDArray[np.float64]
Process = Literal['Gaussian', 'Mixture']
Row = dict[str, str | int | float]
PROCESSES = ('Gaussian', 'Mixture')
SEEDS = (11,23,37,51,79)
SIZES, DIMS = (128,512), (2,8)
RIDGES, RANKS, WIDTHS = (1e-5,1e-2), (12,32), (.35,1.)
BUDGETS = (4,8,16)
N_FIT, N_PROBE, N_RELEASE, N_VAL, N_TEST = 192,256,256,512,512
FAMILIES = ('Mean-only','LGT')
CONTROLS = ('Gaussian','KDE','Bootstrap','Oracle')
METRICS = ('test_energy','train_energy','matched_test_energy','gap','mode_error','close','exact','mia_auc')
MODE_MASS = .85*ndtr(-1.5/.45)+.15*ndtr(2.5/.55)


def simulate(process: Process, rng: np.random.Generator, n: int, d: int) -> Array:
    """Gaussian control or nonlinear mixture, with independent nuisance dimensions."""
    if process not in PROCESSES or n < 1 or d < 2:
        raise ValueError('Invalid simulation configuration')
    z = rng.normal(size=(n,d))
    if process == 'Gaussian':
        z[:,1] = .65*z[:,0]+.75*z[:,1]
        return z
    rare = rng.random(n)<.15
    x = np.where(rare,2.5+.55*z[:,0],-1.5+.45*z[:,0])
    z[:,1] = .45*x*x+.30*z[:,1]
    z[:,0] = x
    return z


def evaluate(release: Array, train: Array, test: Array,
             mu: Array, sd: Array, process: Process, close_threshold: float) -> dict[str,float]:
    """Separate independent fidelity, matched-size gap, sign mass and disclosure.

    Fixed-size test energy compares 256 generated against 512 test points.
    Matched-size energy uses n training or n independent test points so the gap
    does not confound the number of points in the comparison sample.
    """
    if len(test)<len(train) or len(release)<2:
        raise ValueError('Insufficient evaluation samples')
    te = energy(release,test)
    tr = energy(release,train)
    mt = energy(release,test[:len(train)])
    to_train = cdist(release,train)
    nn = to_train.min(axis=1)
    # Balanced member/nonmember attack on a fixed released table.
    member = -to_train.min(axis=0)
    nonmember = -cdist(test[:len(train)],release).min(axis=1)
    labels = np.r_[np.ones(len(member)),np.zeros(len(nonmember))]
    raw = release*sd+mu
    target = .5 if process=='Gaussian' else float(MODE_MASS)
    return dict(test_energy=te,train_energy=tr,matched_test_energy=mt,gap=mt-tr,
        mode_error=abs(float(np.mean(raw[:,0]>0))-target),
        close=float(np.mean(nn<close_threshold)),exact=float(np.mean(nn<=1e-10)),
        mia_auc=float(roc_auc_score(labels,np.r_[member,nonmember])))


def kde_sample(train: Array, rng: np.random.Generator, n: int, h: float) -> Array:
    """Sample a training point plus independent isotropic Gaussian noise."""
    if h<=0: raise ValueError('Bandwidth must be positive')
    return train[rng.integers(len(train),size=n)]+h*rng.normal(size=(n,train.shape[1]))


def choose(rows: list[Row], family: str, final_only: bool) -> Row:
    """Validation-only choice; zero-step Gaussian is eligible only for early selection."""
    candidates = [r for r in rows if r['family']==family and
                  (not final_only or r['attempts']==BUDGETS[-1])]
    if not final_only:
        candidates += [r for r in rows if r['family']=='Gaussian']
    # Stable pre-specified tie breaking: shorter paths, smaller rank, then row order.
    return min(candidates,key=lambda r:(float(r['validation_energy']),int(r['attempts']),int(r['rank'])))


def run() -> tuple[list[Row],list[Row]]:
    """Complete factorial design, paired fields and independent evaluation."""
    rows: list[Row]=[]; selected: list[Row]=[]
    for process, d, n, seed in product(PROCESSES,DIMS,SIZES,SEEDS):
        base = np.random.SeedSequence([20261208,PROCESSES.index(process),d,n,seed])
        rng,landmarks,kde_rng,boot_rng = [np.random.default_rng(s) for s in base.spawn(4)]
        train,val,test,oracle = (simulate(process,rng,size,d) for size in (n,N_VAL,N_TEST,N_RELEASE))
        mu,sd=train.mean(axis=0),train.std(axis=0)
        train,val,test,oracle=((a-mu)/sd for a in (train,val,test,oracle))
        m,s=moments(train,1e-5)
        fitted,probe,release=(rng.multivariate_normal(m,s,size) for size in (N_FIT,N_PROBE,N_RELEASE))
        perms=np.stack([landmarks.permutation(n) for _ in range(BUDGETS[-1])])
        scale=float(np.median(pdist(train)))
        close_threshold=float(np.quantile(cdist(val,train).min(axis=1),.05))
        group: list[Row]=[]
        def record(family: str, rank: int, ridge: float, width: float, attempts: int,
                   p: Array, y: Array, accepted: int=0, backtracks: int=0,
                   max_velocity: float=0.) -> None:
            group.append(dict(process=process,dimension=d,n_train=n,seed=seed,family=family,
                rank=rank,ridge=ridge,width=width,attempts=attempts,accepted=accepted,
                backtracks=backtracks,max_velocity=max_velocity,validation_energy=energy(p,val),
                **evaluate(y,train,test,mu,sd,process,close_threshold)))
        record('Gaussian',0,0.,0.,0,probe,release)
        # KDE's candidate noise is paired; selection does not use privacy metrics.
        kseed=int(kde_rng.integers(2**32-1))
        h=min((.10,.20,.40,.80),key=lambda h:energy(kde_sample(train,np.random.default_rng(kseed),N_PROBE,h),val))
        record('KDE',0,0.,h,0,kde_sample(train,np.random.default_rng(kseed),N_PROBE,h),kde_sample(train,kde_rng,N_RELEASE,h))
        record('Bootstrap',0,0.,0.,0,train[boot_rng.integers(n,size=N_PROBE)],train[boot_rng.integers(n,size=N_RELEASE)])
        # Oracle has independent probe and release; not a tuning candidate.
        record('Oracle',0,0.,0.,0,(simulate(process,rng,N_PROBE,d)-mu)/sd,oracle)
        for family in FAMILIES:
            # Ridge has no role in the mean-only objective or velocity; do not duplicate it.
            for rank,ridge,width in product(RANKS,RIDGES if family=='LGT' else (RIDGES[0],),WIDTHS):
                for budget,cp in checkpoints(train,fitted,probe,release,perms,rank,scale*width,ridge,family=='Mean-only',BUDGETS).items():
                    record(family,rank,ridge,width,budget,cp.probe,cp.release,cp.accepted,cp.backtracks,cp.max_velocity)
        for family in FAMILIES:
            for policy in ('early','terminal'):
                chosen=choose(group,family,policy=='terminal')
                selected.append(dict(policy=policy,requested_family=family,**chosen))
        rows.extend(group)
        print(f'{process} d={d} n={n} seed={seed}: {len(group)} rows',flush=True)
    return rows,selected


def write(path: Path,rows: list[Row]) -> None:
    """Stable numeric CSV, no machine-dependent timestamps."""
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.10g}' if isinstance(v,float) else v for k,v in row.items()})


def factorial_effects(rows: list[Row]) -> list[Row]:
    """Paired high-minus-low contrasts, averaged over the remaining factors.

    For interactions the sign is the product of the component factor signs.
    A two-factor contrast is half the usual difference of differences. The
    eight LGT cells must be present in each process/size/dimension/seed/budget.
    """
    factors = {'ridge': RIDGES, 'rank': RANKS, 'width': WIDTHS}
    metrics = ('test_energy','train_energy','gap','mode_error','close','mia_auc')
    out: list[Row] = []
    for p,d,n,seed,budget in product(PROCESSES,DIMS,SIZES,SEEDS,BUDGETS):
        grid=[r for r in rows if r['process']==p and r['dimension']==d
              and r['n_train']==n and r['seed']==seed and r['attempts']==budget
              and r['family']=='LGT']
        if len(grid)!=8 or len({tuple(r[k] for k in factors) for r in grid})!=8:
            raise ValueError('Incomplete factorial grid')
        for order in (1,2,3):
            for names in combinations(factors,order):
                signs=np.array([np.prod([1. if r[k]==factors[k][1] else -1.
                                        for k in names]) for r in grid])
                out.append(dict(process=p,dimension=d,n_train=n,seed=seed,attempts=budget,
                                contrast='*'.join(names),**{k:float(np.dot(signs,[r[k] for r in grid])/4)
                                                           for k in metrics}))
    return out


def summarize(rows: list[Row],selected: list[Row]) -> None:
    """Seed-level descriptive means; terminal factorial contrasts and selected policies."""
    for p,d,n in product(PROCESSES,DIMS,SIZES):
        print(f'\n{p}, d={d}, n={n}: five-seed means')
        print(f'{"model/policy":22s} '+ ' '.join(f'{k:>11s}' for k in METRICS))
        for family in (*CONTROLS,*FAMILIES):
            for policy in (('early','terminal') if family in FAMILIES else ('fixed',)):
                a=([r for r in selected if r['process']==p and r['dimension']==d and r['n_train']==n and r['requested_family']==family and r['policy']==policy]
                   if family in FAMILIES else [r for r in rows if r['process']==p and r['dimension']==d and r['n_train']==n and r['family']==family])
                print(f'{family+"/"+policy:22s} '+ ' '.join(f'{np.mean([float(r[k]) for r in a]):11.6f}' for k in METRICS))
        grid=[r for r in rows if r['process']==p and r['dimension']==d and r['n_train']==n and r['family']=='LGT' and r['attempts']==16]
        for factor,levels in [('ridge',RIDGES),('rank',RANKS),('width',WIDTHS)]:
            values=[]
            for v in levels:
                a=[r for r in grid if r[factor]==v]
                values.append('/'.join(f'{np.mean([float(r[k]) for r in a]):.5f}' for k in ('test_energy','gap','mia_auc')))
            print(f'  terminal {factor} {levels}: '+ ' vs '.join(values)+' (test/gap/AUC)')
        chosen=[r for r in selected if r['process']==p and r['dimension']==d and r['n_train']==n and r['requested_family']=='LGT' and r['policy']=='early']
        print('  selected LGT early attempts: '+', '.join(str(r['attempts']) for r in chosen))


def figures(rows: list[Row], selected: list[Row], out: Path) -> None:
    """Original figures for sensitivity, selection and fidelity/disclosure tradeoffs."""
    out.mkdir(exist_ok=True)
    # Average over all balanced rank/width cells and seeds (not independent replicates).
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    for i,d in enumerate(DIMS):
        for j,n in enumerate(SIZES):
            ax=axes[i,j]; a=[r for r in rows if r['process']=='Mixture' and r['dimension']==d and r['n_train']==n and r['family']=='LGT']
            for ridge in RIDGES:
                for metric,style in [('train_energy','--'),('matched_test_energy','-')]:
                    ax.plot(BUDGETS,[np.mean([float(r[metric]) for r in a if r['ridge']==ridge and r['attempts']==k]) for k in BUDGETS],style,marker='o',label=f'{ridge:g} {metric}')
            ax.set(title=f'Mixture: d={d}, n={n}',xlabel='Attempted steps',ylabel='Matched-size energy');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.savefig(out/'generalisation-paths.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout='constrained')
    for i,d in enumerate(DIMS):
        for j,n in enumerate(SIZES):
            ax=axes[i,j]; a=[r for r in rows if r['process']=='Mixture' and r['dimension']==d and r['n_train']==n and r['family']=='LGT' and r['attempts']==16]
            for ridge in RIDGES:
                b=[r for r in a if r['ridge']==ridge]
                ax.scatter([float(r['test_energy']) for r in b],[float(r['mia_auc']) for r in b],label=f'ridge={ridge:g}',s=16,alpha=.65)
            ax.axhline(.5,ls='--',lw=1);ax.set(title=f'd={d}, n={n}',xlabel='Held-out energy',ylabel='Distance attack AUC');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.savefig(out/'fidelity-disclosure.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12,5.6),layout='constrained')
    labels=['Gauss','KDE','Copy','Oracle','Mean E','Mean T','LGT E','LGT T']
    for i,p in enumerate(PROCESSES):
        for j,(d,n) in enumerate(product(DIMS,SIZES)):
            ax=axes[i,j]
            for k,(fam,pol) in enumerate([(f,'fixed') for f in CONTROLS]+[(f,pol) for f in FAMILIES for pol in ('early','terminal')]):
                a=([r for r in rows if r['process']==p and r['dimension']==d and r['n_train']==n and r['family']==fam] if pol=='fixed' else [r for r in selected if r['process']==p and r['dimension']==d and r['n_train']==n and r['requested_family']==fam and r['policy']==pol])
                v=[float(r['test_energy']) for r in a];ax.scatter([k]*len(v),v,s=13,alpha=.65);ax.hlines(np.mean(v),k-.23,k+.23)
            ax.set(title=f'{p}: d={d}, n={n}',ylabel='Held-out energy');ax.set_xticks(range(len(labels)),labels,rotation=65,ha='right');ax.grid(alpha=.2)
    fig.savefig(out/'validation-selection.png',dpi=130);plt.close(fig)
    # Balanced within-seed factor effects at the terminal checkpoint.
    effects=factorial_effects(rows)
    contrasts=('ridge','rank','width','ridge*rank','ridge*width','rank*width','ridge*rank*width')
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
    for i,metric in enumerate(('test_energy','mia_auc')):
        for j,p in enumerate(PROCESSES):
            ax=axes[i,j]; cells=list(product(DIMS,SIZES))
            a=np.array([[np.mean([float(r[metric]) for r in effects if r['process']==p and r['dimension']==d
                                  and r['n_train']==n and r['attempts']==16 and r['contrast']==c])
                         for c in contrasts] for d,n in cells])
            limit=max(float(np.max(abs(a))),1e-12)
            im=ax.imshow(a,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
            ax.set(title=f'{p}: {metric} contrast',xticks=range(len(contrasts)),xticklabels=contrasts,
                   yticks=range(len(cells)),yticklabels=[f'd={d}, n={n}' for d,n in cells])
            ax.tick_params(axis='x',rotation=40)
            for yi in range(len(cells)):
                for xi in range(len(contrasts)):
                    ax.text(xi,yi,f'{a[yi,xi]:+.3f}',ha='center',va='center',fontsize=7,
                            color='white' if abs(a[yi,xi])>.65*limit else 'black')
            fig.colorbar(im,ax=ax,shrink=.8)
    fig.savefig(out/'factorial-effects.png',dpi=130);plt.close(fig)


def main() -> None:
    rows,selected=run();out=Path(__file__).parent
    write(out/'results.csv',rows);write(out/'selected.csv',selected)
    write(out/'effects.csv',factorial_effects(rows))
    summarize(rows,selected);figures(rows,selected,out/'figures')
    from figures_print import print_figures
    print_figures(rows, selected, factorial_effects(rows), out/'figures'/'print', dims=DIMS, sizes=SIZES, ridges=RIDGES,
                  budgets=BUDGETS, processes=PROCESSES, families=FAMILIES, controls=CONTROLS)


if __name__=='__main__': main()
