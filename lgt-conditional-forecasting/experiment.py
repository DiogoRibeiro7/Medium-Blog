"""Conditional weighted lifted Gaussian transport on synthetic Markov processes.

This is an experimental conditional extension, not a result of Raffo et al.
Forecasts condition only on the observed state; validation selects settings.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit, logsumexp
from sklearn.mixture import GaussianMixture

Array = NDArray[np.float64]
Process = Literal['VAR', 'Nonlinear']
Row = dict[str, str | int | float]
H, C, M = 4, 2, 96
D = H*C
SEEDS = (11,23,37,51,79)
MODELS = ('Unconditional Gaussian','VAR-residual','Conditional GMM','Local resampling','Local Gaussian','Mean-only','Conditional LGT','Oracle')
METRICS = ('energy','crps','variogram','coverage80','width80','rmse','joint_brier')
CHECKPOINTS = (0,4,8,12)
A = np.array([[.72,.24],[-.18,.62]])
INNOV = np.array([[.55,.22],[.22,.45]])


def transition(x: Array,rng: np.random.Generator,process: Process) -> Array:
    """One Markov transition; the nonlinear process has conditional mixtures."""
    if process=='VAR': return x@A.T+rng.multivariate_normal(np.zeros(C),INNOV,len(x))
    if process!='Nonlinear': raise ValueError('Unknown process')
    u,v=x[:,0],x[:,1]
    sign=np.where(rng.random(len(x))<expit(1.4*u-.5*v),1.,-1.)
    drift=np.column_stack((.55*np.tanh(u)+.30*np.sin(v),-.35*np.tanh(u)+.50*np.tanh(v)))
    noise=rng.multivariate_normal(np.zeros(C),np.array([[1.,.35],[.35,1.]]),len(x))
    return drift+np.column_stack((1.05*sign,.80*sign))+(.22+.20*expit(u))[:,None]*noise


def simulate(process: Process,rng: np.random.Generator,n: int,length: int) -> Array:
    """Independent trajectories after a 100-step burn-in."""
    if n<1 or length<1: raise ValueError('Invalid path count or length')
    x=np.zeros((n,C)); out=np.empty((n,length,C))
    for t in range(100+length):
        x=transition(x,rng,process)
        if t>=100: out[:,t-100]=x
    return out


def origins(paths: Array) -> tuple[Array,Array]:
    """Current states and strictly future blocks spaced H observations apart."""
    if paths.ndim!=3 or paths.shape[2]!=C or paths.shape[1]<H+1: raise ValueError('Invalid paths')
    ids=np.arange(0,paths.shape[1]-H,H)
    return paths[:,ids,:].reshape(-1,C),paths[:,ids[:,None]+np.arange(1,H+1)[None,:],:].reshape(-1,D)


def root(a: Array,inverse: bool=False) -> Array:
    """Symmetric PSD matrix square root, or SPD inverse square root."""
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all(): raise ValueError('Invalid matrix')
    s,u=np.linalg.eigh((a+a.T)/2)
    if s.min()<-1e-8 or (inverse and s.min()<=0): raise ValueError('Invalid spectrum')
    s=np.maximum(s,0.)
    return (u*(1/np.sqrt(s) if inverse else np.sqrt(s)))@u.T


def moments(x: Array,w: Array,ridge: float) -> tuple[Array,Array]:
    """Normalised weighted empirical mean and covariance with isotropic ridge."""
    if x.ndim!=2 or w.shape!=(len(x),) or np.any(w<0) or not np.isclose(w.sum(),1.) or ridge<0: raise ValueError('Invalid weighted sample')
    m=w@x; z=x-m
    return m,(z*w[:,None]).T@z+ridge*np.eye(x.shape[1])


def local_weights(context: Array,q: Array,k: int) -> Array:
    """Normalised Gaussian context weights with kth-neighbour bandwidth."""
    if context.ndim!=2 or q.shape!=(context.shape[1],) or not 1<=k<=len(context): raise ValueError('Invalid context')
    d=np.linalg.norm(context-q,axis=1); h=max(float(np.partition(d,k-1)[k-1]),1e-6)
    logw=-.5*(d/h)**2
    return np.exp(logw-logsumexp(logw))


def rbf(x: Array,y: Array,sigma: float) -> Array:
    """Gaussian kernel on future vectors, not conditioning coordinates."""
    if sigma<=0: raise ValueError('Invalid bandwidth')
    return np.exp(-cdist(x,y,'sqeuclidean')/(2*sigma*sigma))


@dataclass(frozen=True)
class Step:
    """One fixed full-RBF-metric future transport step."""
    landmarks: Array
    sigma: float
    a: Array
    c: Array
    tau: float

    def velocity(self,x: Array) -> Array:
        k=rbf(x,self.landmarks,self.sigma); w=(self.a+k@self.c.T)*k
        return w@self.landmarks-w.sum(axis=1,keepdims=True)*x

    def apply(self,x: Array) -> Array:
        return x+self.tau*self.velocity(x)


@dataclass(frozen=True)
class Lift:
    """Weighted target and uniform current particle lift in landmark coordinates."""
    landmarks: Array
    sigma: float
    basis: Array
    mt: Array
    st: Array
    ridge: float

    @classmethod
    def build(cls,target: Array,w: Array,landmarks: Array,sigma: float,ridge: float=1e-4) -> Lift:
        if ridge<=0: raise ValueError('Positive ridge required')
        b=root(rbf(landmarks,landmarks,sigma)+1e-9*np.eye(len(landmarks)),True)
        mt,st=moments(rbf(target,landmarks,sigma)@b,w,ridge)
        return cls(landmarks,sigma,b,mt,st,ridge)

    def source(self,x: Array) -> tuple[Array,Array]:
        return moments(rbf(x,self.landmarks,self.sigma)@self.basis,np.full(len(x),1/len(x)),self.ridge)

    def objective(self,x: Array,mean_only: bool) -> float:
        mp,sp=self.source(x); loss=np.sum((mp-self.mt)**2)
        if mean_only: return float(loss/2)
        sh=root(sp)
        return float((loss+np.trace(sp+self.st-2*root(sh@self.st@sh)))/2)

    def field(self,x: Array,mean_only: bool) -> Step:
        mp,sp=self.source(x); delta=np.zeros_like(sp)
        if not mean_only:
            sh,si=root(sp),root(sp,True)
            delta=si@root(sh@self.st@sh)@si-np.eye(len(sp))
        return Step(self.landmarks,self.sigma,self.basis@(self.mt-mp-delta@mp),self.basis@delta@self.basis,1.)


def flow_checkpoints(target: Array,w: Array,fitted: Array,probe: Array,seed: int,mean_only: bool) -> dict[int,Array]:
    """Fit at each origin; record fixed attempted-step checkpoints."""
    rng=np.random.default_rng(seed); x,z=fitted.copy(),probe.copy(); result={0:z.copy()}
    _,s=moments(target,w,1e-5); scale=max(float(np.sqrt(2*np.trace(s))),1e-6)
    attempt=0
    for sigma in scale*np.geomspace(1.,.3,3):
        for _ in range(4):
            attempt+=1
            # The positive floor only prevents underflow in landmark selection.
            prob=np.maximum(w,1e-15); prob/=prob.sum()
            ids=rng.choice(len(target),24,replace=False,p=prob)
            lift=Lift.build(target,w,target[ids],float(sigma)); field=lift.field(x,mean_only)
            initial,velocity=lift.objective(x,mean_only),field.velocity(x); tau=1.
            # Backtrack on this landmark system, not a purported global objective.
            for _ in range(12):
                candidate=x+tau*velocity
                if lift.objective(candidate,mean_only)<=initial+1e-12:
                    step=Step(field.landmarks,field.sigma,field.a,field.c,tau)
                    x,z=candidate,step.apply(z)
                    break
                tau*=.5
            if attempt in CHECKPOINTS: result[attempt]=z.copy()
    return result


def fair_energy(sample: Array,truth: Array) -> float:
    """Fair ensemble energy score using off-diagonal pairs, scaled by sqrt(d)."""
    if sample.ndim!=2 or len(sample)<2 or truth.shape!=(sample.shape[1],): raise ValueError('Invalid forecast ensemble')
    return float((np.linalg.norm(sample-truth,axis=1).mean()-.5*pdist(sample).mean())/np.sqrt(sample.shape[1]))


def evaluate(sample: Array,truth: Array,threshold: Array) -> dict[str,float]:
    """Joint/marginal scores, intervals and a joint terminal exceedance event."""
    n=len(sample); i,j=np.triu_indices(D,1)
    marginal=np.abs(sample-truth).mean(axis=0)
    sort=np.sort(sample,axis=0); weights=2*np.arange(n)-n+1
    half_pair=(weights[:,None]*sort).sum(axis=0)/(n*(n-1))
    lo,hi=np.quantile(sample,[.1,.9],axis=0)
    observed=np.sqrt(np.abs(truth[i]-truth[j])); pred=np.sqrt(np.abs(sample[:,i]-sample[:,j])).mean(axis=0)
    p=float(np.mean(np.all(sample[:,-C:]>threshold,axis=1))); event=float(np.all(truth[-C:]>threshold))
    return {'energy':fair_energy(sample,truth),'crps':float((marginal-half_pair).mean()),'variogram':float(np.mean((observed-pred)**2)),
            'coverage80':float(np.mean((truth>=lo)&(truth<=hi))),'width80':float(np.mean(hi-lo)),
            'rmse':float(np.mean((sample.mean(axis=0)-truth)**2)),'joint_brier':(p-event)**2}


def var_fit(paths: Array) -> tuple[Array,Array]:
    """Fit pooled VAR(1) from within-training-path transitions only."""
    x=paths[:,:-1].reshape(-1,C); y=paths[:,1:].reshape(-1,C)
    design=np.column_stack((np.ones(len(x)),x)); beta=np.linalg.lstsq(design,y,rcond=None)[0]
    residual=y-design@beta
    return beta,residual-residual.mean(axis=0)


def var_sample(q: Array,beta: Array,residual: Array,rng: np.random.Generator) -> Array:
    """Recursive joint residual-bootstrap forecasts from observed state."""
    x=np.broadcast_to(q,(M,C)).copy(); out=[]
    for _ in range(H):
        x=beta[0]+x@beta[1:]+residual[rng.integers(len(residual),size=M)]; out.append(x)
    return np.stack(out,axis=1).reshape(M,D)


def conditional_gmm(model: GaussianMixture,q: Array,rng: np.random.Generator,n: int=M) -> Array:
    """Analytic conditional Gaussian mixture using observed-context likelihoods."""
    logits=[]; means=[]; covs=[]
    for pi,mu,s in zip(model.weights_,model.means_,model.covariances_):
        xx,xy=s[:C,:C],s[:C,C:]; yy=s[C:,C:]; delta=q-mu[:C]; coef=np.linalg.solve(xx,xy)
        means.append(mu[C:]+delta@coef); cond=yy-xy.T@coef
        covs.append((cond+cond.T)/2+1e-9*np.eye(D)); logits.append(np.log(pi)-.5*(np.linalg.slogdet(xx)[1]+delta@np.linalg.solve(xx,delta)))
    p=np.exp(np.asarray(logits)-logsumexp(logits)); ids=rng.choice(len(p),n,p=p); out=np.empty((n,D))
    for i,(mu,cov) in enumerate(zip(means,covs)):
        mask=ids==i; out[mask]=rng.multivariate_normal(mu,cov,int(mask.sum()))
    return out


def local_gaussian(target: Array,w: Array,rng: np.random.Generator,n: int=M) -> Array:
    """Weighted Gaussian source of both flows."""
    m,s=moments(target,w,1e-4)
    return rng.multivariate_normal(m,s,n)


def select_k(context: Array,target: Array,vx: Array,vy: Array,seed: int) -> int:
    """Select locality using validation local-Gaussian energy; shared by local models."""
    def score(k: int) -> float:
        return float(np.mean([fair_energy(local_gaussian(target,local_weights(context,q,k),np.random.default_rng(seed+i)),y) for i,(q,y) in enumerate(zip(vx,vy))]))
    return min((12,32,80),key=score)


def select_gmm(context: Array,target: Array,vx: Array,vy: Array,seed: int) -> GaussianMixture:
    """Select joint mixture size by conditional validation energy."""
    candidates=[]; data=np.column_stack((context,target))
    for k in (1,3,6):
        model=GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-4,n_init=3,max_iter=400,random_state=seed).fit(data)
        if not model.converged_: raise RuntimeError(f'GMM {k} failed to converge')
        score=np.mean([fair_energy(conditional_gmm(model,q,np.random.default_rng(seed+i)),y) for i,(q,y) in enumerate(zip(vx,vy))])
        candidates.append((float(score),k,model))
    return min(candidates,key=lambda v:v[:2])[2]


def local_ensembles(context: Array,target: Array,q: Array,k: int,seed: int) -> tuple[Array,Array,dict[int,Array],dict[int,Array],float]:
    """Independent fitted/probe clouds, paired between the two flow methods."""
    w=local_weights(context,q,k); rng=np.random.default_rng(seed)
    fitted=local_gaussian(target,w,rng); probe=local_gaussian(target,w,rng)
    resample=target[rng.choice(len(target),M,p=w)]
    mean=flow_checkpoints(target,w,fitted,probe,seed+60000,True)
    lgt=flow_checkpoints(target,w,fitted,probe,seed+60000,False)
    return probe,resample,mean,lgt,float(1/(w@w))


def choose_steps(context: Array,target: Array,vx: Array,vy: Array,k: int,seed: int) -> tuple[int,int]:
    """Choose one checkpoint per method across all validation origins."""
    a=np.zeros(len(CHECKPOINTS)); b=a.copy()
    for i,(q,y) in enumerate(zip(vx,vy)):
        _,_,mean,lgt,_=local_ensembles(context,target,q,k,seed+i)
        a += [fair_energy(mean[j],y) for j in CHECKPOINTS]; b += [fair_energy(lgt[j],y) for j in CHECKPOINTS]
    return CHECKPOINTS[int(a.argmin())],CHECKPOINTS[int(b.argmin())]


def oracle_sample(process: Process,q: Array,mu: Array,sd: Array,rng: np.random.Generator) -> Array:
    """True conditional simulator from the observed state; reference only."""
    x=np.broadcast_to(q*sd+mu,(M,C)).copy(); out=[]
    for _ in range(H):
        x=transition(x,rng,process); out.append((x-mu)/sd)
    return np.stack(out,axis=1).reshape(M,D)


def run() -> tuple[list[Row],dict[str,dict[str,Array]]]:
    """Independent stream splits, frozen training and rolling-origin evaluation."""
    rows: list[Row]=[]; examples={}
    for process in ('VAR','Nonlinear'):
        for seed in SEEDS:
            seed_base=seed*100000+(0 if process=='VAR' else 10000000)
            rng=np.random.default_rng(seed_base)
            train,val,test=(simulate(process,rng,n,length) for n,length in ((12,161),(8,33),(12,49)))
            mu,sd=train.mean(axis=(0,1)),train.std(axis=(0,1)); train,val,test=((a-mu)/sd for a in (train,val,test))
            ctx,target=origins(train); vx,vy=origins(val); tx,ty=origins(test)
            k=select_k(ctx,target,vx,vy,seed_base+1000); gmm=select_gmm(ctx,target,vx,vy,seed_base+2000); km,kl=choose_steps(ctx,target,vx,vy,k,seed_base+3000)
            beta,residual=var_fit(train); gm,gs=moments(target,np.full(len(target),1/len(target)),1e-4)
            threshold=np.quantile(train.reshape(-1,C),.8,axis=0); metrics={name:[] for name in MODELS}; ess=[]
            for i,(q,y) in enumerate(zip(tx,ty)):
                base=seed_base+i
                gaussian,resample,mean,lgt,effective=local_ensembles(ctx,target,q,k,base+30000); ess.append(effective)
                samples={'Unconditional Gaussian':np.random.default_rng(base+10000).multivariate_normal(gm,gs,M),
                         'VAR-residual':var_sample(q,beta,residual,np.random.default_rng(base+20000)),
                         'Conditional GMM':conditional_gmm(gmm,q,np.random.default_rng(base+40000)),
                         'Local resampling':resample,'Local Gaussian':gaussian,'Mean-only':mean[km],
                         'Conditional LGT':lgt[kl],'Oracle':oracle_sample(process,q,mu,sd,np.random.default_rng(base+50000))}
                for name,sample in samples.items(): metrics[name].append(evaluate(sample,y,threshold))
                if seed==SEEDS[0] and i==0: examples[process]={'truth':y,'context':q,**samples}
            for name in MODELS:
                setting={'Conditional GMM':str(gmm.n_components),'Local resampling':str(k),'Local Gaussian':str(k),'Mean-only':f'k={k};steps={km}','Conditional LGT':f'k={k};steps={kl}'}.get(name,'fixed')
                scores={m:float(np.mean([r[m] for r in metrics[name]])) for m in METRICS}; scores['rmse']=float(np.sqrt(scores['rmse']))
                rows.append(dict(process=process,seed=seed,model=name,selected=setting,origins=len(tx),effective_n=float(np.mean(ess)),**scores))
            print(f'{process} seed {seed}: k={k} GMM={gmm.n_components} checkpoints={km}/{kl}',flush=True)
    return rows,examples


def figures(rows: list[Row],examples: dict[str,dict[str,Array]],out: Path) -> None:
    """Seed-level proper scores, interval diagnostics, and one uncurated example."""
    out.mkdir(exist_ok=True); labels=['Uncond','VAR','GMM','Resample','Local G','Mean','LGT','Oracle']
    for fields,filename in [(('energy','crps','variogram'),'proper-scores.png'),(('coverage80','width80'),'calibration-sharpness.png')]:
        fig,axes=plt.subplots(2,len(fields),figsize=(3.7*len(fields),5.5),layout='constrained')
        for i,p in enumerate(('VAR','Nonlinear')):
            for ax,metric in zip(axes[i],fields):
                for j,name in enumerate(MODELS):
                    a=np.array([float(r[metric]) for r in rows if r['process']==p and r['model']==name]); ax.scatter([j]*len(a),a,s=17,alpha=.7); ax.hlines(a.mean(),j-.24,j+.24)
                if metric=='coverage80': ax.axhline(.8,linestyle='--',linewidth=1)
                ax.set(title=f'{p}: {metric}'); ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right'); ax.grid(alpha=.2)
        fig.savefig(out/filename,dpi=130,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(11,5.5),sharey='row',layout='constrained')
    for i,p in enumerate(('VAR','Nonlinear')):
        e=examples[p]
        for ax,name in zip(axes[i],('VAR-residual','Conditional GMM','Conditional LGT','Oracle')):
            s=e[name].reshape(M,H,C)[:,:,0]; q=np.quantile(s,[.1,.5,.9],axis=0); t=np.arange(1,H+1)
            ax.fill_between(t,q[0],q[2],alpha=.2,label='80% marginal interval'); ax.plot(t,q[1],label='Median')
            ax.plot(np.arange(H+1),np.r_[e['context'][0],e['truth'].reshape(H,C)[:,0]],'o--',label='Observed'); ax.set(title=f'{p}: {name}',xlabel='Horizon'); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7); fig.suptitle('First held-out rolling origin, seed 11; standardised channel 1')
    fig.savefig(out/'forecast-example.png',dpi=130,bbox_inches='tight'); plt.close(fig)


def main() -> None:
    rows,examples=run(); out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader()
        for r in rows: writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in r.items()})
    print(f'\n{len(SEEDS)} seeds; {M} ensemble members; {H} horizons; 2 channels; 480/64/144 train/validation/test origins per seed')
    for p in ('VAR','Nonlinear'):
        print(f'\n{p}: means across seeds'); print(f'{"model":23s} '+' '.join(f'{m:>12s}' for m in METRICS))
        for name in MODELS:
            a=[r for r in rows if r['process']==p and r['model']==name]
            print(f'{name:23s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):12.4f}' for m in METRICS))
            if name in ('Conditional GMM','Local Gaussian','Mean-only','Conditional LGT'): print('  selected: '+', '.join(str(r['selected']) for r in a))
    figures(rows,examples,out/'figures')
    from figures_print import print_figures
    print_figures(rows, examples, out/'figures'/'print', models=MODELS, draws=M, horizon=H, channels=C)


if __name__=='__main__': main()
