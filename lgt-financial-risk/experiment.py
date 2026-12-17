"""One-period synthetic portfolio-risk benchmark. Positive values are losses.

The observations are iid; no time-varying volatility or market backtest is claimed.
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
from scipy.optimize import brentq, minimize
from scipy.spatial.distance import cdist, pdist
from scipy.stats import kendalltau, multivariate_t, norm, t

Array = NDArray[np.float64]
Process = Literal['Student', 'Stress mixture']
Row = dict[str, str | int | float]
D = 4
N_TRAIN, N_VAL, N_TEST, N_RELEASE = 1200, 1200, 30000, 20000
N_FIT, N_PROBE, N_ENERGY = 600, 4096, 600
SEEDS = (11, 23, 37, 51, 79)
WEIGHTS = np.array([.4, .3, .2, .1])
ALPHAS = (.95, .99)
MODELS = ('Gaussian', 'Historical', 'Gaussian copula', 'Student copula', 'Mean-only', 'LGT-energy', 'LGT-tail', 'Oracle')
METRICS = ('energy', 'var95', 'es95', 'var99', 'es99', 'var95_rel', 'es95_rel', 'var99_rel', 'es99_rel', 'exceed95', 'exceed99', 'joint95', 'joint95_error', 'fz95', 'fz99')
CORR = np.array([[1., .55, .35, .25], [.55, 1., .45, .30], [.35, .45, 1., .50], [.25, .30, .50, 1.]])
SCALE = np.array([1., 1.3, .8, 1.5])
STRESS_CORR = .35*np.eye(D)+.65*np.ones((D,D))
STRESS_SCALE = np.array([1.5, 1.9, 1.2, 2.1])
STRESS_MEAN = np.array([3.2, 4., 2.8, 4.8])
P_STRESS, DF, DF_STRESS = .04, 4.5, 3.5


def components(process: Process) -> list[tuple[float, Array, Array, float | None]]:
    """Weights, locations, scatter matrices, df. Student scatter != covariance."""
    cov = CORR*SCALE[:, None]*SCALE[None, :]
    if process == 'Student':
        return [(1., np.zeros(D), cov*(DF-2)/DF, DF)]
    if process == 'Stress mixture':
        scatter = STRESS_CORR*STRESS_SCALE[:,None]*STRESS_SCALE[None,:]*(DF_STRESS-2)/DF_STRESS
        return [(1-P_STRESS, np.zeros(D), cov, None), (P_STRESS, STRESS_MEAN, scatter, DF_STRESS)]
    raise ValueError('Unknown process')


def simulate(process: Process, rng: np.random.Generator, n: int) -> Array:
    """Generate independent loss vectors from the specified mixture."""
    if n < 1:
        raise ValueError('Sample size must be positive')
    parts = components(process)
    labels = rng.choice(len(parts), n, p=[p[0] for p in parts])
    out = np.empty((n,D))
    for i, (_, mu, scatter, df) in enumerate(parts):
        mask = labels == i
        z = rng.multivariate_normal(np.zeros(D), scatter, int(mask.sum()))
        if df is not None:
            z /= np.sqrt(rng.chisquare(df, len(z))/df)[:,None]
        out[mask] = z+mu
    return out


def exact_risk(process: Process, alpha: float) -> tuple[float,float]:
    """Analytic mixture CDF and truncated first moment, scalar root for VaR."""
    if not 0 < alpha < 1:
        raise ValueError('Invalid risk level')
    parts = [(p, float(mu@WEIGHTS), float(np.sqrt(WEIGHTS@scatter@WEIGHTS)), df)
             for p,mu,scatter,df in components(process)]
    def cdf(q: float) -> float:
        return float(sum(p*(norm.cdf((q-m)/s) if df is None else t.cdf((q-m)/s,df))
                         for p,m,s,df in parts))
    q = float(brentq(lambda x: cdf(x)-alpha,-100.,100.,xtol=1e-12))
    moment = 0.
    for p,m,s,df in parts:
        z = (q-m)/s
        if df is None:
            survival, partial = norm.sf(z), norm.pdf(z)
        else:
            survival = t.sf(z,df)
            # Integral of x*f_t(x) from z to infinity, for df > 1.
            partial = (df+z*z)/(df-1)*t.pdf(z,df)
        moment += p*(m*survival+s*partial)
    return q,float(moment/(1-alpha))


def empirical_risk(loss: Array, alpha: float) -> tuple[float,float]:
    """Empirical lower quantile and quantile-integral ES, fractional tail mass."""
    if loss.ndim != 1 or len(loss)<2 or not np.isfinite(loss).all() or not 0<alpha<1:
        raise ValueError('Invalid loss sample or level')
    x = np.sort(loss)
    pos = alpha*len(x)
    i = min(int(np.ceil(pos))-1,len(x)-1)
    j = int(np.floor(pos))
    remaining = (j+1-pos)*x[j] if j<len(x) else 0.
    return float(x[i]),float((remaining+x[j+1:].sum())/((1-alpha)*len(x)))


def fz_score(loss: Array, q: float, es: float, alpha: float) -> float:
    """Upper-tail joint VaR/ES FZ0 score, valid for positive ES (lower is better)."""
    if not 0<alpha<1 or es<=0 or es<q:
        raise ValueError('Invalid upper-tail VaR/ES forecast')
    return float((q+np.maximum(loss-q,0).mean()/(1-alpha))/es+np.log(es)-1)


def root(a: Array, inverse: bool=False) -> Array:
    """Symmetric PSD matrix square root, or SPD inverse square root."""
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all():
        raise ValueError('Invalid matrix')
    s,u=np.linalg.eigh((a+a.T)/2)
    if s.min()<-1e-8 or (inverse and s.min()<=0):
        raise ValueError('Invalid spectrum')
    s=np.maximum(s,0.)
    return (u*(1/np.sqrt(s) if inverse else np.sqrt(s)))@u.T


def moments(x: Array, ridge: float) -> tuple[Array,Array]:
    """Population-normalised covariance with isotropic ridge."""
    m=x.mean(axis=0); z=x-m
    return m,z.T@z/len(x)+ridge*np.eye(x.shape[1])


def rbf(x: Array,y: Array,sigma: float) -> Array:
    """Gaussian kernel on standardised loss vectors."""
    if sigma<=0:
        raise ValueError('Bandwidth must be positive')
    return np.exp(-cdist(x,y,'sqeuclidean')/(2*sigma*sigma))


def energy(x: Array,y: Array) -> float:
    """Energy V-statistic in standardised coordinates, divided by sqrt(d)."""
    return float((2*cdist(x,y).mean()-cdist(x,x).mean()-cdist(y,y).mean())/np.sqrt(x.shape[1]))


@dataclass(frozen=True)
class Step:
    """Stored full RBF-metric transport field."""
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
    """Fixed Nyström coordinates and regularised Gaussian target lift."""
    landmarks: Array
    sigma: float
    basis: Array
    mt: Array
    st: Array
    ridge: float

    @classmethod
    def build(cls,target: Array,landmarks: Array,sigma: float,ridge: float=1e-4) -> Lift:
        if ridge<=0:
            raise ValueError('Positive ridge required')
        b=root(rbf(landmarks,landmarks,sigma)+1e-9*np.eye(len(landmarks)),True)
        mt,st=moments(rbf(target,landmarks,sigma)@b,ridge)
        return cls(landmarks,sigma,b,mt,st,ridge)

    def source(self,x: Array) -> tuple[Array,Array]:
        return moments(rbf(x,self.landmarks,self.sigma)@self.basis,self.ridge)

    def objective(self,x: Array,mean_only: bool) -> float:
        mp,sp=self.source(x); loss=np.sum((mp-self.mt)**2)
        if mean_only:
            return float(loss/2)
        sh=root(sp)
        return float((loss+np.trace(sp+self.st-2*root(sh@self.st@sh)))/2)

    def field(self,x: Array,mean_only: bool) -> Step:
        mp,sp=self.source(x); delta=np.zeros_like(sp)
        if not mean_only:
            sh,si=root(sp),root(sp,True)
            delta=si@root(sh@self.st@sh)@si-np.eye(len(sp))
        return Step(self.landmarks,self.sigma,self.basis@(self.mt-mp-delta@mp),self.basis@delta@self.basis,1.)


def fit_flow(train: Array,val: Array,fitted: Array,probe: Array,mu: Array,sd: Array,seed: int,mean_only: bool) -> tuple[list[Step],int,int]:
    """Select energy and joint tail-score checkpoints on independent validation."""
    rng=np.random.default_rng(seed); x,z=fitted.copy(),probe.copy(); steps: list[Step]=[]
    val_loss=(val*sd+mu)@WEIGHTS
    def scores(p: Array) -> tuple[float,float]:
        loss=(p*sd+mu)@WEIGHTS
        tail=np.mean([fz_score(val_loss,*empirical_risk(loss,a),a) for a in ALPHAS])
        return energy(p[:N_ENERGY],val[:N_ENERGY]),float(tail)
    e,f=scores(z); best_e=(e,0); best_f=(f,0)
    scale=float(np.median(pdist(train)))
    for sigma in scale*np.geomspace(1.,.20,5):
        for _ in range(6):
            lift=Lift.build(train,train[rng.choice(len(train),48,replace=False)],float(sigma))
            field=lift.field(x,mean_only); initial=lift.objective(x,mean_only); velocity=field.velocity(x); tau=1.
            for _ in range(12):
                candidate=x+tau*velocity
                if lift.objective(candidate,mean_only)<=initial+1e-12:
                    step=Step(field.landmarks,field.sigma,field.a,field.c,tau)
                    x,z=candidate,step.apply(z); steps.append(step)
                    break
                tau*=.5
        # Compare stage-boundary checkpoints, counting accepted steps.
        e,f=scores(z)
        if e<best_e[0]: best_e=(e,len(steps))
        if f<best_f[0]: best_f=(f,len(steps))
    return steps,best_e[1],best_f[1]


def apply_flow(noise: Array,steps: list[Step],count: int) -> Array:
    """Apply a validation-selected stored prefix to fresh particles."""
    if not 0<=count<=len(steps):
        raise ValueError('Invalid step count')
    x=noise.copy()
    for step in steps[:count]:
        x=step.apply(x)
    return x


def fit_t_margins(train: Array) -> Array:
    """Constrained univariate Student MLE, df in [2.05,80]."""
    params=[]
    for x in train.T:
        def objective(p: Array) -> float:
            return float(-t.logpdf(x,df=p[0],loc=p[1],scale=np.exp(p[2])).mean())
        result=minimize(objective,np.array([5.,np.median(x),np.log(.8)]),method='L-BFGS-B',bounds=[(2.05,80.),(-5.,5.),(np.log(.02),np.log(10.))],options={'maxiter':300,'ftol':1e-12})
        if not result.success:
            raise RuntimeError(f'Marginal fit failed: {result.message}')
        params.append([result.x[0],result.x[1],np.exp(result.x[2])])
    return np.asarray(params)


def rank_correlation(train: Array) -> Array:
    """Kendall-tau elliptical correlation estimate, stabilised to SPD."""
    r=np.eye(train.shape[1])
    for i,j in zip(*np.triu_indices(train.shape[1],1)):
        r[i,j]=r[j,i]=np.sin(np.pi*kendalltau(train[:,i],train[:,j]).statistic/2)
    s,u=np.linalg.eigh(r); a=(u*np.maximum(s,1e-5))@u.T
    sd=np.sqrt(np.diag(a)); return a/sd[:,None]/sd[None,:]


def copula_sample(params: Array,corr: Array,rng: np.random.Generator,n: int,df: float|None) -> Array:
    """Gaussian or Student dependence with identical fitted Student margins."""
    latent=rng.multivariate_normal(np.zeros(len(params)),corr,n)
    if df is None:
        u=norm.cdf(latent)
    else:
        latent/=np.sqrt(rng.chisquare(df,n)/df)[:,None]
        u=t.cdf(latent,df)
    u=np.clip(u,1e-12,1-1e-12)
    return t.ppf(u,df=params[:,0],loc=params[:,1],scale=params[:,2])


def select_copula_df(val: Array,params: Array,corr: Array) -> float:
    """Select t-copula df by validation copula log density; fixed fitted margins."""
    u=np.clip(t.cdf(val,df=params[:,0],loc=params[:,1],scale=params[:,2]),1e-12,1-1e-12)
    def score(df: float) -> float:
        z=t.ppf(u,df)
        return float((multivariate_t.logpdf(z,shape=corr,df=df)-t.logpdf(z,df).sum(axis=1)).mean())
    return max((3.,4.5,6.,10.,20.,40.),key=score)


def evaluate(x: Array,test: Array,mu: Array,sd: Array,process: Process,threshold: Array) -> dict[str,float]:
    """Global fidelity, exact-risk errors, independent exceedances and joint scores."""
    raw=x*sd+mu; real=test*sd+mu; loss=raw@WEIGHTS; truth=real@WEIGHTS
    result={'energy':energy(x[:N_ENERGY],test[:N_ENERGY])}
    for a in ALPHAS:
        label=str(int(round(a*100))); q,e=empirical_risk(loss,a); qt,et=exact_risk(process,a)
        result.update({f'var{label}':q,f'es{label}':e,f'var{label}_rel':q/qt-1,f'es{label}_rel':e/et-1,
                       f'exceed{label}':float(np.mean(truth>q)),f'fz{label}':fz_score(truth,q,e,a)})
    event=float(np.mean(np.all(raw[:,:2]>threshold,axis=1)))
    target=float(np.mean(np.all(real[:,:2]>threshold,axis=1)))
    result.update(joint95=event,joint95_error=abs(event-target))
    return result


def run() -> tuple[list[Row],dict[str,dict[str,Array]]]:
    """Five independent replications, with paired flow sources and held-out losses."""
    rows: list[Row]=[]; examples={}
    for process in ('Student','Stress mixture'):
        for seed in SEEDS:
            base=seed*10000+(0 if process=='Student' else 10000000)
            rng=np.random.default_rng(base)
            train,val,test,oracle=(simulate(process,rng,n) for n in (N_TRAIN,N_VAL,N_TEST,N_RELEASE))
            threshold=np.quantile(train[:,:2],.95,axis=0); mu,sd=train.mean(axis=0),train.std(axis=0)
            train,val,test,oracle=((v-mu)/sd for v in (train,val,test,oracle))
            m,s=moments(train,1e-5)
            fitted,probe,noise=(rng.multivariate_normal(m,s,n) for n in (N_FIT,N_PROBE,N_RELEASE))
            steps_m,km,_=fit_flow(train,val,fitted,probe,mu,sd,base+100,True)
            steps_l,kl,kt=fit_flow(train,val,fitted,probe,mu,sd,base+100,False)
            params=fit_t_margins(train); corr=rank_correlation(train); df=select_copula_df(val,params,corr)
            samples={'Gaussian':noise,'Historical':train[np.random.default_rng(base+200).integers(N_TRAIN,size=N_RELEASE)],
                     'Gaussian copula':copula_sample(params,corr,np.random.default_rng(base+300),N_RELEASE,None),
                     'Student copula':copula_sample(params,corr,np.random.default_rng(base+300),N_RELEASE,df),
                     'Mean-only':apply_flow(noise,steps_m,km),'LGT-energy':apply_flow(noise,steps_l,kl),
                     'LGT-tail':apply_flow(noise,steps_l,kt),'Oracle':oracle}
            choices={'Student copula':f'df={df:g}','Mean-only':f'steps={km}','LGT-energy':f'steps={kl}','LGT-tail':f'steps={kt}'}
            for name in MODELS:
                rows.append(dict(process=process,seed=seed,model=name,selected=choices.get(name,'fixed'),**evaluate(samples[name],test,mu,sd,process,threshold)))
            if seed==SEEDS[0]:
                examples[process]={'Test':(test*sd+mu)@WEIGHTS,**{name:(x*sd+mu)@WEIGHTS for name,x in samples.items()}}
            print(f'{process} seed {seed}: t-copula df={df:g}; mean/LGT-energy/LGT-tail={km}/{kl}/{kt}',flush=True)
    return rows,examples


def figures(rows: list[Row],examples: dict[str,dict[str,Array]],out: Path) -> None:
    """Three original figures with signed errors and held-out tail behaviour."""
    out.mkdir(exist_ok=True); labels=['Gauss','Hist','G-cop','t-cop','Mean','LGT-E','LGT-T','Oracle']
    for fields,filename in [(('energy','var99_rel','es99_rel'),'fidelity-tail-risk.png'),(('exceed95','exceed99','joint95_error'),'tail-calibration.png')]:
        fig,axes=plt.subplots(2,3,figsize=(10.5,5.5),layout='constrained')
        for i,p in enumerate(('Student','Stress mixture')):
            for ax,k in zip(axes[i],fields):
                for j,name in enumerate(MODELS):
                    a=np.array([float(r[k]) for r in rows if r['process']==p and r['model']==name]); ax.scatter([j]*len(a),a,s=16,alpha=.7);ax.hlines(a.mean(),j-.22,j+.22)
                if k.endswith('_rel'): ax.axhline(0,linestyle='--',linewidth=1)
                if k.startswith('exceed'): ax.axhline(1-int(k[-2:])/100,linestyle='--',linewidth=1)
                ax.set(title=f'{p}: {k}');ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right');ax.grid(alpha=.2)
        fig.savefig(out/filename,dpi=130,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,p in zip(axes,('Student','Stress mixture')):
        for name in ('Test','Gaussian','Historical','Student copula','LGT-energy','LGT-tail','Oracle'):
            x=np.sort(examples[p][name]); prob=np.arange(len(x),0,-1)/len(x);mask=(x>0)&(prob>=.001)&(prob<=.20)
            ax.semilogy(x[mask],prob[mask],label=name,linewidth=2 if name=='Test' else 1)
        ax.set(title=p,xlabel='Portfolio loss (arbitrary units)',ylabel='Empirical survival probability');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle('First seed: upper portfolio-loss tail, uncurated draws')
    fig.savefig(out/'loss-survival.png',dpi=130,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows,examples=run();out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows: writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    for p in ('Student','Stress mixture'):
        print(f'\n{p}: exact portfolio risk '+', '.join(f'{a:.2f}: VaR={exact_risk(p,a)[0]:.5f} ES={exact_risk(p,a)[1]:.5f}' for a in ALPHAS))
        print(f'{"model":20s} '+' '.join(f'{m:>11s}' for m in METRICS))
        for name in MODELS:
            a=[r for r in rows if r['process']==p and r['model']==name]
            print(f'{name:20s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):11.4f}' for m in METRICS))
    figures(rows,examples,out/'figures')
    from figures_print import print_figures
    print_figures(rows, examples, out/'figures'/'print', models=MODELS)


if __name__=='__main__':
    main()
