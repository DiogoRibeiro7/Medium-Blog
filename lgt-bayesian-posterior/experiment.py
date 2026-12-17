"""Reusable posterior samplers learned from draws, not unnormalised densities."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr
from sklearn.mixture import GaussianMixture

Array = NDArray[np.float64]
Posterior = Literal['Gaussian', 'Nonlinear']
Row = dict[str, str | int | float]
D, N, RELEASE, TEST, EVAL = 2, 600, 2400, 8000, 600
SEEDS = (11, 23, 37, 51, 79)
CASES = ('Gaussian-iid', 'Nonlinear-iid', 'Nonlinear-MCMC')
MODELS = ('Gaussian', 'GMM', 'KDE', 'Mean-only', 'LGT', 'Resample', 'Oracle')
METRICS = ('energy','mean_error','corr_error','interval_error','mass_error','mode_error',
           'predictive_energy','predictive_event_error','close')
PRIOR_SD, LINEAR_Y, LINEAR_SD, SQUARE_Y, SQUARE_SD = 1.5, .6, .5, 2.25, .35
PRED_SD = .5
PRED_W = np.array([1., .4])


def linear_posterior() -> tuple[Array, Array]:
    """Posterior after observing theta1+theta2 with Gaussian noise."""
    a = np.ones(2); prior = PRIOR_SD**2*np.eye(2)
    variance = float(a@prior@a+LINEAR_SD**2)
    gain = prior@a/variance
    return gain*LINEAR_Y, prior-np.outer(gain,a@prior)


def log_square_likelihood(x: Array) -> Array:
    """Log likelihood relative to its maximum; constants cancel."""
    return -.5*((x[...,0]**2-SQUARE_Y)/SQUARE_SD)**2


def posterior_draw(posterior: Posterior, rng: np.random.Generator, n: int) -> Array:
    """Independent exact draws by Gaussian conditioning, then rejection."""
    if n < 1 or posterior not in ('Gaussian','Nonlinear'):
        raise ValueError('Invalid posterior or sample size')
    mu,cov = linear_posterior()
    if posterior == 'Gaussian':
        return rng.multivariate_normal(mu,cov,n)
    accepted: list[Array] = []; total = 0
    # The remaining likelihood divided by its maximum is <= 1.
    while total < n:
        proposal = rng.multivariate_normal(mu,cov,max(256,4*(n-total)))
        keep = proposal[np.log(rng.uniform(size=len(proposal))) < log_square_likelihood(proposal)]
        accepted.append(keep); total += len(keep)
    return np.concatenate(accepted)[:n]


def log_posterior(x: Array) -> Array:
    """Unnormalised nonlinear log posterior, used only by the reference MH."""
    return (-.5*np.sum((x/PRIOR_SD)**2,axis=-1)
            -.5*((x.sum(axis=-1)-LINEAR_Y)/LINEAR_SD)**2
            +log_square_likelihood(x))


def reflect(x: Array) -> Array:
    """Involutive, unit-absolute-Jacobian proposal preserving both likelihoods."""
    return np.stack((-x[...,0],x[...,1]+2*x[...,0]),axis=-1)


def split_rhat(chains: Array) -> Array:
    """Classical split R-hat, not rank-normalised; diagnostic only."""
    if chains.ndim!=3 or chains.shape[0]<2 or chains.shape[1]<4 or chains.shape[1]%2:
        raise ValueError('Expected even-length multiple chains')
    n = chains.shape[1]//2
    halves = np.concatenate((chains[:,:n],chains[:,n:]),axis=0)
    within = halves.var(axis=1,ddof=1).mean(axis=0)
    between = n*halves.mean(axis=1).var(axis=0,ddof=1)
    if np.any(within<=0): raise ValueError('Degenerate chains')
    return np.sqrt(((n-1)*within/n+between/n)/within)


def mcmc_draw(rng: np.random.Generator) -> tuple[Array,dict[str,float]]:
    """Four MH chains, 500 burn-in, retain every fifth state (150/chain).

    90% symmetric Gaussian RW; 10% volume-preserving reflection move.
    Reflection exploits the known likelihood symmetry.
    """
    x=np.array([[-1.5,2.1],[1.5,-.9],[-.5,1.1],[.5,.1]])
    lp=log_posterior(x); retained=[]; accepted=np.zeros(4); jumps=jump_accept=0
    burn, thin, keep = 500,5,150
    for i in range(burn+thin*keep):
        is_jump=rng.uniform(size=4)<.10
        p=np.where(is_jump[:,None],reflect(x),x+rng.normal(scale=.30,size=x.shape))
        pp=log_posterior(p)
        hit=np.log(rng.uniform(size=4))<pp-lp
        x=np.where(hit[:,None],p,x); lp=np.where(hit,pp,lp)
        if i>=burn:
            accepted+=hit; jumps+=int(is_jump.sum()); jump_accept+=int((is_jump&hit).sum())
            if (i-burn+1)%thin==0: retained.append(x.copy())
    chains=np.stack(retained,axis=1); rh=split_rhat(chains)
    mode=(chains[:,:,0]>0).mean(axis=1)
    return chains.reshape(N,D),dict(accept=float(accepted.mean()/(thin*keep)),
        jump_accept=float(jump_accept/jumps),rhat1=float(rh[0]),rhat2=float(rh[1]),
        mode_min=float(mode.min()),mode_max=float(mode.max()),mode_train=float(mode.mean()))


@dataclass(frozen=True)
class Reference:
    """Population posterior quantities from analytic Gaussian/1-D quadrature."""
    posterior: Posterior
    mu: Array
    cov: Array
    normalizer: float

    @classmethod
    def build(cls, posterior: Posterior) -> Reference:
        if posterior not in ('Gaussian','Nonlinear'): raise ValueError('Unknown posterior')
        m,s=linear_posterior()
        base=cls(posterior,m,s,1.)
        return cls(posterior,m,s,base.integral(lambda _:1.))

    def density1(self, t: float) -> float:
        sd=np.sqrt(self.cov[0,0]); z=(t-self.mu[0])/sd
        p=np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*sd)
        if self.posterior=='Nonlinear': p*=np.exp(-.5*((t*t-SQUARE_Y)/SQUARE_SD)**2)
        return float(p/self.normalizer)

    def conditional2(self,t: float) -> tuple[float,float]:
        a=self.cov[1,0]/self.cov[0,0]
        return float(self.mu[1]+a*(t-self.mu[0])),float(self.cov[1,1]-a*self.cov[0,1])

    def integral(self, f: Callable[[float],float], upper: float=np.inf) -> float:
        """Split at modes/zero to resolve narrow non-Gaussian peaks."""
        edges=[-np.inf]+[x for x in (-1.5,0.,1.5) if x<upper]+[upper]
        return float(sum(quad(lambda t:self.density1(t)*f(t),a,b,epsabs=1e-10,epsrel=1e-9)[0] for a,b in zip(edges,edges[1:])))

    def cdf(self,column: int,q: float) -> float:
        if column not in (0,1): raise ValueError('Unknown coordinate')
        if self.posterior=='Gaussian': return float(ndtr((q-self.mu[column])/np.sqrt(self.cov[column,column])))
        if column==0: return self.integral(lambda _:1.,q)
        def integrand(t: float) -> float:
            m,v=self.conditional2(t); return float(ndtr((q-m)/np.sqrt(v)))
        return self.integral(integrand)

    def summary(self) -> dict[str,Array|float]:
        """Population marginal 90% credible endpoints, moments and predictive event."""
        if self.posterior=='Gaussian':
            mu,cov=self.mu,self.cov
        else:
            m1=self.integral(lambda t:t); m2=self.integral(lambda t:self.conditional2(t)[0])
            e11=self.integral(lambda t:t*t)
            e22=self.integral(lambda t:self.conditional2(t)[0]**2+self.conditional2(t)[1])
            e12=self.integral(lambda t:t*self.conditional2(t)[0])
            mu=np.array([m1,m2]); cov=np.array([[e11,e12],[e12,e22]])-np.outer(mu,mu)
        quantiles=np.array([[brentq(lambda q:self.cdf(j,q)-p,-12.,12.) for j in range(2)] for p in (.05,.95)])
        def event(t: float) -> float:
            m,v=self.conditional2(t)
            return float(ndtr((t+.4*m)/np.sqrt(.16*v+PRED_SD**2)))
        return dict(mu=mu,corr=float(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])),interval=quantiles,
                    mode=1-self.cdf(0,0.),predictive_event=self.integral(event))


def predictive(theta: Array, noise: Array, posterior: Posterior) -> Array:
    """Sign-sensitive future measurement and sum/square measurement with fresh noise."""
    if theta.shape!=noise.shape or theta.ndim!=2 or theta.shape[1]!=D: raise ValueError('Invalid predictive inputs')
    second=theta[:,0]**2 if posterior=='Nonlinear' else theta.sum(axis=1)
    return np.column_stack((theta@PRED_W,second))+noise*np.array([PRED_SD,SQUARE_SD if posterior=='Nonlinear' else LINEAR_SD])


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
    """Gaussian kernel on standardised posterior vectors."""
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


def fit_flow(train: Array,val: Array,fitted: Array,probe: Array,seed: int,mean_only: bool) -> tuple[list[Step],int]:
    """Fit paired fields and choose a prefix by independent validation energy."""
    rng=np.random.default_rng(seed); x,z=fitted.copy(),probe.copy(); steps: list[Step]=[]
    best=(energy(z,val),0); scale=float(np.median(pdist(train)))
    for sigma in scale*np.geomspace(1.,.20,5):
        for _ in range(5):
            lift=Lift.build(train,train[rng.choice(len(train),32,replace=False)],float(sigma))
            field=lift.field(x,mean_only); initial,velocity=lift.objective(x,mean_only),field.velocity(x); tau=1.
            for _ in range(12):
                candidate=x+tau*velocity
                if lift.objective(candidate,mean_only)<=initial+1e-12:
                    step=Step(field.landmarks,field.sigma,field.a,field.c,tau)
                    x,z=candidate,step.apply(z); steps.append(step); break
                tau*=.5
            score=energy(z,val)
            if score<best[0]: best=(score,len(steps))
    return steps,best[1]


def apply_flow(noise: Array,steps: list[Step],count: int) -> Array:
    """Apply selected prefix to independent source draws."""
    if not 0<=count<=len(steps): raise ValueError('Invalid checkpoint')
    x=noise.copy()
    for step in steps[:count]: x=step.apply(x)
    return x


def mixture_sample(model: GaussianMixture,rng: np.random.Generator,n: int) -> Array:
    """Independent draws from a fitted GMM with explicit RNG."""
    ids=rng.choice(model.n_components,size=n,p=model.weights_); out=np.empty((n,D))
    for i,(mu,cov) in enumerate(zip(model.means_,model.covariances_)):
        mask=ids==i; out[mask]=rng.multivariate_normal(mu,cov,int(mask.sum()))
    return out


def fit_gmm(train: Array,val: Array,seed: int) -> GaussianMixture:
    """Choose mixture size by validation energy, not known mode count."""
    candidates=[]
    for k in (1,2,4,8):
        m=GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,n_init=3,max_iter=400,random_state=seed).fit(train)
        if not m.converged_: raise RuntimeError(f'GMM {k} failed to converge')
        candidates.append((energy(mixture_sample(m,np.random.default_rng(seed+1),len(val)),val),k,m))
    return min(candidates,key=lambda v:v[:2])[2]


def kde_sample(train: Array,rng: np.random.Generator,n: int,h: float) -> Array:
    """Sample an isotropic Gaussian KDE in standardised coordinates."""
    if h<=0: raise ValueError('Positive bandwidth required')
    return train[rng.integers(len(train),size=n)]+h*rng.normal(size=(n,D))


def fit_kde(train: Array,val: Array,seed: int) -> float:
    """Select bandwidth using paired validation draws."""
    return min((.05,.10,.20,.35,.55),key=lambda h:energy(kde_sample(train,np.random.default_rng(seed),len(val),h),val))


def evaluate(x: Array,train: Array,val: Array,test: Array,mu: Array,sd: Array,reference: Reference,
             exact: dict[str,Array|float],pred_noise: Array,test_pred: Array,pred_sd: Array) -> dict[str,float]:
    """Posterior fidelity, credible interval mass and predictive diagnostics."""
    raw=x*sd+mu; interval=np.quantile(raw,[.05,.95],axis=0)
    mass=np.array([reference.cdf(j,interval[1,j])-reference.cdf(j,interval[0,j]) for j in range(D)])
    pr=predictive(raw,pred_noise,reference.posterior)
    nn=cdist(x,train).min(axis=1); ref_nn=cdist(val,train).min(axis=1)
    return dict(energy=energy(x[:EVAL],test[:EVAL]),mean_error=float(np.linalg.norm(raw.mean(axis=0)-exact['mu'])),
        corr_error=abs(float(np.corrcoef(raw,rowvar=False)[0,1])-float(exact['corr'])),
        interval_error=float(np.mean(abs(interval-exact['interval']))),mass_error=float(np.mean(abs(mass-.90))),
        mode_error=abs(float(np.mean(raw[:,0]>0))-float(exact['mode'])),
        predictive_energy=energy(pr[:EVAL]/pred_sd,test_pred[:EVAL]/pred_sd),
        predictive_event_error=abs(float(np.mean(pr[:,0]>0))-float(exact['predictive_event'])),
        close=float(np.mean(nn<np.quantile(ref_nn,.05))))


def run() -> tuple[list[Row],list[Row],list[Row],dict[str,dict[str,Array]]]:
    """Compare IID reference fits and a separate MCMC-trained nonlinear fit."""
    rows: list[Row]=[]; diagnostics: list[Row]=[]; timing: list[Row]=[]; examples={}
    references={p:Reference.build(p) for p in ('Gaussian','Nonlinear')}
    exacts={p:r.summary() for p,r in references.items()}
    for case in CASES:
        posterior='Gaussian' if case=='Gaussian-iid' else 'Nonlinear'
        ref,exact=references[posterior],exacts[posterior]
        for seed in SEEDS:
            base=seed*100000+(0 if posterior=='Gaussian' else 10000000)
            rng=np.random.default_rng(base)
            # Pair validation/test/oracle and predictive noise between nonlinear cases.
            val_raw,test_raw,oracle_raw=(posterior_draw(posterior,rng,n) for n in (N,TEST,RELEASE))
            pn=rng.normal(size=(RELEASE,D)); tp=predictive(test_raw,rng.normal(size=(TEST,D)),posterior)
            started=perf_counter()
            if case=='Nonlinear-MCMC':
                train_raw,diag=mcmc_draw(np.random.default_rng(base+100)); diagnostics.append(dict(seed=seed,**diag))
            else: train_raw=posterior_draw(posterior,np.random.default_rng(base+100),N)
            ref_seconds=perf_counter()-started
            mu,sd=train_raw.mean(axis=0),train_raw.std(axis=0)
            train,val,test,oracle=((x-mu)/sd for x in (train_raw,val_raw,test_raw,oracle_raw))
            pred_sd=predictive(train_raw,np.random.default_rng(base+123).normal(size=(N,D)),posterior).std(axis=0)
            t0=perf_counter(); m,s=moments(train,1e-5); source_fit=perf_counter()-t0
            t0=perf_counter(); noise=np.random.default_rng(base+200).multivariate_normal(m,s,RELEASE); source_gen=perf_counter()-t0
            t0=perf_counter(); fitted,probe=(rng.multivariate_normal(m,s,N) for _ in range(2)); init_fit=perf_counter()-t0
            samples={'Gaussian':(noise,'fixed',source_fit,source_gen),'Oracle':(oracle,'known posterior',0.,0.)}
            t0=perf_counter(); gmm=fit_gmm(train,val,base+300); fit=perf_counter()-t0
            t0=perf_counter(); sample=mixture_sample(gmm,np.random.default_rng(base+301),RELEASE); gen=perf_counter()-t0
            samples['GMM']=(sample,str(gmm.n_components),fit,gen)
            t0=perf_counter(); h=fit_kde(train,val,base+400); fit=perf_counter()-t0
            t0=perf_counter(); sample=kde_sample(train,np.random.default_rng(base+401),RELEASE,h); gen=perf_counter()-t0
            samples['KDE']=(sample,str(h),fit,gen)
            for name,mean_only in (('Mean-only',True),('LGT',False)):
                t0=perf_counter(); fields,k=fit_flow(train,val,fitted,probe,base+500,mean_only); fit=perf_counter()-t0
                t0=perf_counter(); sample=apply_flow(noise,fields,k); gen=perf_counter()-t0
                samples[name]=(sample,str(k),source_fit+init_fit+fit,source_gen+gen)
            t0=perf_counter(); sample=train[np.random.default_rng(base+600).integers(N,size=RELEASE)]; gen=perf_counter()-t0
            samples['Resample']=(sample,'fixed',0.,gen)
            for name in MODELS:
                sample,selected,fit,gen=samples[name]
                rows.append(dict(case=case,seed=seed,model=name,selected=selected,
                    **evaluate(sample,train,val,test,mu,sd,ref,exact,pn,tp,pred_sd)))
                if name!='Oracle': timing.append(dict(case=case,seed=seed,model=name,reference_seconds=ref_seconds,fit_seconds=fit,generation_seconds=gen))
            if seed==SEEDS[0]: examples[case]={'Test':test_raw,**{n:s[0]*sd+mu for n,s in samples.items()}}
            print(f'{case} seed {seed}: GMM={gmm.n_components}; KDE={h}; mean/LGT={samples["Mean-only"][1]}/{samples["LGT"][1]}',flush=True)
    return rows,diagnostics,timing,examples


def figures(rows: list[Row],examples: dict[str,dict[str,Array]],out: Path) -> None:
    """Plot joint geometry, posterior and predictive discrepancies."""
    out.mkdir(exist_ok=True)
    for fields,filename in [(('energy','interval_error','mode_error'),'posterior-fidelity.png'),(('predictive_energy','predictive_event_error','mass_error'),'predictive-credible.png')]:
        fig,axes=plt.subplots(3,3,figsize=(10.5,8),layout='constrained')
        for i,case in enumerate(CASES):
            for ax,k in zip(axes[i],fields):
                for j,name in enumerate(MODELS):
                    a=np.array([float(r[k]) for r in rows if r['case']==case and r['model']==name]); ax.scatter([j]*len(a),a,s=15,alpha=.7);ax.hlines(a.mean(),j-.22,j+.22)
                ax.set(title=f'{case}: {k}',ylabel='Lower is better'); ax.set_xticks(range(len(MODELS)),['Gauss','GMM','KDE','Mean','LGT','Resamp','Oracle'],rotation=30,ha='right');ax.grid(alpha=.2)
        fig.savefig(out/filename,dpi=130,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(11,4.8),layout='constrained',sharex=True,sharey=True)
    for i,case in enumerate(CASES[1:]):
        for ax,name in zip(axes[i],('Test','Gaussian','GMM','Mean-only','LGT')):
            a=examples[case][name][:600];ax.scatter(a[:,0],a[:,1],s=7,alpha=.45);ax.set(title=f'{case}: {name}',xlabel='Theta 1',ylabel='Theta 2' if name=='Test' else '');ax.grid(alpha=.2)
    fig.suptitle('Nonlinear posterior: uncurated first-seed draws')
    fig.savefig(out/'posterior-geometry.png',dpi=130,bbox_inches='tight');plt.close(fig)


def write_rows(path: Path,rows: list[Row]) -> None:
    """Write stable numerical evidence with eight decimal places."""
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows: writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--timings',action='store_true',help='write machine-dependent timings.csv; not deterministic evidence')
    args=parser.parse_args();rows,diagnostics,timing,examples=run();out=Path(__file__).parent
    write_rows(out/'results.csv',rows);write_rows(out/'mcmc-diagnostics.csv',diagnostics)
    if args.timings: write_rows(out/'timings.csv',timing)
    for p in ('Gaussian','Nonlinear'):
        exact=Reference.build(p).summary();print(f'\n{p} population: {exact}')
    for case in CASES:
        print(f'\n{case}: five-seed means'); print(f'{"model":12s} '+' '.join(f'{m:>22s}' for m in METRICS))
        for name in MODELS:
            a=[r for r in rows if r['case']==case and r['model']==name]
            print(f'{name:12s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):22.5f}' for m in METRICS))
    print('\nMCMC diagnostics (classical split R-hat; not proof of convergence)')
    for r in diagnostics: print(', '.join(f'{k}={v:.4f}' if isinstance(v,float) else f'{k}={v}' for k,v in r.items()))
    figures(rows,examples,out/'figures')
    from figures_print import print_figures
    print_figures(rows, examples, out/'figures'/'print', models=MODELS, cases=CASES)


if __name__=='__main__': main()
