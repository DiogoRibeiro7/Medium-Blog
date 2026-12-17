"""Synthetic tabular generation with independent fidelity, utility and privacy diagnostics."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit, ndtr, ndtri
from scipy.stats import rankdata, wasserstein_distance
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from torch import nn

Array = NDArray[np.float64]
Process = Literal['Gaussian', 'Nonlinear']
D, N = 6, 600
SEEDS = (11, 23, 37, 51, 79)
MODELS = ('Gaussian', 'Copula', 'GMM', 'KDE', 'Mean-only', 'LGT', 'VAE', 'Bootstrap', 'Oracle')
METRICS = ('energy', 'marginal_w1', 'corr_rmse', 'joint_tail_error', 'invalid', 'tstr_rmse', 'close', 'exact', 'mia_auc')


def simulate(process: Process, rng: np.random.Generator, n: int) -> Array:
    """Draw independent six-column records; last column is a response."""
    if n < 1 or process not in ('Gaussian', 'Nonlinear'):
        raise ValueError('Invalid data-generating process or sample size')
    z = rng.normal(size=(n, D))
    if process == 'Gaussian':
        x = z.copy()
        x[:, 1] = .65*z[:, 0] + .75*z[:, 1]
        x[:, 2] = -.45*z[:, 0] + .8*z[:, 2]
        x[:, 3] = .4*z[:, 0] + .6*z[:, 1] + .7*z[:, 3]
        x[:, 4] = .6*x[:, 3] + .55*z[:, 4]
        x[:, 5] = .8*x[:, 0] - .6*x[:, 1] + .45*x[:, 2] + .5*x[:, 4] + .6*z[:, 5]
        return x
    mode = rng.choice(3, size=n, p=[.65, .25, .10])
    x0 = np.array([-1.2, 1., 3.])[mode] + np.array([.55, .4, .45])[mode]*z[:, 0]
    x1 = np.sin(1.7*x0) + .25*z[:, 1]
    x2 = .45*x0**2 + (.22 + .12*abs(x0))*z[:, 2]
    total = np.exp(.32*x0 + .42*z[:, 3])
    component = total*expit(1.1*x1 - .35*x0 + .55*z[:, 4])
    y = .8*x1 + .4*x2 - .5*x0 + .6*component + (.28+.08*abs(x0))*z[:, 5]
    return np.column_stack((x0, x1, x2, total, component, y))


def matrix_root(a: Array, inverse: bool = False) -> Array:
    """Symmetric PSD matrix root; inverse requires positive definiteness."""
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError('Expected a finite square matrix')
    s, u = np.linalg.eigh((a+a.T)/2)
    if s.min() < -1e-8 or (inverse and s.min() <= 0):
        raise ValueError('Matrix not PSD or inverse root not SPD')
    s = np.maximum(s, 0.)
    return (u*(1/np.sqrt(s) if inverse else np.sqrt(s)))@u.T


def rbf(x: Array, y: Array, sigma: float) -> Array:
    """RBF kernel in training-standardised coordinates."""
    if sigma <= 0 or x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError('Invalid kernel inputs')
    return np.exp(-cdist(x,y,'sqeuclidean')/(2*sigma*sigma))


def moments(x: Array, ridge: float) -> tuple[Array, Array]:
    """Population-normalised empirical covariance plus isotropic ridge."""
    m = x.mean(axis=0)
    c = x-m
    return m, c.T@c/len(x)+ridge*np.eye(x.shape[1])


def energy(x: Array, y: Array) -> float:
    """Energy V-statistic, scaled by sqrt(d), on the complete record."""
    return float((2*cdist(x,y).mean()-cdist(x,x).mean()-cdist(y,y).mean())/np.sqrt(x.shape[1]))


def nearest(x: Array, target: Array) -> Array:
    """Nearest Euclidean distance from each row of x to target."""
    return cdist(x,target).min(axis=1)


@dataclass(frozen=True)
class Step:
    """One fixed transport field, applicable to fresh source particles."""
    landmarks: Array
    sigma: float
    a: Array
    c: Array
    tau: float

    def velocity(self, x: Array) -> Array:
        """Evaluate the full RBF-metric pullback (bandwidth factors cancel)."""
        k = rbf(x,self.landmarks,self.sigma)
        weights = (self.a+k@self.c.T)*k
        return weights@self.landmarks-weights.sum(axis=1,keepdims=True)*x

    def apply(self, x: Array) -> Array:
        """Advance particles by the stored step."""
        return x+self.tau*self.velocity(x)


@dataclass(frozen=True)
class Lift:
    """Fixed landmark feature space, target moments and regularisation."""
    landmarks: Array
    sigma: float
    w: Array
    mt: Array
    st: Array
    ridge: float

    @classmethod
    def build(cls, train: Array, landmarks: Array, sigma: float, ridge: float) -> Lift:
        """Construct the stabilised Nyström coordinates and target lift."""
        if ridge <= 0:
            raise ValueError('Positive covariance ridge required')
        w = matrix_root(rbf(landmarks,landmarks,sigma)+1e-9*np.eye(len(landmarks)),True)
        m,s = moments(rbf(train,landmarks,sigma)@w,ridge)
        return cls(landmarks,sigma,w,m,s,ridge)

    def source(self, x: Array) -> tuple[Array,Array]:
        """Lift the current particle distribution."""
        return moments(rbf(x,self.landmarks,self.sigma)@self.w,self.ridge)

    def objective(self, x: Array, mean_only: bool) -> float:
        """Half squared lifted distance, or its matched means-only ablation."""
        mp,sp = self.source(x)
        m = np.sum((mp-self.mt)**2)
        if mean_only:
            return float(m/2)
        sh = matrix_root(sp)
        return float((m+np.trace(sp+self.st-2*matrix_root(sh@self.st@sh)))/2)

    def step(self, x: Array, mean_only: bool) -> Step:
        """Compute closed-form Bures covariance correction and stored coefficients."""
        mp,sp = self.source(x)
        delta = np.zeros_like(sp)
        if not mean_only:
            sh,si = matrix_root(sp),matrix_root(sp,True)
            delta = si@matrix_root(sh@self.st@sh)@si-np.eye(len(sp))
        return Step(self.landmarks,self.sigma,self.w@(self.mt-mp-delta@mp),self.w@delta@self.w,1.)


def fit_flow(train: Array, val: Array, fitted: Array, probe: Array, noise: Array, seed: int, mean_only: bool) -> tuple[Array,str]:
    """Select step count by validation energy; no copy screen in this benchmark."""
    rng = np.random.default_rng(seed)
    x,z = fitted.copy(),probe.copy()
    stages: list[Step] = []
    best = (energy(z,val),0)
    bandwidth = float(np.median(pdist(train)))
    for sigma in bandwidth*np.geomspace(1.,.20,6):
        for _ in range(6):
            lift = Lift.build(train,train[rng.choice(len(train),48,replace=False)],float(sigma),1e-4)
            field = lift.step(x,mean_only)
            initial, velocity = lift.objective(x,mean_only),field.velocity(x)
            tau = 1.
            for _ in range(12):
                candidate = x+tau*velocity
                if lift.objective(candidate,mean_only) <= initial+1e-12:
                    break
                tau *= .5
            else:
                continue
            step = Step(field.landmarks,field.sigma,field.a,field.c,tau)
            x,z = candidate,step.apply(z)
            stages.append(step)
            score = energy(z,val)
            if score < best[0]:
                best = (score,len(stages))
    result = noise.copy()
    for step in stages[:best[1]]:
        result = step.apply(result)
    return result,str(best[1])


def copula_sample(train: Array, rng: np.random.Generator, n: int) -> Array:
    """Gaussian rank copula with interpolated empirical marginal quantiles."""
    ranks = rankdata(train,axis=0,method='average')
    latent = ndtri((ranks-.5)/len(train))
    cov = np.corrcoef(latent,rowvar=False)+1e-6*np.eye(train.shape[1])
    sd = np.sqrt(np.diag(cov)); cov = cov/sd[:,None]/sd[None,:]
    probs = ndtr(rng.multivariate_normal(np.zeros(train.shape[1]),cov,n))
    grid = (np.arange(len(train))+.5)/len(train)
    # Clamp outside observed marginal plotting positions: no tail extrapolation.
    return np.column_stack([np.interp(probs[:,j],grid,np.sort(train[:,j])) for j in range(train.shape[1])])


def gmm_sample(model: GaussianMixture, rng: np.random.Generator, n: int) -> Array:
    """Use a separate RNG for each validation/final draw from a fitted mixture."""
    ids = rng.choice(model.n_components,size=n,p=model.weights_)
    result = np.empty((n,model.means_.shape[1]))
    for j in range(model.n_components):
        mask = ids==j
        result[mask] = rng.multivariate_normal(model.means_[j],model.covariances_[j],int(mask.sum()))
    return result


def fit_gmm(train: Array, val: Array, seed: int) -> tuple[Array,str]:
    """Select full-covariance mixture size by validation energy, then draw fresh."""
    candidates: list[tuple[float,int,GaussianMixture]] = []
    for k in (1,2,4,8):
        model = GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,n_init=3,max_iter=300,random_state=seed)
        model.fit(train)
        if not model.converged_:
            raise RuntimeError(f'GMM {k} did not converge')
        score = energy(gmm_sample(model,np.random.default_rng(seed+100),len(val)),val)
        candidates.append((score,k,model))
    _,k,best = min(candidates,key=lambda v:v[0])
    return gmm_sample(best,np.random.default_rng(seed+101),len(val)),str(k)


def kde_sample(train: Array, rng: np.random.Generator, n: int, bandwidth: float) -> Array:
    """Isotropic Gaussian KDE sampling in the standardised coordinates."""
    if bandwidth <= 0:
        raise ValueError('Bandwidth must be positive')
    return train[rng.integers(len(train),size=n)]+bandwidth*rng.normal(size=(n,train.shape[1]))


def fit_kde(train: Array, val: Array, seed: int) -> tuple[Array,str]:
    """Select isotropic bandwidth by held-out energy."""
    h = min((.10,.20,.35,.55,.80),key=lambda h:energy(kde_sample(train,np.random.default_rng(seed),len(val),h),val))
    return kde_sample(train,np.random.default_rng(seed+1),len(val),h),str(h)


class VAE(nn.Module):
    """Small continuous beta-VAE with diagonal Gaussian encoder and decoder."""
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,8))
        self.decoder = nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,2*D))

    def encode(self,x: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
        """Encoder mean and bounded log variance."""
        mu,lv = self.encoder(x).chunk(2,dim=-1)
        return mu,lv.clamp(-6,3)

    def decode(self,z: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
        """Decoder mean and bounded log variance."""
        mu,lv = self.decoder(z).chunk(2,dim=-1)
        return mu,lv.clamp(-6,3)

    def loss(self,x: torch.Tensor,beta: float) -> torch.Tensor:
        """Gaussian negative log likelihood (up to constant) and beta-weighted KL."""
        m,l = self.encode(x)
        z = m+torch.exp(l/2)*torch.randn_like(m)
        mu,lv = self.decode(z)
        nll = .5*((x-mu).square()*torch.exp(-lv)+lv).sum(dim=1)
        kl = .5*(m.square()+l.exp()-1-l).sum(dim=1)
        return (nll+beta*kl).mean()

    @torch.no_grad()
    def generate(self,z: torch.Tensor,eps: torch.Tensor) -> Array:
        """Draw from the decoder likelihood, not merely its conditional mean."""
        mu,lv = self.decode(z)
        return (mu+torch.exp(lv/2)*eps).cpu().numpy()


def fit_vae(train: Array,val: Array,seed: int) -> tuple[Array,str]:
    """Fit two beta values; select using independent fixed validation draws."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_t = torch.from_numpy(train)
    rng = np.random.default_rng(seed+400)
    z,eps = torch.from_numpy(rng.normal(size=(len(val),4))),torch.from_numpy(rng.normal(size=val.shape))
    zf,ef = torch.from_numpy(rng.normal(size=(len(val),4))),torch.from_numpy(rng.normal(size=val.shape))
    best = (float('inf'),'',np.empty_like(val))
    for beta in (.1,1.):
        torch.manual_seed(seed)
        net = VAE().double()
        opt = torch.optim.Adam(net.parameters(),lr=.003)
        for epoch in range(1,121):
            for ids in torch.randperm(len(train_t)).split(128):
                opt.zero_grad(); loss = net.loss(train_t[ids],beta); loss.backward(); opt.step()
            if epoch in (30,60,120):
                score = energy(net.generate(z,eps),val)
                if score < best[0]:
                    best = (score,f'beta={beta};epoch={epoch}',net.generate(zf,ef))
    return best[2],best[1]


def regression_rmse(train: Array,test: Array) -> float:
    """Train a fixed quadratic ridge predictor on all five inputs; test on held-out truth."""
    transform = PolynomialFeatures(2,include_bias=False)
    x = transform.fit_transform(train[:,:-1]); y = train[:,-1]
    # Scale the generated design, using its own statistics only.
    mu,sd = x.mean(axis=0),np.maximum(x.std(axis=0),1e-8)
    model = Ridge(alpha=1.).fit((x-mu)/sd,y)
    pred = model.predict((transform.transform(test[:,:-1])-mu)/sd)
    return float(np.sqrt(np.mean((pred-test[:,-1])**2)))


def invalid_rate(x: Array, mu: Array, sd: Array, process: Process) -> float:
    """Structural feasibility of nonlinear raw records; not applicable to Gaussian control."""
    if process=='Gaussian':
        return float('nan')
    raw=x*sd+mu
    return float(np.mean((raw[:,3]<=0)|(raw[:,4]<=0)|(raw[:,4]>=raw[:,3])))


def membership_auc(release: Array, members: Array, nonmembers: Array) -> float:
    """Distance-based attack with equal member/nonmember candidate counts."""
    labels=np.r_[np.ones(len(members)),np.zeros(len(nonmembers))]
    scores=-np.r_[nearest(members,release),nearest(nonmembers,release)]
    return float(roc_auc_score(labels,scores))


def evaluate(x: Array,train: Array,val: Array,test: Array,mu: Array,sd: Array,process: Process) -> dict[str,float]:
    """Fidelity and held-out utility; diagnostics are not formal privacy guarantees."""
    off=np.triu_indices(D,1)
    q=np.quantile(train[:,[0,5]],.9,axis=0)
    def tail(a: Array) -> float:
        return float(np.mean((a[:,0]>q[0])&(a[:,5]>q[1])))
    nn=nearest(x,train)
    return dict(energy=energy(x,test),marginal_w1=float(np.mean([wasserstein_distance(x[:,j],test[:,j]) for j in range(D)])),
        corr_rmse=float(np.sqrt(np.mean((np.corrcoef(x,rowvar=False)[off]-np.corrcoef(test,rowvar=False)[off])**2))),
        joint_tail_error=abs(tail(x)-tail(test)),invalid=invalid_rate(x,mu,sd,process),tstr_rmse=regression_rmse(x,test),
        close=float(np.mean(nn<np.quantile(nearest(val,train),.05))),exact=float(np.mean(nn<=1e-10)),mia_auc=membership_auc(x,train,test))


def run() -> tuple[list[dict[str,str|int|float]], dict[str,dict[str,Array]]]:
    """Independent splits; paired Gaussian and kernel-flow source draws."""
    records: list[dict[str,str|int|float]]=[]
    plots: dict[str,dict[str,Array]]={}
    for process in ('Gaussian','Nonlinear'):
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            train,val,test,oracle=(simulate(process,rng,N) for _ in range(4))
            mu,sd=train.mean(axis=0),train.std(axis=0)
            train,val,test,oracle=((x-mu)/sd for x in (train,val,test,oracle))
            m,s=moments(train,1e-5)
            fitted,probe,noise=(rng.multivariate_normal(m,s,N) for _ in range(3))
            generated={'Gaussian':(noise,'fixed'),'Copula':(copula_sample(train,np.random.default_rng(seed+1000),N),'fixed'),
                       'Bootstrap':(train[np.random.default_rng(seed+2000).integers(N,size=N)],'fixed'),'Oracle':(oracle,'known DGP')}
            generated['GMM']=fit_gmm(train,val,seed+3000)
            generated['KDE']=fit_kde(train,val,seed+4000)
            generated['Mean-only']=fit_flow(train,val,fitted,probe,noise,seed+5000,True)
            generated['LGT']=fit_flow(train,val,fitted,probe,noise,seed+5000,False)
            generated['VAE']=fit_vae(train,val,seed+6000)
            trtr=regression_rmse(train,test)
            for name in MODELS:
                sample,selected=generated[name]
                records.append(dict(process=process,seed=seed,model=name,selected=selected,trtr_rmse=trtr,**evaluate(sample,train,val,test,mu,sd,process)))
            if seed==SEEDS[0]:
                plots[process]={'Test':test*sd+mu,**{name:sample*sd+mu for name,(sample,_) in generated.items()}}
    return records,plots


def figures(rows: list[dict[str,str|int|float]],plots: dict[str,dict[str,Array]],out: Path) -> None:
    """Seed-level fidelity/utility/privacy diagnostics and uncurated bivariate views."""
    out.mkdir(exist_ok=True)
    names=('Gauss','Copula','GMM','KDE','Mean','LGT','VAE','Copy','Oracle')
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for i,process in enumerate(('Gaussian','Nonlinear')):
        for ax,metric in zip(axes[i],('energy','corr_rmse','tstr_rmse')):
            for k,model in enumerate(MODELS):
                a=np.array([float(r[metric]) for r in rows if r['process']==process and r['model']==model])
                ax.scatter(np.repeat(k,len(a)),a,s=15,alpha=.7);ax.hlines(a.mean(),k-.24,k+.24)
            if metric=='tstr_rmse':
                ref=np.mean([float(r['trtr_rmse']) for r in rows if r['process']==process and r['model']=='Gaussian'])
                ax.axhline(ref,linestyle='--',linewidth=1,label='Real train / real test');ax.legend(fontsize=7)
            ax.set(title=f'{process}: {metric}',ylabel='Lower is better');ax.set_xticks(range(len(names)),names,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'fidelity-utility.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(12,5.4),layout='constrained',sharex=True,sharey=True)
    for ax,name in zip(axes.flat,('Test',*MODELS)):
        a=plots['Nonlinear'][name];ax.scatter(a[:,0],a[:,1],s=7,alpha=.45);ax.set(title=name,xlabel='Column 1',ylabel='Column 2');ax.grid(alpha=.15)
    fig.suptitle('Nonlinear data, first seed: uncurated draws')
    fig.savefig(out/'nonlinear-joint.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,metric,title in zip(axes,('invalid','close','mia_auc'),('Invalid structural constraints','Close to training rows','Distance attack AUC')):
        for i,model in enumerate(MODELS):
            a=np.array([float(r[metric]) for r in rows if r['process']=='Nonlinear' and r['model']==model]);ax.scatter(np.repeat(i,len(a)),a,s=15,alpha=.7);ax.hlines(a.mean(),i-.24,i+.24)
        if metric=='mia_auc': ax.axhline(.5,linestyle='--',linewidth=1)
        if metric=='close': ax.axhline(.05,linestyle='--',linewidth=1)
        ax.set(title=title);ax.set_xticks(range(len(names)),names,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'constraints-privacy.png',dpi=150,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows,plots=run();out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    print(f'{len(SEEDS)} seeds; {N} rows per independent split; {D} continuous columns')
    for process in ('Gaussian','Nonlinear'):
        print(f'\n{process}: mean held-out metrics over five seeds')
        print(f'{"model":12s} '+' '.join(f'{m:>12s}' for m in METRICS))
        for model in MODELS:
            vals=[r for r in rows if r['process']==process and r['model']==model]
            print(f'{model:12s} '+' '.join(f'{np.mean([float(r[m]) for r in vals]):12.4f}' for m in METRICS))
            if model in ('GMM','KDE','Mean-only','LGT','VAE'):
                print('  selected: '+', '.join(str(r['selected']) for r in vals))
        print('TRTR RMSE: '+f'{np.mean([float(r["trtr_rmse"]) for r in rows if r["process"]==process and r["model"]=="Gaussian"]):.4f}')
    figures(rows,plots,out/'figures')
    from figures_print import print_figures
    print_figures(rows, plots, out/'figures'/'print', models=MODELS)


if __name__=='__main__':
    main()
