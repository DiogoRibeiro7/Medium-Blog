"""Finite-horizon distribution-change detection using kernel Gaussian lifts.

This applies the lifted distance, not the generative transport algorithm.
Calibrate independently on complete null streams to account for repeated scans.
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

Array = NDArray[np.float64]
Scenario = Literal['null', 'mean', 'variance', 'correlation', 'copula', 'serial']
REF, H, W, CP = 96, 120, 24, 48
TIMES = np.arange(W, H+1, 4)
IDS = TIMES[:, None]-W+np.arange(W)[None, :]
ALPHA, RIDGE = .05, .005
RANK, BATCH = 20, 24
N_CAL, N_NULL, N_ALT = 600, 600, 300
RHOS = (0., .5)
ALTS: tuple[Scenario, ...] = ('mean', 'variance', 'correlation', 'copula', 'serial')
METHODS = ('Lifted BW', 'Nystrom MMD', 'Full MMD', 'Energy', 'Gaussian GLR', 'CUSUM')


def simulate(rng: np.random.Generator, n: int, rho: float, scenario: Scenario) -> Array:
    """Independent bivariate streams; stationary null and permanent change.

    All innovation marginals are standard normal. A rho-only change preserves
    the one-time N(0,I) distribution; the copula shift preserves covariance.
    """
    if n < 1 or not 0 <= rho < 1 or scenario not in ('null', *ALTS):
        raise ValueError('Invalid simulation configuration')
    z = rng.normal(size=(n, 2))
    out = np.empty((n, REF+H, 2))
    for t in range(out.shape[1]):
        post = t >= REF+CP and scenario != 'null'
        eps = rng.normal(size=(n, 2))
        r = .8 if post and scenario == 'serial' else rho
        if post and scenario in ('correlation', 'copula'):
            corr = .7 if scenario == 'correlation' else .9*rng.choice([-1.,1.],size=n)
            eps[:,1] = corr*eps[:,0]+np.sqrt(1-corr**2)*eps[:,1]
        z = r*z+np.sqrt(1-r*r)*eps
        out[:,t] = z
        if post and scenario == 'mean':
            out[:,t,0] += .65
        if post and scenario == 'variance':
            out[:,t,0] *= 1.65
    return out


def lag_pairs(x: Array) -> Array:
    """Current and preceding observation, in chronological monitoring order."""
    if x.ndim != 3 or x.shape[-1] != 2 or x.shape[1] < 2:
        raise ValueError('Expected (streams, time, 2) observations')
    return np.concatenate((x[:,1:], x[:,:-1]),axis=-1)


def rbf(d2: Array, sigma: float) -> Array:
    """RBF similarity from squared Euclidean distances."""
    if sigma <= 0:
        raise ValueError('Bandwidth must be positive')
    return np.exp(-d2/(2*sigma*sigma))


def root(a: Array, inverse: bool = False) -> Array:
    """Batched symmetric positive-semidefinite square root."""
    s,u = np.linalg.eigh((a+np.swapaxes(a,-2,-1))/2)
    if s.min() < -1e-8 or (inverse and s.min() <= 0):
        raise ValueError('Expected PSD matrix (SPD for inverse root)')
    v = np.maximum(s,0)
    v = 1/np.sqrt(v) if inverse else np.sqrt(v)
    return (u*v[...,None,:])@np.swapaxes(u,-2,-1)


def cov(x: Array, ridge: float) -> Array:
    """Population-normalised covariance with isotropic ridge."""
    c = x-x.mean(axis=-2,keepdims=True)
    return np.swapaxes(c,-2,-1)@c/x.shape[-2]+ridge*np.eye(x.shape[-1])


def bures(s: Array, t: Array) -> Array:
    """Squared Bures covariance distance with broadcastable batch axes."""
    sh = root(s)
    a = sh@t@sh
    vals = np.linalg.eigvalsh((a+np.swapaxes(a,-2,-1))/2)
    if vals.min() < -1e-8:
        raise ValueError('Covariance product is not PSD')
    d = np.trace(s,axis1=-2,axis2=-1)+np.trace(t,axis1=-2,axis2=-1)-2*np.sqrt(np.maximum(vals,0)).sum(axis=-1)
    return np.maximum(d,0)


@dataclass(frozen=True)
class Design:
    """Fixed Nystrom system built from independent null design streams."""
    landmarks: Array
    sigma: float
    inverse_root: Array

    @classmethod
    def from_null(cls, rho: float, rng: np.random.Generator) -> Design:
        pool = lag_pairs(simulate(rng,24,rho,'null')).reshape(-1,4)
        sigma = float(np.median(pdist(pool[rng.choice(len(pool),512,replace=False)])))
        landmarks = pool[rng.choice(len(pool),RANK,replace=False)]
        gram = rbf(cdist(landmarks,landmarks,'sqeuclidean'),sigma)
        return cls(landmarks,sigma,root(gram+1e-8*np.eye(RANK),inverse=True))

    def features(self, x: Array) -> Array:
        """Map lag pairs to whitened landmark features."""
        k = rbf(cdist(x.reshape(-1,4),self.landmarks,'sqeuclidean'),self.sigma)
        return (k@self.inverse_root).reshape(*x.shape[:-1],-1)


def glr(ref: Array, win: Array) -> Array:
    """Ridge-stabilised Gaussian log-determinant contrast; no chi-square claim."""
    n,m = ref.shape[-2],win.shape[-2]
    s,t = cov(ref,.05)[:,None],cov(win,.05)
    delta = ref.mean(axis=-2)[:,None]-win.mean(axis=-2)
    pooled = (n*s+m*t)/(n+m)+(n*m/(n+m)**2)*delta[..., :,None]*delta[...,None,:]
    return (n+m)*np.linalg.slogdet(pooled)[1]-n*np.linalg.slogdet(s)[1]-m*np.linalg.slogdet(t)[1]


def cusum(x: Array) -> Array:
    """Two-sided per-channel mean CUSUM, k=.5; scan maximum of four charts."""
    ref,mon = x[:,:REF],x[:,REF:]
    z = (mon-ref.mean(axis=1,keepdims=True))/np.maximum(ref.std(axis=1,keepdims=True),1e-8)
    p = np.zeros((len(x),2)); q=p.copy(); out=np.empty((len(x),H))
    for i in range(H):
        p=np.maximum(0,p+z[:,i]-.5); q=np.maximum(0,q-z[:,i]-.5)
        out[:,i]=np.maximum(p.max(axis=1),q.max(axis=1))
    return out[:,TIMES-1]


def exact_scores(ref: Array, mon: Array, sigma: float) -> tuple[Array,Array]:
    """Exact RBF MMD squared and energy V-statistic on lag pairs."""
    mmd,energy=[],[]
    for a,b in zip(ref,mon):
        aa,ab,bb=(cdist(u,v,'sqeuclidean') for u,v in ((a,a),(a,b),(b,b)))
        ka,kab,kb=(rbf(v,sigma) for v in (aa,ab,bb))
        da,dab,db=(np.sqrt(v) for v in (aa,ab,bb))
        mmd.append(ka.mean()-2*kab[:,IDS].mean(axis=(0,2))+kb[IDS[:,:,None],IDS[:,None,:]].mean(axis=(1,2)))
        energy.append(2*dab[:,IDS].mean(axis=(0,2))-da.mean()-db[IDS[:,:,None],IDS[:,None,:]].mean(axis=(1,2)))
    return np.asarray(mmd),np.asarray(energy)


def scores(x: Array, design: Design) -> Array:
    """Compute all six statistics at identical monitoring times."""
    lagged=lag_pairs(x)
    ref,mon=lagged[:,:REF-1],lagged[:,REF-1:]
    z=design.features(lagged); r,w=z[:,:REF-1],z[:,REF-1:][:,IDS,:]
    mmd=np.sum((r.mean(axis=-2)[:,None]-w.mean(axis=-2))**2,axis=-1)
    bw=mmd+bures(cov(r,RIDGE)[:,None],cov(w,RIDGE))
    full,energy=exact_scores(ref,mon,design.sigma)
    return np.stack((bw,mmd,full,energy,glr(ref,mon[:,IDS,:]),cusum(x)),axis=-1)


def sample_scores(rng: np.random.Generator,n: int,rho: float,scenario: Scenario,design: Design) -> Array:
    """Bound memory by evaluating independent streams in batches."""
    return np.concatenate([scores(simulate(rng,min(BATCH,n-i),rho,scenario),design) for i in range(0,n,BATCH)])


def thresholds(cal: Array, alpha: float = ALPHA) -> Array:
    """Order statistic of stream maxima, strict exceedance.

    Marginal false-alarm control under exchangeable null streams conditional on
    independent design, not conditional on realised thresholds or references.
    """
    if cal.ndim!=3 or not 0<alpha<1 or not np.isfinite(cal).all():
        raise ValueError('Invalid calibration scores')
    k=int(np.ceil((len(cal)+1)*(1-alpha)))
    if k>len(cal):
        raise ValueError('Insufficient calibration streams')
    return np.sort(cal.max(axis=1),axis=0)[k-1]


def alarms(s: Array, limits: Array) -> NDArray[np.int64]:
    """First strict exceedance; H+1 represents right censoring."""
    a=s>limits[None,None,:]
    return np.where(a.any(axis=1),TIMES[a.argmax(axis=1)],H+1)


def wilson(k: int,n: int) -> tuple[float,float]:
    """95% Wilson interval for a binomial proportion."""
    z=1.959963984540054; p=k/n
    c=(p+z*z/(2*n))/(1+z*z/n)
    r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return float(max(0,c-r)),float(min(1,c+r))


def summarise(t: NDArray[np.int64],rho: float,scenario: Scenario,limits: Array) -> list[dict[str,str|int|float]]:
    """Null alarm probability or conditional detection and restricted delay."""
    rows=[]
    for j,name in enumerate(METHODS):
        x=t[:,j]; early=x<=CP if scenario!='null' else np.zeros(len(x),dtype=bool)
        eligible=x[~early]; hit=eligible<=H; k=int(hit.sum()); n=len(eligible)
        lo,hi=wilson(k,n)
        delay=np.minimum(eligible,H)-(CP if scenario!='null' else 0)
        rows.append(dict(rho=rho,scenario=scenario,method=name,n=len(x),threshold=float(limits[j]),early=int(early.sum()),eligible=n,alarms=k,rate=k/n,lo=lo,hi=hi,restricted=float(delay.mean()),conditional_median=float(np.median(delay[hit])) if k else float('nan')))
    return rows


def run() -> list[dict[str,str|int|float]]:
    """Independent design, calibration, null-test and alternative RNG streams."""
    rows=[]
    for i,rho in enumerate(RHOS):
        seeds=np.random.SeedSequence(20261207+i).spawn(3+len(ALTS))
        design=Design.from_null(rho,np.random.default_rng(seeds[0]))
        limits=thresholds(sample_scores(np.random.default_rng(seeds[1]),N_CAL,rho,'null',design))
        for k,scenario in enumerate(('null',*ALTS)):
            s=sample_scores(np.random.default_rng(seeds[k+2]),N_NULL if scenario=='null' else N_ALT,rho,scenario,design)
            rows.extend(summarise(alarms(s,limits),rho,scenario,limits))
    return rows


def figures(rows: list[dict[str,str|int|float]], output: Path) -> None:
    """Calibration, detection probability and restricted delay figures."""
    output.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),sharey=True,layout='constrained')
    for ax,rho in zip(axes,RHOS):
        data=[r for r in rows if r['rho']==rho and r['scenario']=='null']
        y=np.array([float(r['rate']) for r in data])
        ax.errorbar(np.arange(len(METHODS)),y,yerr=[y-np.array([float(r['lo']) for r in data]),np.array([float(r['hi']) for r in data])-y],fmt='o',capsize=3)
        ax.axhline(ALPHA,linestyle='--',linewidth=1,label='5% target')
        ax.set_xticks(range(len(METHODS)),METHODS,rotation=35,ha='right')
        ax.set(title=f'Null AR coefficient {rho:g}',ylim=(0,.13));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Any alarm by horizon (95% Wilson CI)');axes[0].legend(fontsize=8)
    fig.savefig(output/'false-alarms.png',dpi=150,bbox_inches='tight');plt.close(fig)
    for metric,filename,label in [('rate','detection-power.png','Detection | no early alarm'),('restricted','restricted-delay.png','Restricted delay (steps)')]:
        fig,axes=plt.subplots(2,1,figsize=(9,6.8),sharex=True,layout='constrained')
        for ax,rho in zip(axes,RHOS):
            for i,name in enumerate(METHODS):
                values=[float(next(r[metric] for r in rows if r['rho']==rho and r['scenario']==s and r['method']==name)) for s in ALTS]
                ax.plot(np.arange(len(ALTS))+(i-2.5)*.10,values,marker=['o','s','^','v','D','P'][i],label=name,linestyle='none',markersize=6)
            ax.set(title=f'Null AR coefficient {rho:g}',ylabel=label,ylim=(0,1.04) if metric=='rate' else (0,H-CP+3))
            ax.grid(axis='y',alpha=.2);ax.set_xticks(range(len(ALTS)),ALTS)
        axes[0].legend(ncol=3,fontsize=8,loc='best')
        fig.savefig(output/filename,dpi=150,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows=run(); out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    print(f'{N_CAL} calibration, {N_NULL} held-out null, {N_ALT} alternative streams per setting')
    print(f'Reference={REF}, horizon={H}, change after={CP}, window={W}, scan step=4, alpha={ALPHA}')
    for rho in RHOS:
        print(f'\nNull rho={rho:g}: held-out false alarm rate and restricted run length')
        for r in rows:
            if r['rho']==rho and r['scenario']=='null':
                print(f"{r['method']:14s} {r['rate']:.3f} [{r['lo']:.3f},{r['hi']:.3f}] RL={r['restricted']:.2f}")
        print('Alternative: conditional detection probability / restricted delay / early alarm fraction')
        print(f'{"method":14s} '+' '.join(f'{s:>21s}' for s in ALTS))
        for method in METHODS:
            data=[r for r in rows if r['rho']==rho and r['method']==method and r['scenario']!='null']
            print(f'{method:14s} '+' '.join(f"{r['rate']:.3f}/{r['restricted']:5.1f}/{r['early']/r['n']:.3f}".rjust(21) for r in data))
    figures(rows,out/'figures')
    from figures_print import print_figures
    print_figures(rows, out/'figures'/'print', methods=METHODS, alternatives=ALTS, rhos=RHOS, alpha=ALPHA, max_delay=H-CP+3)


if __name__=='__main__':
    main()
