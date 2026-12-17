"""Calibrated block anomaly detection on synthetic contextual observations.

Only normal blocks are used for fitting and calibration. The Gaussian lift
score is a distributional discrepancy, not a fitted generative transport.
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
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

Array = NDArray[np.float64]
Process = Literal['Linear', 'Nonlinear']
Scenario = Literal['normal', 'spike', 'context', 'cross', 'serial']
Row = dict[str, str | int | float]
LENGTH, D, RANK = 16, 6, 32
N_TRAIN, N_CAL, N_NULL, N_ALT = 180, 400, 600, 300
SEEDS = (11, 23, 37, 51, 79)
PROCESSES = ('Linear', 'Nonlinear')
ALTS = ('spike', 'context', 'cross', 'serial')
ALPHA, PREVALENCE, RIDGE = .05, .05, .005
POINT_MODELS = ('Robust MD', 'Isolation forest', 'LOF', 'One-class SVM')
METHODS = ('Lifted BW', 'Nystrom MMD', 'Gaussian contrast', *(
    f'{m} {a}' for m in POINT_MODELS for a in ('max', 'mean')))


def response(c: Array, process: Process) -> tuple[Array, Array]:
    """Odd conditional means and even positive conditional noise scales."""
    if process == 'Linear':
        return np.stack((1.1*c, -.8*c), axis=-1), np.full_like(c, .55)
    if process != 'Nonlinear':
        raise ValueError('Unknown process')
    mean = np.stack((1.4*np.sin(1.5*c), 1.0*np.tanh(1.4*c)), axis=-1)
    return mean, .30+.25*np.tanh(abs(c))


def simulate(process: Process, scenario: Scenario, rng: np.random.Generator, n: int) -> Array:
    """Independent blocks of context and two responses; all contexts observable.

    Cross/serial alternatives preserve conditional one-time marginals; context
    reverses both odd means, preserving the unconditional response-vector law.
    """
    if n < 1 or process not in PROCESSES or scenario not in ('normal', *ALTS):
        raise ValueError('Invalid simulation configuration')
    c = rng.normal(size=(n, LENGTH))
    mean, scale = response(c, process)
    corr = -.55 if scenario == 'cross' else .55
    eps = rng.multivariate_normal(np.zeros(2), [[1.,corr],[corr,1.]], (n,LENGTH))
    if scenario == 'serial':
        # Stationary AR(1) residuals with unchanged one-time covariance.
        for i in range(1,LENGTH):
            eps[:,i] = .8*eps[:,i-1]+.6*eps[:,i]
    y = (-mean if scenario == 'context' else mean) + scale[...,None]*eps
    if scenario == 'spike':
        ids = rng.integers(LENGTH,size=n)
        signs = rng.choice([-1.,1.],size=n)
        y[np.arange(n),ids,0] += 5*scale[np.arange(n),ids]*signs
    return np.concatenate((c[...,None],y),axis=-1)


def lag_pairs(x: Array) -> Array:
    """Current and previous context/response triples; never cross blocks."""
    if x.ndim != 3 or x.shape[1:] != (LENGTH,3) or not np.isfinite(x).all():
        raise ValueError('Invalid blocks')
    return np.concatenate((x[:,1:],x[:,:-1]),axis=-1)


def root(a: Array, inverse: bool = False) -> Array:
    """Batched symmetric PSD root, or SPD inverse root."""
    a=(a+np.swapaxes(a,-1,-2))/2
    s,u=np.linalg.eigh(a)
    if s.min() < -1e-8 or (inverse and s.min()<=0):
        raise ValueError('Invalid covariance spectrum')
    s=np.maximum(s,0.)
    return (u*(1/np.sqrt(s) if inverse else np.sqrt(s))[...,None,:])@np.swapaxes(u,-1,-2)


def rbf(x: Array, y: Array, sigma: float) -> Array:
    """Gaussian RBF similarities on standardised lag vectors."""
    if sigma <= 0:
        raise ValueError('Positive bandwidth required')
    return np.exp(-cdist(x,y,'sqeuclidean')/(2*sigma*sigma))


def covariance(x: Array, ridge: float) -> Array:
    """Population-normalised covariance, for a single or batched sample."""
    z=x-x.mean(axis=-2,keepdims=True)
    return np.swapaxes(z,-1,-2)@z/x.shape[-2]+ridge*np.eye(x.shape[-1])


def bures(s: Array, t: Array) -> Array:
    """Squared Bures covariance distance, with broadcastable batch axes."""
    sh=root(s); a=sh@t@sh
    vals=np.linalg.eigvalsh((a+np.swapaxes(a,-1,-2))/2)
    if vals.min() < -1e-8:
        raise ValueError('Covariance product not PSD')
    return np.maximum(np.trace(s,axis1=-2,axis2=-1)+np.trace(t,axis1=-2,axis2=-1)-2*np.sqrt(np.maximum(vals,0.)).sum(axis=-1),0.)


@dataclass(frozen=True)
class LiftDesign:
    """Normal-only finite feature design; matched mean and covariance statistics."""
    landmarks: Array
    sigma: float
    inverse_root: Array
    mean: Array
    cov: Array

    @classmethod
    def fit(cls, train: Array, rng: np.random.Generator) -> LiftDesign:
        """Fit common RBF/Nystrom coordinates using pooled normal lag rows."""
        sigma=float(np.median(pdist(train[rng.choice(len(train),512,replace=False)])))
        if sigma<=0:
            raise ValueError('Degenerate normal bandwidth')
        landmarks=train[rng.choice(len(train),RANK,replace=False)]
        w=root(rbf(landmarks,landmarks,sigma)+1e-9*np.eye(RANK),True)
        z=rbf(train,landmarks,sigma)@w
        return cls(landmarks,sigma,w,z.mean(axis=0),covariance(z,RIDGE))

    def score(self, blocks: Array) -> tuple[Array,Array]:
        """Return mean-only MMD squared and regularised Gaussian lift distance."""
        z=(rbf(blocks.reshape(-1,D),self.landmarks,self.sigma)@self.inverse_root).reshape(len(blocks),LENGTH-1,RANK)
        m=np.sum((z.mean(axis=1)-self.mean)**2,axis=1)
        return m,m+bures(self.cov,covariance(z,RIDGE))


@dataclass
class Detector:
    """Train-only scales and reference statistics for all detector families."""
    mu: Array
    sd: Array
    lift: LiftDesign
    ref_mean: Array
    ref_cov: Array
    n_ref: int
    robust: MinCovDet
    forest: IsolationForest
    lof: LocalOutlierFactor
    svm: OneClassSVM

    @classmethod
    def fit(cls, x: Array, seed: int) -> Detector:
        """Fit on clean normal blocks; fixed hyperparameters, no anomaly tuning."""
        raw=lag_pairs(x).reshape(-1,D)
        mu,sd=raw.mean(axis=0),raw.std(axis=0)
        if np.any(sd<=0):
            raise ValueError('Degenerate reference')
        train=(raw-mu)/sd
        rng=np.random.default_rng(seed)
        lift=LiftDesign.fit(train,rng)
        subset=train[rng.choice(len(train),1000,replace=False)]
        return cls(mu,sd,lift,train.mean(axis=0),covariance(train,.05),len(train),
                   MinCovDet(random_state=seed,support_fraction=.75).fit(subset),
                   IsolationForest(n_estimators=100,max_samples=256,random_state=seed,n_jobs=1).fit(train),
                   LocalOutlierFactor(n_neighbors=30,novelty=True,n_jobs=1).fit(train),
                   OneClassSVM(nu=.05,gamma='scale').fit(train))

    def scores(self, x: Array) -> Array:
        """Same lag representation; pointwise methods get max and mean aggregations."""
        blocks=(lag_pairs(x)-self.mu)/self.sd
        flat=blocks.reshape(-1,D)
        m,bw=self.lift.score(blocks)
        n,k=self.n_ref,blocks.shape[1]
        v=covariance(blocks,.05)
        delta=blocks.mean(axis=1)-self.ref_mean
        pool=(n*self.ref_cov+k*v)/(n+k)+(n*k/(n+k)**2)*delta[:,:,None]*delta[:,None,:]
        # Gaussian likelihood-inspired contrast; no iid chi-square calibration.
        contrast=(n+k)*np.linalg.slogdet(pool)[1]-n*np.linalg.slogdet(self.ref_cov)[1]-k*np.linalg.slogdet(v)[1]
        cols=[bw,m,contrast]
        point_scores=(self.robust.mahalanobis(flat),-self.forest.score_samples(flat),
                      -self.lof.score_samples(flat),-self.svm.score_samples(flat))
        for score in point_scores:
            score=score.reshape(len(blocks),-1)
            cols.extend((score.max(axis=1),score.mean(axis=1)))
        return np.column_stack(cols)


def threshold(cal: Array, alpha: float = ALPHA) -> Array:
    """Rank-calibrated strict exceedance for independent normal blocks."""
    if cal.ndim!=2 or len(cal)<1 or not 0<alpha<1 or not np.isfinite(cal).all():
        raise ValueError('Invalid calibration scores')
    k=int(np.ceil((len(cal)+1)*(1-alpha)))
    if k>len(cal):
        raise ValueError('Too few calibration blocks')
    return np.sort(cal,axis=0)[k-1]


def wilson(k: int, n: int) -> tuple[float,float]:
    """Conditional binomial interval on independent held-out blocks."""
    z=1.959963984540054; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den; r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(max(0,c-r)),float(min(1,c+r))


def operating_metrics(normal: Array, alt: Array, limit: float, prevalence: float = PREVALENCE) -> dict[str,float|int]:
    """Reweight AP to a specified prevalence, and report calibrated operating cost."""
    if not 0<prevalence<1 or not len(normal) or not len(alt):
        raise ValueError('Invalid evaluation sample or prevalence')
    n,k=len(normal),len(alt)
    fp,tp=int(np.sum(normal>limit)),int(np.sum(alt>limit))
    fpr,tpr=fp/n,tp/k
    labels=np.r_[np.zeros(n),np.ones(k)]
    scores=np.r_[normal,alt]
    weights=np.r_[np.full(n,(1-prevalence)/n),np.full(k,prevalence/k)]
    alarm=prevalence*tpr+(1-prevalence)*fpr
    lo,hi=wilson(tp,k); flo,fhi=wilson(fp,n)
    return dict(fp=fp,tp=tp,fpr=fpr,fpr_lo=flo,fpr_hi=fhi,tpr=tpr,tpr_lo=lo,tpr_hi=hi,
                roc_auc=float(roc_auc_score(labels,scores)),ap05=float(average_precision_score(labels,scores,sample_weight=weights)),
                precision05=float(prevalence*tpr/alarm) if alarm else float('nan'),
                cost05=float((1-prevalence)*fpr+10*prevalence*(1-tpr)))


def run() -> list[Row]:
    """Independent design/calibration/test; anomaly data only used for evaluation."""
    rows: list[Row]=[]
    for i,process in enumerate(PROCESSES):
        for seed in SEEDS:
            rngs=[np.random.default_rng(s) for s in np.random.SeedSequence([20261207,i,seed]).spawn(3+len(ALTS))]
            model=Detector.fit(simulate(process,'normal',rngs[0],N_TRAIN),seed)
            cal=model.scores(simulate(process,'normal',rngs[1],N_CAL)); limits=threshold(cal)
            normal=model.scores(simulate(process,'normal',rngs[2],N_NULL))
            for k,scenario in enumerate(ALTS):
                alt=model.scores(simulate(process,scenario,rngs[3+k],N_ALT))
                for j,name in enumerate(METHODS):
                    rows.append(dict(process=process,seed=seed,scenario=scenario,method=name,threshold=float(limits[j]),
                                     n_null=N_NULL,n_alt=N_ALT,**operating_metrics(normal[:,j],alt[:,j],float(limits[j]))))
            print(f'{process} seed {seed}: {len(METHODS)} detectors, {len(ALTS)} alternatives',flush=True)
    return rows


def figures(rows: list[Row], out: Path) -> None:
    """Original figures for calibrated recall, AP and normal false-positive rates."""
    out.mkdir(exist_ok=True)
    labels=['BW','Nys MMD','Gauss','MD max','MD mean','IF max','IF mean','LOF max','LOF mean','SVM max','SVM mean']
    for metric,file,title in [('tpr','calibrated-recall.png','Recall at calibrated 5% block FPR'),('ap05','precision-recall.png','Average precision at 5% prevalence')]:
        fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained',sharey=True)
        for i,p in enumerate(PROCESSES):
            for j,s in enumerate(ALTS):
                ax=axes[i,j]
                for k,m in enumerate(METHODS):
                    a=np.array([float(r[metric]) for r in rows if r['process']==p and r['scenario']==s and r['method']==m])
                    ax.scatter([k]*len(a),a,s=13,alpha=.6);ax.hlines(a.mean(),k-.24,k+.24)
                ax.axhline(.05,linestyle='--',linewidth=.8);ax.set(title=f'{p}: {s}',ylim=(0,1.04))
                ax.set_xticks(range(len(labels)),labels,rotation=70,ha='right');ax.grid(axis='y',alpha=.2)
        fig.suptitle(title);fig.savefig(out/file,dpi=130,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained',sharey=True)
    for ax,p in zip(axes,PROCESSES):
        for k,m in enumerate(METHODS):
            a=np.array([float(r['fpr']) for r in rows if r['process']==p and r['scenario']=='spike' and r['method']==m])
            ax.scatter([k]*len(a),a,s=20,alpha=.7);ax.hlines(a.mean(),k-.24,k+.24)
        ax.axhline(.05,linestyle='--');ax.set(title=p,ylabel='Held-out block false-positive rate');ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right');ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'false-positives.png',dpi=130,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows=run();out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for r in rows:
            writer.writerow({k:f'{v:.9g}' if isinstance(v,float) else v for k,v in r.items()})
    print(f'\n{len(SEEDS)} seeds; {N_TRAIN}/{N_CAL}/{N_NULL}/{N_ALT} train/calibration/null/alternative blocks; length {LENGTH}')
    for p in PROCESSES:
        print(f'\n{p}: means across seeds (FPR, then recall/AP per anomaly; AP reweighted to 5% prevalence)')
        print(f'{"method":23s} {"FPR":>7s} '+' '.join(f'{s:>16s}' for s in ALTS))
        for m in METHODS:
            a=[r for r in rows if r['process']==p and r['method']==m]
            fpr=np.mean([float(r['fpr']) for r in a if r['scenario']=='spike'])
            scores=[tuple(np.mean([float(r[k]) for r in a if r['scenario']==s]) for k in ('tpr','ap05')) for s in ALTS]
            print(f'{m:23s} {fpr:7.3f} '+' '.join(f'{t:.3f}/{ap:.3f}'.rjust(16) for t,ap in scores))
    figures(rows,out/'figures')
    from figures_print import print_figures
    print_figures(rows, out/'figures'/'print', methods=METHODS, processes=PROCESSES, alternatives=ALTS)


if __name__=='__main__':
    main()
