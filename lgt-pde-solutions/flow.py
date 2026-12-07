"""Finite Gaussian RBF lifted transport, adapted from the Part 7 companion.

The full RBF pullback metric is used; checkpoint selection is on independent data.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist

Array = NDArray[np.float64]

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
    """Gaussian kernel on standardised reduced coordinates."""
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


