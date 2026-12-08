"""Finite Gaussian RBF lifted transport, adapted from the Part 10 companion.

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


@dataclass(frozen=True)
class Geometry:
    """Mean squared RKHS displacement, projected displacement and their ratio."""
    desired: float
    projected: float
    ratio: float


def geometry(step: Step, x: Array) -> Geometry:
    """Weighted lifting ratio of the actual finite-landmark representer.

    Gram ridge affects the represented coefficients. The unregularised Gram
    gives the actual RKHS norm. The full RBF metric is sigma**-2 I.
    Undefined alignment at negligible desired power is assigned zero.
    """
    k = rbf(x, step.landmarks, step.sigma)
    alpha = step.a + k @ step.c.T
    gram = rbf(step.landmarks, step.landmarks, step.sigma)
    desired = float(np.mean(np.sum((alpha @ gram) * alpha, axis=1)))
    projected = float(np.mean(np.sum(step.velocity(x)**2, axis=1)) / step.sigma**2)
    if desired < -1e-12 or projected > desired + 1e-10 + 1e-6*max(desired, 0.):
        raise ValueError(f'Projection norm violation: {desired}, {projected}')
    desired = max(desired, 0.)
    ratio = min(1., projected / desired) if desired > 1e-14 else 0.
    return Geometry(desired, projected, ratio)
