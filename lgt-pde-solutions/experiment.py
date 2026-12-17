"""Distribution and physical consistency of reduced-order elliptic PDE generators.

Independent synthetic material parameters; a conservative discrete solver is the
reference. All learned model settings use training/validation, never test data.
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
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.mixture import GaussianMixture
from flow import apply_flow, energy, fit_flow, moments

Array = NDArray[np.float64]
Process = Literal['Gaussian material','Mixture material']
Row = dict[str, str | int | float]
CELLS, RANK, N, RELEASE = 64, 5, 400, 800
SEEDS = (11,23,37,51,79)
PROCESSES = ('Gaussian material','Mixture material')
MODELS = ('Gaussian-POD','GMM-POD','Mean-only-POD','LGT-POD','GMM-GP','GMM-solve',
          'LGT-Galerkin','LGT-solve','Oracle-POD','Oracle-solve')
METRICS = ('joint_energy','field_energy','qoi_w1','qoi_mass_error','qoi_width',
           'relative_l2','residual','flux_balance','work_balance','boundary')
X = np.linspace(0.,1.,CELLS+1)
DX = 1./CELLS
MID = (X[1:]+X[:-1])/2
FORCE = 1.+.4*np.sin(2*np.pi*X[1:-1])
BASIS = np.column_stack((np.ones(CELLS),np.sin(2*np.pi*MID),np.cos(2*np.pi*MID),np.sin(4*np.pi*MID)))


def material(process: Process,rng: np.random.Generator,n: int) -> Array:
    """Four log-conductivity coefficients with a Gaussian or nonlinear mixture law."""
    if n<1 or process not in PROCESSES:
        raise ValueError('Invalid process or sample size')
    z=rng.normal(size=(n,4))
    if process=='Gaussian material':
        return z@np.array([[.35,.10,0.,0.],[0.,.55,.18,0.],[0.,0.,.40,.08],[0.,0.,0.,.28]])
    sign=np.where(rng.random(n)<.30,1.,-1.)
    a=.55*sign+.23*z[:,0]
    return np.column_stack((a,.80*sign+.25*z[:,1],.35*np.sin(2*a)+.20*z[:,2],.22*a*a+.15*z[:,3]))


def conductivity(theta: Array) -> Array:
    """Positive midpoint conductivity for each generated material."""
    if theta.ndim!=2 or theta.shape[1]!=4 or not np.isfinite(theta).all():
        raise ValueError('Expected finite (n,4) material coefficients')
    a=np.exp(theta@BASIS.T)
    if not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('Conductivity overflow or underflow')
    return a


def flux(theta: Array,u: Array) -> Array:
    """Conservative edge flux q=-a du/dx."""
    if u.shape!=(len(theta),CELLS+1) or not np.isfinite(u).all():
        raise ValueError('Invalid field shape or values')
    return -conductivity(theta)*np.diff(u,axis=1)/DX


def solve(theta: Array) -> Array:
    """Exact (up to rounding) solution of the conservative finite-difference system.

    q_j=q_0+h*sum_{i<=j} f_i; the zero boundary difference fixes q_0.
    """
    a=conductivity(theta)
    inc=np.r_[0.,DX*np.cumsum(FORCE)]
    inv=1/a
    q0=-(inv@inc)/inv.sum(axis=1)
    q=q0[:,None]+inc
    interior=-DX*np.cumsum(q/a,axis=1)[:,:-1]
    return np.column_stack((np.zeros(len(theta)),interior,np.zeros(len(theta))))


def operator(theta: Array,u: Array) -> Array:
    """Discrete -div(a grad u) at interior grid points."""
    return np.diff(flux(theta,u),axis=1)/DX


@dataclass(frozen=True)
class POD:
    """Train-only affine rank-five orthonormal interior basis, homogeneous boundary."""
    mean: Array
    modes: Array

    @classmethod
    def fit(cls,u: Array) -> POD:
        if u.ndim!=2 or u.shape[1]!=CELLS+1 or len(u)<=RANK:
            raise ValueError('Invalid POD snapshots')
        if not np.allclose(u[:,[0,-1]],0.):
            raise ValueError('POD requires homogeneous Dirichlet snapshots')
        x=u[:,1:-1]; m=x.mean(axis=0)
        _,_,vt=np.linalg.svd(x-m,full_matrices=False)
        # Fix each singular vector's arbitrary sign for stable cross-runner output.
        modes=vt[:RANK].T
        signs=np.sign(modes[np.argmax(abs(modes),axis=0),np.arange(RANK)])
        return cls(m,modes*signs)

    def encode(self,u: Array) -> Array:
        """Euclidean POD coordinates on the uniform interior mesh."""
        return (u[:,1:-1]-self.mean)@self.modes

    def decode(self,c: Array) -> Array:
        """Reconstruct with exact homogeneous boundary values."""
        if c.ndim!=2 or c.shape[1]!=self.modes.shape[1]:
            raise ValueError('Invalid POD coefficients')
        return np.column_stack((np.zeros(len(c)),self.mean+c@self.modes.T,np.zeros(len(c))))

    def galerkin(self,theta: Array) -> Array:
        """Solve the affine reduced Galerkin equation for each generated parameter."""
        a=conductivity(theta)
        modes=np.pad(self.modes,((1,1),(0,0)))
        mean=np.r_[0.,self.mean,0.]
        gradients=np.diff(modes,axis=0)/DX
        gmean=np.diff(mean)/DX
        # Galerkin weak form with midpoint edge quadrature and interior load.
        stiffness=DX*np.einsum('ei,ne,ej->nij',gradients,a,gradients)
        rhs=DX*(FORCE@self.modes-np.einsum('ei,ne,e->ni',gradients,a,gmean))
        c=np.linalg.solve(stiffness,rhs[:,:,None])[:,:,0]
        return self.decode(c)


@dataclass(frozen=True)
class Scale:
    """Training-only coordinate scaling with explicit inverse transformation."""
    mean: Array
    sd: Array

    @classmethod
    def fit(cls,x: Array) -> Scale:
        if x.ndim!=2 or not np.isfinite(x).all():
            raise ValueError('Invalid training array')
        sd=x.std(axis=0)
        if np.any(sd<1e-12):
            raise ValueError('Degenerate coordinates')
        return cls(x.mean(axis=0),sd)

    def transform(self,x: Array) -> Array:
        return (x-self.mean)/self.sd

    def inverse(self,x: Array) -> Array:
        return x*self.sd+self.mean


def mixture_sample(model: GaussianMixture,rng: np.random.Generator,n: int) -> Array:
    """Independent draws from the fitted joint coefficient mixture."""
    ids=rng.choice(model.n_components,size=n,p=model.weights_)
    out=np.empty((n,model.means_.shape[1]))
    for i,(m,s) in enumerate(zip(model.means_,model.covariances_)):
        mask=ids==i
        out[mask]=rng.multivariate_normal(m,s,int(mask.sum()))
    return out


def fit_gmm(train: Array,val: Array,seed: int) -> GaussianMixture:
    """Select mixture size by independent latent-space validation energy."""
    candidates=[]
    for k in (1,2,4,8):
        model=GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,
                              n_init=3,max_iter=400,random_state=seed).fit(train)
        if not model.converged_:
            raise RuntimeError(f'GMM {k} did not converge')
        score=energy(mixture_sample(model,np.random.default_rng(seed+1),len(val)),val)
        candidates.append((score,k,model))
    return min(candidates,key=lambda v:v[:2])[2]


def fit_gp(theta: Array,c: Array,vt: Array,vc: Array,cs: Scale) -> tuple[GaussianProcessRegressor,float]:
    """Deterministic GP mean emulator of POD coefficients; select by field L2 error.

    Independent outputs share a fixed RBF kernel, small nugget, no likelihood tuning.
    Orthonormal POD makes unscaled coefficient squared error equal field squared error.
    """
    candidates=[]
    for length in (.5,1.,2.,4.):
        model=GaussianProcessRegressor(kernel=RBF(length_scale=length,length_scale_bounds='fixed'),
                                      alpha=1e-6,optimizer=None,normalize_y=False).fit(theta,cs.transform(c))
        score=float(np.mean((cs.inverse(model.predict(vt))-vc)**2))
        candidates.append((score,length,model))
    _,length,model=min(candidates,key=lambda v:v[:2])
    return model,length


def relative_norm(x: Array,ref: Array) -> Array:
    """Row-wise relative L2 error, for nonzero reference fields."""
    return np.linalg.norm(x-ref,axis=1)/np.maximum(np.linalg.norm(ref,axis=1),1e-12)


def qoi(u: Array) -> Array:
    """Spatial mean of u via trapezoidal rule (both boundaries zero)."""
    return DX*(u[:,1:-1].sum(axis=1)+.5*(u[:,0]+u[:,-1]))


def scaled_energy(x: Array,y: Array) -> float:
    """Energy V-statistic without an additional dimensional normalisation."""
    return float(2*cdist(x,y).mean()-cdist(x,x).mean()-cdist(y,y).mean())


def evaluate(theta: Array,u: Array,test_theta: Array,test_u: Array,ts: Scale,field_scale: float) -> dict[str,float]:
    """Distribution fidelity plus paired physical consistency for each material."""
    true=solve(theta)
    q=flux(theta,u)
    r=np.diff(q,axis=1)/DX-FORCE
    work=DX*(FORCE*u[:,1:-1]).sum(axis=1)
    diss=DX*(conductivity(theta)*(np.diff(u,axis=1)/DX)**2).sum(axis=1)
    f_norm=np.linalg.norm(FORCE)
    total=DX*FORCE.sum()
    # Equal weight to the standardised material block and globally scaled field block.
    ug=u[:N,1:-1]/(field_scale*np.sqrt(CELLS-1)); ut=test_u[:N,1:-1]/(field_scale*np.sqrt(CELLS-1))
    t=ts.transform(theta[:N])/2.; tt=ts.transform(test_theta[:N])/2.
    qu,qt=qoi(u),qoi(test_u)
    lo,hi=np.quantile(qu,[.05,.95])
    return dict(joint_energy=scaled_energy(np.column_stack((t,ug)),np.column_stack((tt,ut))),
                field_energy=scaled_energy(ug,ut),qoi_w1=float(wasserstein_distance(qu,qt)),
                qoi_mass_error=abs(float(np.mean((qt>=lo)&(qt<=hi)))-.90),qoi_width=float(hi-lo),
                relative_l2=float(relative_norm(u,true).mean()),residual=float((np.linalg.norm(r,axis=1)/f_norm).mean()),
                flux_balance=float((abs(q[:,-1]-q[:,0]-total)/abs(total)).mean()),
                work_balance=float((abs(diss-work)/np.maximum(abs(work),1e-12)).mean()),
                boundary=float(np.max(abs(u[:,[0,-1]]))))


def run() -> tuple[list[Row],dict[str,dict[str,tuple[Array,Array]]]]:
    """Five independent replications; pair decoder variants on the same material draws."""
    rows: list[Row]=[]; examples={}
    for process in PROCESSES:
        for seed in SEEDS:
            base=seed*100000+(0 if process==PROCESSES[0] else 10000000)
            rng=np.random.default_rng(base)
            tr,va,te,oracle=(material(process,rng,n) for n in (N,N,RELEASE,RELEASE))
            u,v,t,o=map(solve,(tr,va,te,oracle))
            pod=POD.fit(u); c,vc=pod.encode(u),pod.encode(v)
            ts,cs=Scale.fit(tr),Scale.fit(c)
            train=np.column_stack((ts.transform(tr),cs.transform(c)))
            val=np.column_stack((ts.transform(va),cs.transform(vc)))
            scale=float(np.sqrt(np.mean((u[:,1:-1]-u[:,1:-1].mean(axis=0))**2)))
            m,s=moments(train,1e-5)
            fitted,probe,noise=(rng.multivariate_normal(m,s,n) for n in (N,N,RELEASE))
            fields_m,km=fit_flow(train,val,fitted,probe,base+100,True)
            fields_l,kl=fit_flow(train,val,fitted,probe,base+100,False)
            gmm=fit_gmm(train,val,base+200)
            g=mixture_sample(gmm,np.random.default_rng(base+201),RELEASE)
            l=apply_flow(noise,fields_l,kl)
            def decode(z: Array) -> tuple[Array,Array]:
                return ts.inverse(z[:,:4]),pod.decode(cs.inverse(z[:,4:]))
            gtheta,gu=decode(g); ltheta,lu=decode(l)
            gp,length=fit_gp(ts.transform(tr),c,ts.transform(va),vc,cs)
            samples={'Gaussian-POD':decode(noise),'GMM-POD':(gtheta,gu),
                     'Mean-only-POD':decode(apply_flow(noise,fields_m,km)),'LGT-POD':(ltheta,lu),
                     'GMM-GP':(gtheta,pod.decode(cs.inverse(gp.predict(g[:,:4])))),
                     'GMM-solve':(gtheta,solve(gtheta)),'LGT-Galerkin':(ltheta,pod.galerkin(ltheta)),
                     'LGT-solve':(ltheta,solve(ltheta)),'Oracle-POD':(oracle,pod.decode(pod.encode(o))),
                     'Oracle-solve':(oracle,o)}
            choices={'GMM-POD':str(gmm.n_components),'GMM-GP':f'components={gmm.n_components};length={length:g}',
                     'GMM-solve':str(gmm.n_components),'Mean-only-POD':str(km),'LGT-POD':str(kl),
                     'LGT-Galerkin':str(kl),'LGT-solve':str(kl)}
            for name in MODELS:
                theta,field=samples[name]
                rows.append(dict(process=process,seed=seed,model=name,selected=choices.get(name,'fixed'),
                                 **evaluate(theta,field,te,t,ts,scale)))
            if seed==SEEDS[0]: examples[process]={'Test':(te,t),**samples}
            print(f'{process} seed {seed}: GMM={gmm.n_components}; GP={length:g}; mean/LGT={km}/{kl}',flush=True)
    return rows,examples


def figures(rows: list[Row],examples: dict[str,dict[str,tuple[Array,Array]]],out: Path) -> None:
    """Original figures: fidelity, physics, and matched solution curves."""
    out.mkdir(exist_ok=True)
    labels=['Gauss','GMM','Mean','LGT','GP','GMM-solve','Galerkin','LGT-solve','Oracle-POD','Oracle']
    for fields,file in [(('joint_energy','field_energy','qoi_w1'),'distribution-fidelity.png'),
                        (('relative_l2','residual','flux_balance'),'physics-consistency.png')]:
        fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
        for i,p in enumerate(PROCESSES):
            for ax,k in zip(axes[i],fields):
                for j,name in enumerate(MODELS):
                    a=np.array([float(r[k]) for r in rows if r['process']==p and r['model']==name])
                    if file=='physics-consistency.png': a=np.maximum(a,1e-14)
                    ax.scatter([j]*len(a),a,s=14,alpha=.7);ax.hlines(a.mean(),j-.22,j+.22)
                if file=='physics-consistency.png':ax.set_yscale('log')
                ax.set(title=f'{p}: {k}',ylabel='Lower is better');ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right');ax.grid(axis='y',alpha=.2)
        fig.savefig(out/file,dpi=130,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,5.6),layout='constrained')
    for i,p in enumerate(PROCESSES):
        e=examples[p]
        for ax,name in zip(axes[i],('GMM-POD','LGT-POD','LGT-Galerkin')):
            theta,u=e[name];exact=solve(theta[:1]);ax.plot(X,exact[0],label='Paired full solve',lw=2)
            ax.plot(X,u[0],'--',label=name);ax.set(title=f'{p}: {name}',xlabel='x',ylabel='u(x)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('First generated material, first seed; paired solution consistency')
    fig.savefig(out/'paired-solutions.png',dpi=130,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows,examples=run();out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.10g}' if isinstance(v,float) else v for k,v in row.items()})
    for process in PROCESSES:
        print(f'\n{process}: five-seed means'); print(f'{"model":17s} '+' '.join(f'{m:>14s}' for m in METRICS))
        for name in MODELS:
            a=[r for r in rows if r['process']==process and r['model']==name]
            print(f'{name:17s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):14.6g}' for m in METRICS))
    figures(rows,examples,out/'figures')
    from figures_print import print_figures
    print_figures(rows, examples, out/'figures'/'print', models=MODELS, processes=PROCESSES, grid=X, solve=solve)


if __name__=='__main__':
    main()
