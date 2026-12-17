"""Controlled path-generation benchmark for lifted Gaussian transport.

Each example is an independently simulated bivariate trajectory. The structured
kernel is RBF on a differentiable map of levels, differences and log periodogram
features; its full pullback metric is used, not the Nyström metric. Tunable models
select settings on independent validation trajectories; test paths are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

Array = NDArray[np.float64]
Process = Literal['VAR', 'Switching']
T, C = 24, 2
D = T * C
N = 240
SEEDS = (11, 23, 37, 51, 79)
LAGS = (1, 2, 4, 8)
CROSS_LAGS = (-4, -2, -1, 0, 1, 2, 4)
MODELS = ('Gaussian', 'VAR-residual', 'Block bootstrap', 'LGT-level', 'LGT-temporal', 'Oracle')
METRICS = ('energy', 'acf', 'cross', 'spectrum', 'coherence', 'occupancy', 'dwell', 'close')


def root(a: Array, inverse: bool = False) -> Array:
    """Return the symmetric PSD square root, or SPD inverse square root."""
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError('Expected a finite square matrix')
    s, u = np.linalg.eigh((a + a.T) / 2)
    if s.min() < -1e-8 or (inverse and s.min() <= 0):
        raise ValueError('Matrix is not PSD (or SPD for inverse root)')
    s = np.maximum(s, 0)
    return (u * (1 / np.sqrt(s) if inverse else np.sqrt(s))) @ u.T


def simulate(process: Process, rng: np.random.Generator, n: int, burn: int = 120) -> Array:
    """Draw independent length-T paths after a burn-in; regimes are hidden."""
    if process not in ('VAR', 'Switching') or n < 1 or burn < 0:
        raise ValueError('Invalid process or sample size')
    x = np.zeros((n, C))
    regime = rng.integers(0, 2, size=n)
    a = np.array([[.72, .24], [-.18, .62]])
    b = np.array([[[.58, .26], [.18, .52]], [[.54, -.28], [-.22, .58]]])
    centers = np.array([[-1.4, -.7], [1.4, .7]])
    result = np.empty((n, T, C))
    for t in range(burn + T):
        if process == 'VAR':
            x = x @ a.T + rng.multivariate_normal([0, 0], [[.55, .22], [.22, .45]], n)
        else:
            regime ^= (rng.random(n) < .075).astype(int)
            mu = centers[regime]
            # Regime-specific nonlinear drift plus correlated shocks.
            x = mu + np.einsum('nij,nj->ni', b[regime], np.tanh(x - mu))
            x += rng.multivariate_normal([0, 0], [[.30, .11], [.11, .26]], n)
        if t >= burn:
            result[:, t-burn] = x
    return result


def flat(x: Array) -> Array:
    """Flatten paths without discarding the time ordering."""
    if x.ndim != 3 or x.shape[1:] != (T, C):
        raise ValueError('Expected (n, T, C) paths')
    return x.reshape(-1, D)


@dataclass(frozen=True)
class Representation:
    """Differentiable raw-level or temporal/spectral feature transform."""
    temporal: bool

    def linear(self) -> Array:
        """Rows of the linear level and optional first-difference map."""
        raw = np.eye(D) / np.sqrt(D)
        if not self.temporal:
            return raw
        diff = np.diff(np.eye(D).reshape(T, C, D), axis=0).reshape(-1, D)
        return np.vstack((raw, .7 * diff / np.sqrt(len(diff))))

    def evaluate(self, x: Array, *, jacobian: bool = False) -> tuple[Array, Array | None]:
        """Return features and, on request, their exact batch Jacobian."""
        if x.ndim != 2 or x.shape[1] != D or not np.isfinite(x).all():
            raise ValueError('Invalid flattened trajectories')
        linear = self.linear()
        values = x @ linear.T
        j = np.broadcast_to(linear, (len(x), *linear.shape)) if jacobian else None
        if not self.temporal:
            return values, j
        freq = np.arange(1, T//2 + 1)
        angle = 2*np.pi*freq[:, None]*np.arange(T)[None, :]/T
        # Explicit real and imaginary Fourier matrices: one feature per channel/frequency.
        real = np.einsum('ft,cd->fctd', np.cos(angle)/np.sqrt(T), np.eye(C)).reshape(-1, D)
        imag = np.einsum('ft,cd->fctd', -np.sin(angle)/np.sqrt(T), np.eye(C)).reshape(-1, D)
        re, im = x @ real.T, x @ imag.T
        power = re**2 + im**2
        scale = np.sqrt(power.shape[1])
        values = np.column_stack((values, np.log1p(power)/scale))
        if j is not None:
            jp = (2 * re[:, :, None] * real + 2 * im[:, :, None] * imag) / ((1 + power[:, :, None]) * scale)
            j = np.concatenate((j, jp), axis=1)
        return values, j


def rbf(x: Array, y: Array, sigma: float) -> Array:
    """Evaluate a Gaussian kernel in transformed coordinates."""
    if sigma <= 0:
        raise ValueError('Bandwidth must be positive')
    return np.exp(-cdist(x, y, 'sqeuclidean')/(2*sigma**2))


def moments(z: Array, ridge: float) -> tuple[Array, Array]:
    mu = z.mean(axis=0)
    centered = z - mu
    return mu, centered.T @ centered / len(z) + ridge*np.eye(z.shape[1])


@dataclass(frozen=True)
class Stage:
    """Stored transport velocity, computed using the full kernel metric."""
    rep: Representation
    landmark_features: Array
    sigma: float
    a: Array
    c: Array
    tau: float = 1.

    def velocity(self, x: Array) -> Array:
        features, j = self.rep.evaluate(x, jacobian=True)
        assert j is not None
        k = rbf(features, self.landmark_features, self.sigma)
        weights = (self.a + k @ self.c.T) * k
        v = weights @ self.landmark_features - weights.sum(axis=1, keepdims=True)*features
        # For k=RBF(psi(x),psi(y)), G=J^T J / sigma^2. The sigma factors
        # cancel in G^{-1} Dphi^* v, yielding the least-squares pullback.
        if not self.rep.temporal:
            return v*np.sqrt(D)
        jt = np.swapaxes(j, 1, 2)
        g = jt @ j
        rhs = jt @ v[:, :, None]
        return np.linalg.solve(g, rhs)[:, :, 0]

    def apply(self, x: Array) -> Array:
        return x + self.tau*self.velocity(x)


@dataclass(frozen=True)
class Lift:
    """Fixed landmark feature space, target moments and regularisation."""
    rep: Representation
    landmarks: Array
    sigma: float
    w: Array
    mean: Array
    cov: Array
    ridge: float

    @classmethod
    def build(cls, rep: Representation, train: Array, ids: NDArray[np.int64], sigma: float, ridge: float) -> Lift:
        if ridge <= 0:
            raise ValueError('Ridge must be positive')
        target_features, _ = rep.evaluate(train)
        landmarks = target_features[ids]
        w = root(rbf(landmarks, landmarks, sigma) + 1e-9*np.eye(len(ids)), True)
        mu, cov = moments(rbf(target_features, landmarks, sigma) @ w, ridge)
        return cls(rep, landmarks, sigma, w, mu, cov, ridge)

    def source_moments(self, x: Array) -> tuple[Array, Array]:
        z, _ = self.rep.evaluate(x)
        return moments(rbf(z, self.landmarks, self.sigma) @ self.w, self.ridge)

    def objective(self, x: Array) -> float:
        mu, cov = self.source_moments(x)
        sh = root(cov)
        return float((np.sum((mu-self.mean)**2) + np.trace(cov+self.cov-2*root(sh@self.cov@sh)))/2)

    def stage(self, x: Array) -> Stage:
        mu, cov = self.source_moments(x)
        sh, si = root(cov), root(cov, True)
        delta = si @ root(sh @ self.cov @ sh) @ si - np.eye(len(mu))
        return Stage(self.rep, self.landmarks, self.sigma, self.w @ (self.mean-mu-delta@mu), self.w@delta@self.w)


def energy(x: Array, y: Array) -> float:
    """Energy V-statistic on standardised paths, divided by sqrt(T*C)."""
    return float((2*cdist(x,y).mean()-cdist(x,x).mean()-cdist(y,y).mean())/np.sqrt(D))


def nearest(x: Array, train: Array) -> Array:
    return cdist(x,train).min(axis=1)


def fit_lgt(rep: Representation, train: Array, validation: Array, fitted: Array, probe: Array, noise: Array, seed: int) -> tuple[Array, int]:
    """Fit staged LGT; select a checkpoint using validation energy and copy screen."""
    rng = np.random.default_rng(seed)
    tf, _ = rep.evaluate(train)
    distance = cdist(tf, tf)
    bandwidth = float(np.median(distance[np.triu_indices(len(train),1)]))
    if bandwidth <= 0:
        raise ValueError('Degenerate training bandwidth')
    ref = nearest(validation, train)
    cutoff = np.quantile(ref, .05)
    def eligible(z: Array) -> bool:
        nn = nearest(z,train)
        return bool(np.median(nn) >= .95*np.median(ref) and np.mean(nn < cutoff) <= .10)
    x, z = fitted.copy(), probe.copy()
    steps: list[Stage] = []
    best = (energy(z, validation), 0) if eligible(z) else (float('inf'), -1)
    for sigma in bandwidth*np.geomspace(1., .30, 5):
        for _ in range(5):
            lift = Lift.build(rep,train,rng.choice(len(train),32,replace=False),float(sigma),1e-4)
            stage = lift.stage(x)
            velocity = stage.velocity(x)
            initial = lift.objective(x)
            tau = 1.
            for _ in range(12):
                candidate = x + tau*velocity
                if lift.objective(candidate) <= initial + 1e-12:
                    break
                tau *= .5
            else:
                continue
            step = Stage(rep,stage.landmark_features,stage.sigma,stage.a,stage.c,tau)
            x,z = candidate,step.apply(z)
            steps.append(step)
            if eligible(z):
                score = energy(z,validation)
                if score < best[0]:
                    best = (score,len(steps))
    if best[1] < 0:
        raise RuntimeError('No eligible checkpoint')
    generated = noise.copy()
    for step in steps[:best[1]]:
        generated = step.apply(generated)
    return generated,best[1]


def var_fit(train: Array) -> tuple[Array, Array]:
    """Fit pooled VAR(1) with intercept and retain centred joint residuals."""
    x, y = train[:,:-1].reshape(-1,C), train[:,1:].reshape(-1,C)
    design = np.column_stack((np.ones(len(x)),x))
    beta = np.linalg.lstsq(design,y,rcond=None)[0]
    if max(abs(np.linalg.eigvals(beta[1:]))) >= 1:
        raise ValueError('Fitted VAR is nonstationary')
    residual = y-design@beta
    return beta,residual-residual.mean(axis=0)


def var_generate(train: Array, rng: np.random.Generator, n: int) -> Array:
    beta, residual = var_fit(train)
    x = train.reshape(-1,C)[rng.integers(len(train)*T,size=n)]
    out = np.empty((n,T,C))
    for t in range(80+T):
        x = beta[0] + x@beta[1:] + residual[rng.integers(len(residual),size=n)]
        if t >= 80:
            out[:,t-80] = x
    return out


def block_generate(train: Array, rng: np.random.Generator, n: int, block: int) -> Array:
    """Sample joint contiguous blocks without crossing independent path boundaries."""
    if not 1 <= block < T:
        raise ValueError('Invalid block length')
    out = np.empty((n,T,C))
    for t in range(0,T,block):
        size = min(block,T-t)
        ids = rng.integers(len(train),size=n)
        starts = rng.integers(T-block+1,size=n)
        out[:,t:t+size] = train[ids[:,None], starts[:,None]+np.arange(size)[None,:]]
    return out


def temporal_summary(x: Array) -> dict[str, Array]:
    """Pooled lag correlations and ensemble periodogram/coherence estimates."""
    if x.ndim != 3 or x.shape[1:] != (T,C):
        raise ValueError('Invalid trajectories')
    centered = x-x.mean(axis=(0,1))
    sd = centered.std(axis=(0,1))
    z = centered / np.maximum(sd,1e-10)
    acf = np.stack([(z[:,:-lag]*z[:,lag:]).mean(axis=(0,1)) for lag in LAGS])
    cross = []
    for lag in CROSS_LAGS:
        if lag > 0:
            v = z[:,:-lag,0]*z[:,lag:,1]
        elif lag < 0:
            v = z[:,-lag:,0]*z[:,:lag,1]
        else:
            v = z[:,:,0]*z[:,:,1]
        cross.append(v.mean())
    fft = np.fft.rfft(centered,axis=1,norm='ortho')[:,1:]
    power = (abs(fft)**2).mean(axis=0)
    cross_power = (fft[:,:,0]*fft[:,:,1].conj()).mean(axis=0)
    coherence = abs(cross_power)**2/np.maximum(power[:,0]*power[:,1],1e-12)
    return {'acf':acf,'cross':np.array(cross),'spectrum':np.log1p(power),'coherence':coherence}


def dwell(x: Array, cutoff: float) -> tuple[float, Array]:
    """Observable sign occupancy and distribution of run lengths (boundary censored)."""
    sign = x[:,:,0] > cutoff
    lengths = []
    for path in sign:
        changes = np.flatnonzero(path[1:] != path[:-1])+1
        lengths.extend(np.diff(np.r_[0,changes,T]))
    counts = np.histogram(lengths,bins=[1,2,3,5,9,17,T+1])[0]
    return float(sign.mean()),counts/counts.sum()


def evaluate(x: Array, test: Array, train: Array, validation: Array, cutoff: float) -> dict[str,float]:
    """Independent test discrepancies; all metrics are smaller-is-better."""
    a,b = temporal_summary(x),temporal_summary(test)
    oa,da = dwell(x,cutoff)
    ob,db = dwell(test,cutoff)
    result = {'energy':energy(flat(x),flat(test))}
    for name in ('acf','cross','spectrum','coherence'):
        result[name] = float(np.sqrt(np.mean((a[name]-b[name])**2)))
    result['occupancy'] = abs(oa-ob)
    result['dwell'] = float(.5*abs(da-db).sum())
    result['close'] = float(np.mean(nearest(flat(x),flat(train)) < np.quantile(nearest(flat(validation),flat(train)),.05)))
    return result


def run() -> tuple[list[dict[str,str|int|float]], dict[str,dict[str,Array]]]:
    """Run both DGPs with five independent replications and paired source draws."""
    rows: list[dict[str,str|int|float]] = []
    plots: dict[str,dict[str,Array]] = {}
    for process in ('VAR','Switching'):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            train,validation,test,oracle = (simulate(process,rng,N) for _ in range(4))
            mu,sd = train.mean(axis=(0,1)),train.std(axis=(0,1))
            train,validation,test,oracle = ((x-mu)/sd for x in (train,validation,test,oracle))
            tr,va = flat(train),flat(validation)
            mean = tr.mean(axis=0)
            cov = np.cov(tr,rowvar=False,bias=True)+1e-5*np.eye(D)
            fitted,probe,noise = (rng.multivariate_normal(mean,cov,N) for _ in range(3))
            models = {'Gaussian':noise.reshape(N,T,C),'VAR-residual':var_generate(train,np.random.default_rng(seed+1000),N),'Oracle':oracle}
            # Same independent validation draws for every block length, final draws separate.
            block = min((4,8,12),key=lambda k:energy(flat(block_generate(train,np.random.default_rng(seed+2000),N,k)),va))
            models['Block bootstrap'] = block_generate(train,np.random.default_rng(seed+3000),N,block)
            selected: dict[str,int] = {'Block bootstrap':block}
            for temporal,name in ((False,'LGT-level'),(True,'LGT-temporal')):
                sample,steps = fit_lgt(Representation(temporal),tr,va,fitted,probe,noise,seed+4000)
                models[name] = sample.reshape(N,T,C)
                selected[name] = steps
            for name in MODELS:
                scores = evaluate(models[name],test,train,validation,float(-mu[0]/sd[0]))
                rows.append({'process':process,'seed':seed,'model':name,'selected':selected.get(name,-1),**scores})
            if seed == SEEDS[0]:
                plots[process] = {'Test':test,**models}
    return rows,plots


def means(rows: list[dict[str,str|int|float]], process: str, model: str, metric: str) -> float:
    return float(np.mean([float(r[metric]) for r in rows if r['process']==process and r['model']==model]))


def figures(rows: list[dict[str,str|int|float]], plots: dict[str,dict[str,Array]], output: Path) -> None:
    """Generate original figures, with explicit metric scales and held-out comparisons."""
    output.mkdir(exist_ok=True)
    fig,axes = plt.subplots(2,4,figsize=(11.5,6.0),layout='constrained',sharex=True)
    for i,process in enumerate(('VAR','Switching')):
        for j,name in enumerate(('Test','VAR-residual','LGT-level','LGT-temporal')):
            ax=axes[i,j]
            path=plots[process][name][0]
            ax.plot(path[:,0],label='Channel 1'); ax.plot(path[:,1],label='Channel 2',linestyle='--')
            ax.set(title=f'{process}: {name}',ylim=(-4,4),xlabel='Time step',ylabel='Standardised value' if j==0 else '')
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,loc='lower left')
    fig.suptitle('Illustrative first paths, first seed (not matched pairs)')
    fig.savefig(output/'example-paths.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for i,process in enumerate(('VAR','Switching')):
        for j,metric in enumerate(('energy','acf','spectrum')):
            ax=axes[i,j]
            for k,model in enumerate(MODELS):
                values=[float(r[metric]) for r in rows if r['process']==process and r['model']==model]
                ax.scatter([k]*len(values),values,s=15,alpha=.7)
                ax.hlines(np.mean(values),k-.23,k+.23,linewidth=2)
            ax.set_xticks(range(len(MODELS)),['Gauss','VAR','Block','LGT-L','LGT-T','Oracle'],rotation=30,ha='right')
            ax.set(title=f'{process}: {metric}',ylabel='Discrepancy (lower is better)')
            ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'benchmark.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for i,process in enumerate(('VAR','Switching')):
        for name in ('Test','VAR-residual','Block bootstrap','LGT-level','LGT-temporal'):
            s=temporal_summary(plots[process][name]);kw={'linewidth':2.5 if name=='Test' else 1.2,'label':name}
            axes[i,0].plot(LAGS,s['acf'][:,0],marker='o',**kw)
            axes[i,1].plot(CROSS_LAGS,s['cross'],marker='o',**kw)
            axes[i,2].plot(np.arange(1,T//2+1)/T,s['coherence'],**kw)
        for ax, title, xlabel in zip(axes[i],('Channel 1 ACF','Cross-correlation','Coherence'),('Lag','Lag (channel 2 relative to 1)','Cycles per step')):
            ax.set(title=f'{process}: {title}',xlabel=xlabel);ax.grid(alpha=.2)
    axes[0,2].legend(fontsize=7)
    fig.savefig(output/'temporal-diagnostics.png',dpi=150,bbox_inches='tight');plt.close(fig)


def main() -> None:
    rows,plots = run()
    out=Path(__file__).parent
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['process','seed','model','selected',*METRICS]);writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    print(f'{len(SEEDS)} seeds; {N} paths per split; {T} steps; {C} channels')
    for process in ('VAR','Switching'):
        print(f'\n{process}: mean test discrepancies (close is diagnostic)')
        print(f'{"model":17s} '+ ' '.join(f'{m:>9s}' for m in METRICS))
        for name in MODELS:
            print(f'{name:17s} '+ ' '.join(f'{means(rows,process,name,m):9.4f}' for m in METRICS))
        for name in ('Block bootstrap','LGT-level','LGT-temporal'):
            print(f'{name} selected: '+','.join(str(r['selected']) for r in rows if r['process']==process and r['model']==name))
    figures(rows,plots,out/'figures')
    from figures_print import print_figures
    print_figures(rows, plots, out/'figures'/'print', models=MODELS, lags=LAGS, cross_lags=CROSS_LAGS, steps=T,
                  temporal_summary=temporal_summary)


if __name__ == '__main__':
    main()
