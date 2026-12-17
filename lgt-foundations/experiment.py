"""Illustrate a ridge-regularised RBF lifted Gaussian transport on synthetic data.

The full-kernel metric is used with Nyström coordinates, as in Appendix B of
Raffo et al. (2026). This is an independent, small-scale experiment, not a
reproduction of the authors' QMNIST benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

Array = NDArray[np.float64]


def root(a: Array, inverse: bool = False) -> Array:
    """Symmetric matrix square root (or inverse square root)."""
    s, u = np.linalg.eigh((a + a.T) / 2)
    if np.min(s) < -1e-8:
        raise ValueError('Matrix is not positive semidefinite')
    if inverse and np.min(s) <= 0:
        raise ValueError('Inverse root requires positive definiteness')
    s = np.maximum(s, 0)
    return (u * (1 / np.sqrt(s) if inverse else np.sqrt(s))) @ u.T


def rbf(x: Array, y: Array, sigma: float) -> Array:
    """Gaussian kernel matrix."""
    if sigma <= 0 or x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError('Invalid feature arrays or bandwidth')
    return np.exp(-cdist(x, y, 'sqeuclidean') / (2 * sigma**2))


def moments(z: Array, ridge: float) -> tuple[Array, Array]:
    """Empirical feature mean and population covariance with ridge."""
    mu = z.mean(axis=0)
    c = z - mu
    return mu, c.T @ c / len(z) + ridge * np.eye(z.shape[1])


@dataclass(frozen=True)
class Step:
    """One stored transport field; applicable to unseen source draws."""
    landmarks: Array
    sigma: float
    a: Array
    c: Array
    tau: float

    def velocity(self, x: Array) -> Array:
        k = rbf(x, self.landmarks, self.sigma)
        weights = (self.a + k @ self.c.T) * k
        return weights @ self.landmarks - weights.sum(axis=1, keepdims=True) * x

    def apply(self, x: Array) -> Array:
        return x + self.tau * self.velocity(x)


def field(x: Array, y: Array, landmarks: Array, sigma: float, ridge: float, *, mean_only: bool = False) -> Step:
    """Construct the field using the closed-form Bures covariance map."""
    w = root(rbf(landmarks, landmarks, sigma) + 1e-9 * np.eye(len(landmarks)), True)
    mp, sp = moments(rbf(x, landmarks, sigma) @ w, ridge)
    mt, st = moments(rbf(y, landmarks, sigma) @ w, ridge)
    if mean_only:
        delta = np.zeros_like(sp)
    else:
        sh = root(sp)
        si = root(sp, True)
        delta = si @ root(sh @ st @ sh) @ si - np.eye(len(sp))
    return Step(landmarks, sigma, w @ (mt - mp - delta @ mp), w @ delta @ w, 1.0)


def objective(x: Array, y: Array, landmarks: Array, sigma: float, ridge: float, *, mean_only: bool = False) -> float:
    """Half squared lifted Wasserstein distance (or mean-only objective)."""
    w = root(rbf(landmarks, landmarks, sigma) + 1e-9 * np.eye(len(landmarks)), True)
    mp, sp = moments(rbf(x, landmarks, sigma) @ w, ridge)
    mt, st = moments(rbf(y, landmarks, sigma) @ w, ridge)
    mean = np.sum((mp - mt)**2)
    if mean_only:
        return float(mean / 2)
    sh = root(sp)
    return float((mean + np.trace(sp + st - 2 * root(sh @ st @ sh))) / 2)


def target(rng: np.random.Generator, n: int) -> Array:
    """Four unevenly weighted, correlated Gaussian components."""
    centers = np.array([[-2., -1.], [-1., 2.], [2., 1.], [2., -2.]])
    covariances = np.array([[[.35,.24],[.24,.30]], [[.20,-.13],[-.13,.40]], [[.40,.22],[.22,.25]], [[.20,0.],[0.,.20]]])
    labels = rng.choice(4, n, p=[.40,.25,.25,.10])
    x = np.empty((n, 2))
    for i in range(4):
        mask = labels == i
        x[mask] = rng.multivariate_normal(centers[i], covariances[i], mask.sum())
    return x


def energy(x: Array, y: Array) -> float:
    """Empirical energy V-statistic (squared energy distance convention)."""
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


def nearest(x: Array, train: Array) -> Array:
    return cdist(x, train).min(axis=1)


def fit(train: Array, validation: Array, source: Array, probe: Array, test_noise: Array, seed: int, *, mean_only: bool = False) -> tuple[Array, int, float]:
    """Fit staged fields, select via validation energy subject to copy checks."""
    rng = np.random.default_rng(seed)
    x, z = source.copy(), probe.copy()
    steps: list[Step] = []
    reference = nearest(validation, train)
    threshold = np.quantile(reference, .05)
    # The source checkpoint must pass the same rule as every fitted checkpoint.
    best = (float('inf'), -1)
    def eligible(points: Array) -> bool:
        nn = nearest(points, train)
        return bool(np.median(nn) >= .95 * np.median(reference) and np.mean(nn < threshold) <= .10)
    if eligible(z):
        ridge = 1e-4
    for sigma in np.geomspace(2.0, .35, 6):
        for _ in range(6):
            landmarks = train[rng.choice(len(train), 48, replace=False)]
            step = field(x, train, landmarks, float(sigma), ridge, mean_only=mean_only)
            before = objective(x, train, landmarks, float(sigma), ridge, mean_only=mean_only)
            tau = 1.0
            # Decrease the objective for this landmark set; changing sets changes the objective.
            for _ in range(12):
                s = Step(step.landmarks, step.sigma, step.a, step.c, tau)
                candidate = s.apply(x)
                if objective(candidate, train, landmarks, float(sigma), ridge, mean_only=mean_only) <= before + 1e-12:
                    break
                tau *= .5
            else:
                continue
            x, z = candidate, s.apply(z)
            steps.append(s)
            if eligible(z):
                score = energy(z, validation)
                if score < best[0]:
                    best = (score, len(steps))
    if best[1] < 0:
        raise RuntimeError('No eligible checkpoint')
    fresh = test_noise.copy()
    for step in steps[:best[1]]:
        fresh = step.apply(fresh)
    return fresh, best[1], best[0]


def main() -> None:
    """Run three independent replications; plot the first."""
    records: dict[str, list[tuple[float, float]]] = {name: [] for name in ['Gaussian', 'Mean-only', 'LGT']}
    for seed in [11, 23, 37]:
        rng = np.random.default_rng(seed)
        train, validation, test = (target(rng, 600) for _ in range(3))
        mu, cov = train.mean(axis=0), np.cov(train, rowvar=False, bias=True)
        source, probe, noise = (rng.multivariate_normal(mu, cov, 600) for _ in range(3))
        mmd, km, _ = fit(train, validation, source, probe, noise, seed+100, mean_only=True)
        lgt, kl, _ = fit(train, validation, source, probe, noise, seed+100)
        threshold = np.quantile(nearest(validation, train), .05)
        print(f'seed={seed}: mean-only steps={km}, LGT steps={kl}')
        for name, points in [('Gaussian', noise), ('Mean-only', mmd), ('LGT', lgt)]:
            e = energy(points, test)
            copies = np.mean(nearest(points, train) < threshold)
            records[name].append((e, float(copies)))
            print(f'  {name:10s} energy={e:.4f} close={copies:.3f}')
        if seed == 11:
            fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.3), sharex=True, sharey=True, layout='constrained')
            axes = axes.ravel()
            for ax, title, points in zip(axes, ['Held-out target','Gaussian source','Mean-only flow','Lifted Gaussian transport'], [test,noise,mmd,lgt]):
                ax.scatter(points[:,0], points[:,1], s=7, alpha=.5)
                ax.set(title=title, xlim=(-5,5), ylim=(-5,5), aspect='equal', xlabel='x₁')
            axes[0].set_ylabel('x₂')
            out = Path(__file__).parent / 'figures'
            out.mkdir(exist_ok=True)
            fig.savefig(out / 'synthetic-transport.png', dpi=180, bbox_inches='tight', pad_inches=.18)
            plt.close(fig)
            from figures_print import transport
            transport(test, noise, mmd, lgt)
    print('Means across three seeds:')
    for name, values in records.items():
        e, c = np.mean(values, axis=0)
        print(f'  {name:10s} energy={e:.4f} close={c:.3f}')
    fig, ax = plt.subplots(figsize=(8, 4.3), layout='constrained')
    for i, (name, values) in enumerate(records.items()):
        scores = np.asarray(values)[:, 0]
        ax.scatter([i] * len(scores), scores, s=48, alpha=.7)
        ax.hlines(scores.mean(), i-.22, i+.22, linewidth=2)
    ax.set_xticks(range(len(records)), list(records))
    ax.set(ylabel='Held-out energy V-statistic (lower is better)', title='Three independent synthetic experiments')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(Path(__file__).parent / 'figures' / 'energy-by-seed.png', dpi=180, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)
    from figures_print import energies
    energies(records)


if __name__ == '__main__':
    main()
