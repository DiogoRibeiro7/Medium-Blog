"""Order statistics of the winners of an auction: how far the selected bids sit from the average bid.

Bidders' estimates are b_i = m + e_i with e_i ~ N(0, sigma^2). A procurement auction awards the lowest share s of the
bids; a sale awards the highest share. Either way the selected bids are a tail of the normal, and

    E[e | selected] = -sigma * h(s),    h(s) = phi(z_s) / s,    z_s = Phi^{-1}(s)

(the inverse Mills ratio at the s-quantile). With the mean of all bids and the mean of the awarded bids both
published, the gap between them is sigma * h(s), so sigma follows; the highest awarded bid is the s-quantile,
m + sigma * z_s, which gives a second estimate of sigma and a check of the normal model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, stats


def h(s: float | np.ndarray) -> np.ndarray:
    """Inverse Mills ratio at the s-quantile: the mean shortfall, in standard deviations, of the lowest share s."""
    s = np.asarray(s, dtype=float)
    z = stats.norm.ppf(np.clip(s, 1e-12, 1 - 1e-12))
    return stats.norm.pdf(z) / s


def tail_sd(s: float | np.ndarray) -> np.ndarray:
    """Standard deviation, in units of sigma, of the lowest share s of a normal sample."""
    s = np.asarray(s, dtype=float)
    z = stats.norm.ppf(np.clip(s, 1e-12, 1 - 1e-12))
    lam = stats.norm.pdf(z) / s
    return np.sqrt(1.0 - z * lam - lam**2)


def sigma_from_gap(mean_all: float, mean_selected: float, s: float) -> float:
    """sigma implied by the gap between the mean of all bids and the mean of the lowest share s."""
    return float((mean_all - mean_selected) / h(s))


def sigma_from_cutoff(mean_all: float, cutoff: float, s: float) -> float:
    """sigma implied by the highest awarded bid, which is the s-quantile of the bids."""
    return float((cutoff - mean_all) / stats.norm.ppf(s))


def expected_order_stat(k: int, n: int) -> float:
    """E[X_(k:n)], the k-th smallest of n standard normals, by numerical integration."""
    from math import comb

    c = k * comb(n, k)

    def f(x: float) -> float:
        cdf = stats.norm.cdf(x)
        return x * c * cdf ** (k - 1) * (1 - cdf) ** (n - k) * stats.norm.pdf(x)

    val, _ = integrate.quad(f, -12, 12, limit=200)
    return float(val)


def simulate_winners(n: int, k: int, sigma: float, reps: int, seed: int) -> np.ndarray:
    """Mean error of the k highest of n estimates (sale), over ``reps`` simulated auctions."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sigma, size=(reps, n))
    e.sort(axis=1)
    return e[:, n - k :].mean(axis=1)


@dataclass
class LPM:
    coef: np.ndarray
    se: np.ndarray
    names: list[str]
    n: int

    def get(self, name: str) -> tuple[float, float]:
        i = self.names.index(name)
        return float(self.coef[i]), float(self.se[i])


def lpm_within(y: np.ndarray, x: np.ndarray, cells: np.ndarray, names: list[str]) -> LPM:
    """Linear probability model of y on x with a fixed effect per cell, heteroskedasticity-robust (HC1) errors.

    The cell effects are removed by demeaning within cells; the degrees of freedom count them.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    codes, inv = np.unique(cells, return_inverse=True)
    yd = y.copy()
    xd = x.copy()
    for g in range(len(codes)):
        m = inv == g
        yd[m] -= yd[m].mean()
        xd[m] -= xd[m].mean(axis=0)
    xtx_inv = np.linalg.inv(xd.T @ xd)
    beta = xtx_inv @ xd.T @ yd
    u = yd - xd @ beta
    n, k = xd.shape
    dof = n - k - len(codes)
    meat = (xd * u[:, None]).T @ (xd * u[:, None])
    cov = xtx_inv @ meat @ xtx_inv * n / dof
    return LPM(beta, np.sqrt(np.diag(cov)), names, n)
