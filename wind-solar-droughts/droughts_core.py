"""Methods for joint wind and solar droughts: copula tails, runs, Markov persistence, extremes, pooling.

Every function works on plain NumPy arrays of daily values so that the tests in ``tests/`` can check
it against cases whose answer is known by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# --------------------------------------------------------------------------------------------------
# Pseudo-observations and copula tails
# --------------------------------------------------------------------------------------------------


def monthly_pseudo_obs(x: np.ndarray, month: np.ndarray) -> np.ndarray:
    """Ranks of ``x`` within each calendar month, scaled to (0, 1) as rank / (n + 1).

    Ranking within the month removes the seasonal cycle of each margin, so that what remains is the
    day-to-day dependence between two series, not the fact that both have seasons.
    """
    x = np.asarray(x, dtype=float)
    u = np.full(x.shape, np.nan)
    for m in np.unique(month):
        idx = np.flatnonzero(month == m)
        u[idx] = stats.rankdata(x[idx], method="average") / (len(idx) + 1)
    return u


def joint_low_prob(u: np.ndarray, v: np.ndarray, q: float) -> float:
    """Empirical P(U <= q, V <= q)."""
    return float(np.mean((u <= q) & (v <= q)))


def lower_tail_coef(u: np.ndarray, v: np.ndarray, q: float) -> float:
    """Empirical lambda_L(q) = P(U <= q, V <= q) / q; zero under independence as q -> 0."""
    return joint_low_prob(u, v, q) / q


def normal_scores_corr(u: np.ndarray, v: np.ndarray) -> float:
    """Correlation of the normal scores, the maximum-likelihood-like estimate of a Gaussian copula's rho."""
    a, b = stats.norm.ppf(u), stats.norm.ppf(v)
    return float(np.corrcoef(a, b)[0, 1])


def gaussian_joint_low(rho: float, q: float) -> float:
    """P(U <= q, V <= q) under a Gaussian copula with correlation ``rho``."""
    z = stats.norm.ppf(q)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    # the CDF is computed by randomised quasi-Monte Carlo, so it gets a fixed seed to be reproducible
    return float(stats.multivariate_normal(mean=[0.0, 0.0], cov=cov, seed=0).cdf([z, z]))


def block_bootstrap_ci(
    stat, arrays: tuple[np.ndarray, ...], block: int, n_boot: int, rng: np.random.Generator, level: float = 0.9
) -> tuple[float, float]:
    """Moving-block bootstrap interval for ``stat(*arrays)`` on aligned daily arrays."""
    n = len(arrays[0])
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = stat(*(a[idx] for a in arrays))
    lo, hi = np.quantile(out, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------------------
# Runs and persistence
# --------------------------------------------------------------------------------------------------


def runs(flag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start indices and lengths of the runs of True in a boolean array."""
    f = np.asarray(flag, dtype=bool).astype(np.int8)
    d = np.diff(np.concatenate(([0], f, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return starts, ends - starts


@dataclass(frozen=True)
class Markov2:
    """Two-state first-order Markov chain for a daily drought indicator."""

    p01: float  # P(drought today | no drought yesterday)
    p11: float  # P(drought today | drought yesterday)

    @property
    def stationary(self) -> float:
        return self.p01 / (1 - self.p11 + self.p01)


def fit_markov2(flag: np.ndarray) -> Markov2:
    f = np.asarray(flag, dtype=bool)
    prev, cur = f[:-1], f[1:]
    n0, n1 = np.sum(~prev), np.sum(prev)
    p01 = float(np.sum(~prev & cur) / n0) if n0 else 0.0
    p11 = float(np.sum(prev & cur) / n1) if n1 else 0.0
    return Markov2(p01, p11)


def markov_run_survival(m: Markov2, k: np.ndarray) -> np.ndarray:
    """P(run length >= k) for runs of 1 under the chain: geometric with continuation p11."""
    k = np.asarray(k)
    return m.p11 ** (k - 1)


def simulate_markov2(m: Markov2, n: int, rng: np.random.Generator) -> np.ndarray:
    """A path of the chain, built from alternating geometric run lengths (exactly the chain's law)."""
    out = np.zeros(n, dtype=bool)
    state = rng.random() < m.stationary
    t = 0
    while t < n:
        p_leave = (1 - m.p11) if state else m.p01
        length = rng.geometric(max(p_leave, 1e-12)) if p_leave > 0 else n
        if state:
            out[t : t + length] = True
        t += length
        state = not state
    return out


def long_run_excess(flag: np.ndarray, k: int, n_sim: int, rng: np.random.Generator) -> dict:
    """Observed number of runs of length >= k against a first-order Markov chain fitted to the same days.

    Returns the observed count, the mean simulated count and the share of simulations with at least as
    many long runs (a one-sided Monte Carlo p-value).
    """
    m = fit_markov2(flag)
    _, lens = runs(flag)
    obs = int(np.sum(lens >= k))
    sims = np.empty(n_sim)
    for i in range(n_sim):
        _, ls = runs(simulate_markov2(m, len(flag), rng))
        sims[i] = np.sum(ls >= k)
    return {
        "observed": obs,
        "markov_mean": float(sims.mean()),
        "p_value": float((1 + np.sum(sims >= obs)) / (1 + n_sim)),
        "p01": m.p01,
        "p11": m.p11,
    }


def transition_probs(flag: np.ndarray, month: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Day-by-day P(drought | no drought yesterday) and P(drought | drought yesterday).

    Without ``month`` the two probabilities are constant (a homogeneous chain). With it they are estimated
    separately for each calendar month of the current day, so the chain carries the seasonal cycle of
    drought risk but still has a memory of one day only.
    """
    f = np.asarray(flag, dtype=bool)
    n = len(f)
    if month is None:
        m = fit_markov2(f)
        return np.full(n, m.p01), np.full(n, m.p11)
    p01, p11 = np.zeros(n), np.zeros(n)
    prev, cur, mon = f[:-1], f[1:], np.asarray(month)[1:]
    for mm in np.unique(month):
        sel = mon == mm
        n0, n1 = np.sum(sel & ~prev), np.sum(sel & prev)
        a = np.sum(sel & ~prev & cur) / n0 if n0 else 0.0
        b = np.sum(sel & prev & cur) / n1 if n1 else 0.0
        p01[np.asarray(month) == mm], p11[np.asarray(month) == mm] = a, b
    return p01, p11


def simulate_chain(p01: np.ndarray, p11: np.ndarray, first: float, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """``n_sim`` paths (rows) of a two-state chain with day-varying transition probabilities."""
    n = len(p01)
    out = np.empty((n_sim, n), dtype=bool)
    out[:, 0] = rng.random(n_sim) < first
    u = rng.random((n_sim, n))
    for t in range(1, n):
        out[:, t] = u[:, t] < np.where(out[:, t - 1], p11[t], p01[t])
    return out


def long_run_test(
    flag: np.ndarray, ks: list[int], n_sim: int, rng: np.random.Generator, month: np.ndarray | None = None
) -> dict[int, dict]:
    """Observed runs of length >= k against a one-day-memory chain fitted to the same days (seasonal if
    ``month`` is given); returns, for each k, the observed count, the simulated mean and a one-sided p-value."""
    f = np.asarray(flag, dtype=bool)
    p01, p11 = transition_probs(f, month)
    sims = simulate_chain(p01, p11, float(f.mean()), n_sim, rng)
    _, obs_lens = runs(f)
    counts = np.array([[np.sum(runs(s)[1] >= k) for k in ks] for s in sims])
    res = {}
    for j, k in enumerate(ks):
        obs = int(np.sum(obs_lens >= k))
        res[k] = {
            "observed": obs,
            "chain_mean": float(counts[:, j].mean()),
            "p_value": float((1 + np.sum(counts[:, j] >= obs)) / (1 + n_sim)),
        }
    return res


# --------------------------------------------------------------------------------------------------
# Extremes of multi-day output
# --------------------------------------------------------------------------------------------------


def rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Trailing k-day mean, NaN for the first k - 1 days."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.concatenate(([0.0], x)))
    out = np.full(x.shape, np.nan)
    out[k - 1 :] = (c[k:] - c[:-k]) / k
    return out


def annual_minima(x: np.ndarray, winter_year: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum of ``x`` within each (winter) year label; NaNs ignored, incomplete labels kept."""
    years = np.unique(winter_year)
    mins = np.array([np.nanmin(x[winter_year == y]) for y in years])
    return years, mins


def gev_min_fit(minima: np.ndarray) -> tuple[float, float, float]:
    """Fit a GEV to block minima by fitting the maxima of the negated values (scipy's shape sign c)."""
    c, loc, scale = stats.genextreme.fit(-np.asarray(minima, dtype=float))
    return float(c), float(loc), float(scale)


def gev_min_return_level(params: tuple[float, float, float], T: float) -> float:
    """Level that the block minimum falls below once every T blocks on average."""
    c, loc, scale = params
    return float(-stats.genextreme.ppf(1 - 1 / T, c, loc=loc, scale=scale))


def year_bootstrap_return_level(
    minima: np.ndarray, T: float, n_boot: int, rng: np.random.Generator, level: float = 0.9
) -> tuple[float, float]:
    vals = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(minima, size=len(minima), replace=True)
        vals[b] = gev_min_return_level(gev_min_fit(s), T)
    lo, hi = np.quantile(vals, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------------------
# Geography
# --------------------------------------------------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def fit_exp_decay(dist_km: np.ndarray, y: np.ndarray, floor: float = 0.0) -> tuple[float, float]:
    """Least-squares fit of y = floor + a * exp(-d / L); returns (a, L in km).

    ``floor`` is the value at infinite distance: q for a tail coefficient at level q, the value it takes
    when the two regions are independent, so that L measures how fast the excess over independence decays.
    """
    from scipy.optimize import curve_fit

    (a, L), _ = curve_fit(lambda d, a, L: floor + a * np.exp(-d / L), dist_km, y, p0=(float(np.max(y)) - floor, 1000.0))
    return float(a), float(L)


def pooling_curve(
    cf: np.ndarray, threshold_frac: float, sizes: list[int], n_draw: int, rng: np.random.Generator
) -> dict[int, float]:
    """Share of drought days when k regions, drawn at random, are pooled with equal capacity.

    ``cf`` is days x regions of a daily output index. A pooled day is a drought day when the equal-weight
    mean of the k regions falls below ``threshold_frac`` times that pool's own long-run mean.
    """
    n_reg = cf.shape[1]
    out: dict[int, float] = {}
    for k in sizes:
        shares = []
        for _ in range(n_draw):
            cols = rng.choice(n_reg, size=k, replace=False)
            pooled = cf[:, cols].mean(axis=1)
            shares.append(np.mean(pooled < threshold_frac * pooled.mean()))
        out[k] = float(np.mean(shares))
    return out


# --------------------------------------------------------------------------------------------------
# Trend in annual counts
# --------------------------------------------------------------------------------------------------


def mann_kendall_perm(y: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Kendall's tau of ``y`` against time, its permutation p-value (two-sided) and the Theil-Sen slope."""
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y))
    tau = stats.kendalltau(t, y).statistic
    perm = np.array([stats.kendalltau(t, rng.permutation(y)).statistic for _ in range(n_perm)])
    p = (1 + np.sum(np.abs(perm) >= abs(tau))) / (1 + n_perm)
    slope = stats.theilslopes(y, t).slope
    return float(tau), float(p), float(slope)
