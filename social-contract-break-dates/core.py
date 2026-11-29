"""Core estimators: kinked trends with unknown kink dates, a sieve bootstrap, and synthetic control.

Everything here is a pure function of arrays, so the unit tests can check it on simulated data.

Kinked trend
    y_t = a + b t + sum_j c_j (t - k_j)_+ + u_t
    A kink is a change in slope that keeps the line continuous. The kink dates k_j are chosen by
    least squares over a grid of years (trimmed at both ends, with a minimum gap between kinks).

Sieve bootstrap
    The residuals of the fitted model are modelled as an AR(p) process (p chosen by AIC, at most 3),
    new residual paths are built from resampled innovations, added to the fitted line, and the kink
    dates are estimated again. The percentiles of the re-estimated dates give an interval that
    accounts for serial correlation in the errors. The same machinery, applied to a straight line,
    gives a bootstrap p-value for "no kink at all".

Synthetic control
    Non-negative donor weights that sum to one and minimise the squared distance between the treated
    unit and the weighted donors over the pre-treatment years (outcome path only).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize


def design(t: np.ndarray, kinks: tuple[float, ...]) -> np.ndarray:
    """Columns: constant, t, and one hinge (t - k)_+ per kink."""
    cols = [np.ones_like(t, dtype=float), t.astype(float)]
    cols += [np.clip(t - k, 0.0, None) for k in kinks]
    return np.column_stack(cols)


def ols_ssr(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return beta, float(resid @ resid)


@dataclass(frozen=True)
class KinkFit:
    kinks: tuple[int, ...]
    beta: np.ndarray
    ssr: float
    n: int

    @property
    def n_params(self) -> int:
        # constant, slope, one slope change per kink, one date per kink
        return 2 + 2 * len(self.kinks)

    @property
    def bic(self) -> float:
        return self.n * np.log(self.ssr / self.n) + self.n_params * np.log(self.n)

    def slopes(self) -> list[float]:
        """Slope in each regime, in units of y per year."""
        out = [float(self.beta[1])]
        for c in self.beta[2:]:
            out.append(out[-1] + float(c))
        return out


def candidate_years(t: np.ndarray, trim: float) -> np.ndarray:
    """Interior years, leaving a fraction `trim` of the sample at each end."""
    n = len(t)
    lo = int(np.floor(trim * n))
    return t[lo : n - lo]


def fit_kinks(y: np.ndarray, t: np.ndarray, m: int, trim: float = 0.15, min_gap: int = 6) -> KinkFit:
    """Least-squares kink dates for m = 0, 1 or 2 kinks."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t)
    if m == 0:
        beta, ssr = ols_ssr(y, design(t, ()))
        return KinkFit((), beta, ssr, len(y))
    grid = candidate_years(t, trim)
    best: KinkFit | None = None
    for ks in combinations(grid, m):
        if m > 1 and min(np.diff(ks)) < min_gap:
            continue
        beta, ssr = ols_ssr(y, design(t, ks))
        if best is None or ssr < best.ssr:
            best = KinkFit(tuple(int(k) for k in ks), beta, ssr, len(y))
    if best is None:
        raise ValueError("no admissible kink dates")
    return best


class KinkGrid:
    """All admissible kink-date sets for one time axis, with their hat matrices.

    The sum of squared residuals of model k for a series y is y'y - y'H_k y, so the best kink dates
    for many series at once (columns of Y) take one matrix product per candidate set.
    """

    def __init__(self, t: np.ndarray, m: int, trim: float = 0.15, min_gap: int = 6):
        self.t = np.asarray(t)
        self.m = m
        grid = candidate_years(self.t, trim)
        sets = [ks for ks in combinations(grid, m) if m == 1 or min(np.diff(ks)) >= min_gap]
        if not sets:
            raise ValueError("no admissible kink dates")
        self.sets = np.array(sets, dtype=float)
        hats = []
        for ks in sets:
            x = design(self.t, tuple(ks))
            q, _ = np.linalg.qr(x)
            hats.append(q @ q.T)
        self.hats = np.stack(hats)  # sets x n x n

    def best(self, y: np.ndarray) -> np.ndarray:
        """Best kink dates for each column of y (n x B); returns B x m."""
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        explained = np.empty((len(self.sets), y.shape[1]))
        for a in range(0, len(self.sets), 64):
            hy = np.einsum("kij,jb->kib", self.hats[a : a + 64], y)  # chunk x n x B
            explained[a : a + 64] = np.einsum("kib,ib->kb", hy, y)
        return self.sets[np.argmax(explained, axis=0)]


def turn_probability(draws: np.ndarray, window: tuple[int, int]) -> float:
    """Share of bootstrap draws (B x m kink dates) with at least one kink inside the window."""
    inside = (draws >= window[0]) & (draws <= window[1])
    return float(np.mean(inside.any(axis=1)))


def bootstrap_kinks_fast(
    y: np.ndarray,
    t: np.ndarray,
    m: int,
    reps: int = 999,
    seed: int = 0,
    trim: float = 0.15,
    min_gap: int = 6,
) -> np.ndarray:
    """Same as bootstrap_kinks, vectorised over draws with a KinkGrid."""
    fit = fit_kinks(y, t, m, trim, min_gap)
    fitted = design(np.asarray(t), fit.kinks) @ fit.beta
    _, phi, innov = ar_fit(np.asarray(y, dtype=float) - fitted)
    rng = np.random.default_rng(seed)
    ys = np.column_stack([fitted + simulate_ar(phi, innov, len(y), rng) for _ in range(reps)])
    return KinkGrid(t, m, trim, min_gap).best(ys)


def ar_fit(e: np.ndarray, pmax: int = 3) -> tuple[int, np.ndarray, np.ndarray]:
    """AR(p) by least squares with p chosen by AIC; returns p, coefficients and centred innovations."""
    e = np.asarray(e, dtype=float)
    n = len(e)
    best = None
    for p in range(0, pmax + 1):
        if p == 0:
            phi = np.zeros(0)
            innov = e[pmax:] - e[pmax:].mean()
        else:
            x = np.column_stack([e[pmax - j : n - j] for j in range(1, p + 1)])
            phi, *_ = np.linalg.lstsq(x, e[pmax:], rcond=None)
            innov = e[pmax:] - x @ phi
        s2 = innov @ innov / len(innov)
        aic = len(innov) * np.log(s2) + 2 * p
        if best is None or aic < best[0]:
            best = (aic, p, phi, innov - innov.mean())
    _, p, phi, innov = best
    return p, phi, innov


def simulate_ar(phi: np.ndarray, innov: np.ndarray, n: int, rng: np.random.Generator, burn: int = 50) -> np.ndarray:
    p = len(phi)
    draws = rng.choice(innov, size=n + burn, replace=True)
    e = np.zeros(n + burn)
    for i in range(n + burn):
        e[i] = draws[i] + sum(phi[j] * e[i - j - 1] for j in range(p) if i - j - 1 >= 0)
    return e[burn:]


def bootstrap_kinks(
    y: np.ndarray,
    t: np.ndarray,
    m: int,
    reps: int = 999,
    seed: int = 0,
    trim: float = 0.15,
    min_gap: int = 6,
) -> np.ndarray:
    """Re-estimated kink dates (reps x m) from a sieve bootstrap around the fitted m-kink model."""
    fit = fit_kinks(y, t, m, trim, min_gap)
    x = design(np.asarray(t), fit.kinks)
    fitted = x @ fit.beta
    _, phi, innov = ar_fit(y - fitted)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, m))
    for r in range(reps):
        yb = fitted + simulate_ar(phi, innov, len(y), rng)
        out[r] = fit_kinks(yb, t, m, trim, min_gap).kinks
    return out


def sup_f(y: np.ndarray, t: np.ndarray, trim: float = 0.15) -> float:
    """F statistic for one kink against a straight line, at the best kink date."""
    f0 = fit_kinks(y, t, 0)
    f1 = fit_kinks(y, t, 1, trim)
    n = len(y)
    return (f0.ssr - f1.ssr) / (f1.ssr / (n - 3))


def bootstrap_no_kink_pvalue(y: np.ndarray, t: np.ndarray, reps: int = 999, seed: int = 0, trim: float = 0.15) -> float:
    """Sieve-bootstrap p-value of the sup-F statistic under a straight line with AR errors."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t)
    stat = sup_f(y, t, trim)
    f0 = fit_kinks(y, t, 0)
    fitted = design(t, ()) @ f0.beta
    _, phi, innov = ar_fit(y - fitted)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(reps):
        yb = fitted + simulate_ar(phi, innov, len(y), rng)
        if sup_f(yb, t, trim) >= stat:
            exceed += 1
    return (exceed + 1) / (reps + 1)


def synth_weights(treated_pre: np.ndarray, donors_pre: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to one; donors_pre is years x donors."""
    j = donors_pre.shape[1]

    def loss(w: np.ndarray) -> float:
        d = treated_pre - donors_pre @ w
        return float(d @ d)

    def grad(w: np.ndarray) -> np.ndarray:
        return -2.0 * donors_pre.T @ (treated_pre - donors_pre @ w)

    res = minimize(
        loss,
        np.full(j, 1.0 / j),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * j,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1.0,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


@dataclass(frozen=True)
class SynthResult:
    weights: np.ndarray
    gap: np.ndarray  # treated minus synthetic, every year
    pre_rmspe: float
    post_rmspe: float

    @property
    def ratio(self) -> float:
        return self.post_rmspe / self.pre_rmspe


def synth(treated: np.ndarray, donors: np.ndarray, pre: np.ndarray) -> SynthResult:
    """treated: years; donors: years x donors; pre: boolean mask of pre-treatment years."""
    w = synth_weights(treated[pre], donors[pre])
    gap = treated - donors @ w
    pre_rmspe = float(np.sqrt(np.mean(gap[pre] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap[~pre] ** 2)))
    return SynthResult(w, gap, pre_rmspe, post_rmspe)


def placebo_rank(treated: np.ndarray, donors: np.ndarray, pre: np.ndarray) -> tuple[SynthResult, list[SynthResult], float]:
    """Synthetic control for the treated unit and for each donor in turn (the others as its pool).

    Returns the treated result, the placebo results and the permutation p-value: the share of units,
    treated included, whose post/pre RMSPE ratio is at least the treated unit's.
    """
    main = synth(treated, donors, pre)
    placebos = []
    for k in range(donors.shape[1]):
        others = np.delete(donors, k, axis=1)
        placebos.append(synth(donors[:, k], others, pre))
    ratios = np.array([p.ratio for p in placebos])
    p = (1 + int(np.sum(ratios >= main.ratio))) / (1 + len(placebos))
    return main, placebos, p
