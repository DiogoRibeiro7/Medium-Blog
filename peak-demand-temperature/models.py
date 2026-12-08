"""Segmented and quantile regression of daily peak demand on temperature.

The model for one system is

    y_t = x_t'γ + b_h · max(τ_h − T_t, 0) + b_c · max(T_t − τ_c, 0) + e_t,     τ_h ≤ τ_c,

with y_t the day's peak load, T_t the day's population-weighted mean temperature, x_t calendar controls, b_h the
heating slope (MW for each degree below τ_h), b_c the cooling slope (MW for each degree above τ_c), and τ_h, τ_c the
two breakpoints that bound the band of temperatures in which demand does not respond. The breakpoints are found by
a grid search over the profile of the loss: the sum of squares for the mean (ordinary least squares), the check
loss for a quantile. Every function takes plain arrays, so that the tests can check them on simulated data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hinges(t: np.ndarray, tau_h: float, tau_c: float) -> np.ndarray:
    """The two hinge columns: degrees below τ_h and degrees above τ_c."""
    return np.column_stack([np.maximum(tau_h - t, 0.0), np.maximum(t - tau_c, 0.0)])


def check_loss(r: np.ndarray, q: float) -> float:
    return float(np.sum(r * (q - (r < 0))))


def quantile_fit(X: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    """Linear quantile regression by linear programming (HiGHS): min Σ ρ_q(y − Xβ)."""
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack

    n, k = X.shape
    # variables: β (free, k), u+ (n), u- (n);  Xβ + u+ − u- = y
    c = np.concatenate([np.zeros(k), np.full(n, q), np.full(n, 1 - q)])
    a_eq = hstack([X, eye(n), -eye(n)], format="csc")
    bounds = [(None, None)] * k + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=a_eq, b_eq=y, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"quantile regression failed: {res.message}")
    return res.x[:k]


@dataclass(frozen=True)
class Segmented:
    q: float | None  # None for the mean (least squares), else the quantile
    tau_h: float
    tau_c: float
    b_h: float  # MW per degree below tau_h
    b_c: float  # MW per degree above tau_c
    coef: np.ndarray  # controls, then the two hinge slopes
    loss: float
    n: int

    def predict(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.column_stack([X, hinges(t, self.tau_h, self.tau_c)]) @ self.coef


def _fit_at(
    X: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    tau_h: float,
    tau_c: float,
    q: float | None,
):
    Z = np.column_stack([X, hinges(t, tau_h, tau_c)])
    if q is None:
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        r = y - Z @ beta
        return beta, float(r @ r)
    beta = quantile_fit(Z, y, q)
    return beta, check_loss(y - Z @ beta, q)


def grid(t: np.ndarray, step: float, lo_q: float = 0.05, hi_q: float = 0.95) -> np.ndarray:
    lo, hi = np.quantile(t, [lo_q, hi_q])
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)


def _ols_profile(X: np.ndarray, y: np.ndarray, t: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Least-squares breakpoints by the Frisch-Waugh-Lovell shortcut: partial the controls out of y and of every
    hinge column once, then the sum of squares of each pair (τ_h, τ_c) needs only a 2 x 2 solve."""
    q_, _ = np.linalg.qr(X)

    def resid(a: np.ndarray) -> np.ndarray:
        return a - q_ @ (q_.T @ a)

    yr = resid(y)
    hh = resid(np.maximum(g[None, :] - t[:, None], 0.0))  # n x G, heating hinge for each τ_h
    hc = resid(np.maximum(t[:, None] - g[None, :], 0.0))  # n x G, cooling hinge for each τ_c
    a11 = np.einsum("ij,ij->j", hh, hh)[:, None]
    a22 = np.einsum("ij,ij->j", hc, hc)[None, :]
    a12 = hh.T @ hc
    v1 = (hh.T @ yr)[:, None]
    v2 = (hc.T @ yr)[None, :]
    det = a11 * a22 - a12**2
    with np.errstate(divide="ignore", invalid="ignore"):
        explained = (a22 * v1**2 - 2 * a12 * v1 * v2 + a11 * v2**2) / det
    ok = np.triu(np.ones_like(det, dtype=bool)) & (det > 1e-9 * a11 * a22)
    explained = np.where(ok, explained, -np.inf)
    i, j = np.unravel_index(np.argmax(explained), explained.shape)
    return float(g[i]), float(g[j])


def fit_segmented(
    X: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    q: float | None = None,
    step: float = 0.5,
    refine: float | None = None,
) -> Segmented:
    """Profile the loss over a grid of breakpoint pairs τ_h ≤ τ_c and keep the best.

    With ``refine``, a first pass on a grid of ``step`` degrees is followed by a second on a grid of ``refine``
    degrees within one ``step`` of the first answer (used for quantiles, where each fit is a linear programme).
    """
    g = grid(t, step)
    if q is None and not refine:
        th, tc = _ols_profile(X, y, t, g)
        return fit_fixed(X, y, t, th, tc)
    best = None
    for i, th in enumerate(g):
        for tc in g[i:]:
            beta, loss = _fit_at(X, y, t, th, tc, q)
            if best is None or loss < best[3]:
                best = (th, tc, beta, loss)
    if refine:
        th0, tc0 = best[0], best[1]
        fine_h = np.arange(th0 - step, th0 + step + refine / 2, refine)
        fine_c = np.arange(tc0 - step, tc0 + step + refine / 2, refine)
        for th in fine_h:
            for tc in fine_c:
                if tc < th:
                    continue
                beta, loss = _fit_at(X, y, t, th, tc, q)
                if loss < best[3]:
                    best = (th, tc, beta, loss)
    th, tc, beta, loss = best
    return Segmented(q, float(th), float(tc), float(beta[-2]), float(beta[-1]), beta, loss, len(y))


def fit_fixed(
    X: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    tau_h: float,
    tau_c: float,
    q: float | None = None,
):
    """The same model with the breakpoints given."""
    beta, loss = _fit_at(X, y, t, tau_h, tau_c, q)
    return Segmented(q, tau_h, tau_c, float(beta[-2]), float(beta[-1]), beta, loss, len(y))


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a moving-block bootstrap sample of length n, blocks of ``block`` consecutive days."""
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def newey_west(Z: np.ndarray, r: np.ndarray, lags: int) -> np.ndarray:
    """Heteroskedasticity and autocorrelation consistent covariance of least-squares coefficients."""
    n = len(r)
    zinv = np.linalg.pinv(Z.T @ Z)
    u = Z * r[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = u[lag:].T @ u[:-lag]
        s += w * (g + g.T)
    return zinv @ s @ zinv * n / (n - Z.shape[1])
