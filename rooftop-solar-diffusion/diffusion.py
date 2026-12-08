"""Diffusion curves fitted to counts of new adopters per year.

Every curve gives the cumulative number of adopters N(t), with a ceiling m (the market potential):

- Bass (1969), in the continuous-time form of Srinivasan and Mason (1986): the share of the ceiling reached t years after
  launch is F(t) = (1 - exp(-(p+q)t)) / (1 + (q/p) exp(-(p+q)t)). p is the coefficient of innovation (adoption that
  does not depend on earlier adopters), q the coefficient of imitation (adoption in proportion to the share already in).
- logistic: N(t) = m / (1 + exp(-r(t - t0))), an S-curve symmetric about t0, the limit of Bass when p is near 0.
- Gompertz: N(t) = m exp(-b exp(-c t)), an S-curve that approaches its ceiling more slowly than it left the floor.
- generalised Bass (Bass, Krishnan and Jain 1994): Bass with time replaced by X(t) = t + beta ln(P(t)/P(0)), so a
  falling price P moves adoption forward when beta < 0.
- two waves: the sum of two Bass curves, the second launched tau years after the first.

All are fitted by nonlinear least squares to the adopters of each year, n_k = N(k+1) - N(k), which is what a register
counts, with year k spanning [k, k+1) after launch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares


def bass_share(t: np.ndarray, p: float, q: float) -> np.ndarray:
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    e = np.exp(-(p + q) * t)
    return (1.0 - e) / (1.0 + (q / p) * e)


def bass_cumulative(t: np.ndarray, m: float, p: float, q: float) -> np.ndarray:
    return m * bass_share(t, p, q)


def logistic_cumulative(t: np.ndarray, m: float, r: float, t0: float) -> np.ndarray:
    return m / (1.0 + np.exp(-r * (np.asarray(t, dtype=float) - t0)))


def gompertz_cumulative(t: np.ndarray, m: float, b: float, c: float) -> np.ndarray:
    return m * np.exp(-b * np.exp(-c * np.asarray(t, dtype=float)))


@dataclass(frozen=True)
class Curve:
    name: str
    cumulative: Callable[..., np.ndarray]
    names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


CURVES: dict[str, Curve] = {
    "bass": Curve("bass", bass_cumulative, ("m", "p", "q"), (0.0, 1e-7, 0.0), (np.inf, 1.0, 3.0)),
    "logistic": Curve("logistic", logistic_cumulative, ("m", "r", "t0"), (0.0, 1e-4, -50.0), (np.inf, 5.0, 200.0)),
    "gompertz": Curve("gompertz", gompertz_cumulative, ("m", "b", "c"), (0.0, 1e-3, 1e-4), (np.inf, 1e4, 5.0)),
}
M_CAP = 1e3  # the ceiling may not exceed this multiple of the adopters seen so far


@dataclass(frozen=True)
class Fit:
    curve: str
    params: dict[str, float]
    sse: float
    n_obs: int
    at_cap: bool  # the ceiling hit its upper bound: the data do not bound m
    at_floor: bool = False  # the ceiling sits on the adopters seen so far: the curve reads the data as saturation
    m_se: float = float("nan")  # asymptotic standard error of m (nan when the Jacobian is singular)
    extra: dict = field(default_factory=dict)

    def cumulative(self, t: np.ndarray) -> np.ndarray:
        return CURVES[self.curve].cumulative(t, *self.params.values())

    def increments(self, periods: int, start: int = 0) -> np.ndarray:
        """Adopters in years start, start+1, ..., start+periods-1 (year k spans [k, k+1))."""
        edges = np.arange(start, start + periods + 1, dtype=float)
        return np.diff(self.cumulative(edges))

    @property
    def rmse(self) -> float:
        return float(np.sqrt(self.sse / self.n_obs))


def _starts(curve: str, n: np.ndarray) -> list[np.ndarray]:
    total, last, span = float(n.sum()), float(n[-1]), float(len(n))
    out = []
    for mult in (1.2, 2.0, 4.0, 10.0):
        m0 = max(total * mult, total + last)
        if curve == "bass":
            out += [np.array([m0, p0, q0]) for p0, q0 in ((0.002, 0.3), (0.01, 0.5), (0.0005, 0.6), (0.02, 0.1))]
        elif curve == "logistic":
            out += [np.array([m0, r0, span * f]) for r0, f in ((0.3, 1.0), (0.5, 0.8), (0.2, 1.3))]
        else:
            out += [np.array([m0, b0, c0]) for b0, c0 in ((5.0, 0.15), (20.0, 0.2), (3.0, 0.08), (50.0, 0.3))]
    return out


def _solve(resid: Callable, starts: list[np.ndarray], lower: np.ndarray, upper: np.ndarray, max_nfev: int = 20000):
    best = None
    for x0 in starts:
        x0 = np.clip(x0, lower + 1e-9 * np.maximum(np.abs(lower), 1e-9), upper - 1e-9 * np.abs(upper))
        try:
            r = least_squares(resid, x0, bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev)
        except ValueError:
            continue
        if best is None or r.cost < best.cost - 1e-12 * max(abs(best.cost), 1.0):
            best = r
    if best is None:
        raise RuntimeError("no starting point converged")
    return best


def _m_se(r, n_obs: int, scale: float) -> float:
    """Asymptotic standard error of the first parameter, sigma^2 (J'J)^-1 with residuals in counts."""
    k = r.x.size
    if n_obs <= k:
        return float("nan")
    j = r.jac * scale
    sigma2 = float(np.sum((r.fun * scale) ** 2)) / (n_obs - k)
    try:
        cov = np.linalg.inv(j.T @ j) * sigma2
    except np.linalg.LinAlgError:
        return float("nan")
    return float(np.sqrt(cov[0, 0])) if cov[0, 0] > 0 else float("nan")


def fit(curve: str, n: np.ndarray, quick: bool = False) -> Fit:
    """Least-squares fit of one curve to the adopters per year n (year k spans [k, k+1) after launch).

    quick uses four starting points instead of sixteen and fewer evaluations, for the hundreds of regional fits."""
    n = np.asarray(n, dtype=float)
    c = CURVES[curve]
    edges = np.arange(len(n) + 1, dtype=float)
    lower = np.array(c.lower, dtype=float)
    upper = np.array(c.upper, dtype=float)
    lower[0] = float(n.sum())
    upper[0] = M_CAP * max(float(n.sum()), 1.0)
    scale = max(float(n.max()), 1.0)

    def resid(theta: np.ndarray) -> np.ndarray:
        return (np.diff(c.cumulative(edges, *theta)) - n) / scale

    starts = _starts(curve, n)
    r = _solve(resid, starts[:: len(starts) // 4] if quick else starts, lower, upper, 3000 if quick else 20000)
    sse = float(np.sum((r.fun * scale) ** 2))
    return Fit(
        curve,
        dict(zip(c.names, map(float, r.x), strict=True)),
        sse,
        len(n),
        bool(r.x[0] >= upper[0] * 0.999),
        bool(r.x[0] <= lower[0] * 1.001),
        _m_se(r, len(n), scale),
    )


def fit_gbm(n: np.ndarray, price: np.ndarray) -> Fit:
    """Generalised Bass: X at the end of year k is (k+1) + beta ln(price_k / price_0)."""
    n = np.asarray(n, dtype=float)
    lp = np.log(np.asarray(price, dtype=float) / float(price[0]))
    x_edges = np.arange(len(n) + 1, dtype=float)
    scale = max(float(n.max()), 1.0)
    lower = np.array([float(n.sum()), 1e-7, 0.0, -10.0])
    upper = np.array([M_CAP * max(float(n.sum()), 1.0), 1.0, 3.0, 10.0])

    def cum(theta: np.ndarray) -> np.ndarray:
        m, p, q, beta = theta
        x = x_edges + np.concatenate([[0.0], beta * lp])
        return bass_cumulative(x, m, p, q)

    def resid(theta: np.ndarray) -> np.ndarray:
        return (np.diff(cum(theta)) - n) / scale

    starts = [np.append(s, b) for s in _starts("bass", n) for b in (-1.0, 0.0, 1.0)]
    r = _solve(resid, starts, lower, upper)
    sse = float(np.sum((r.fun * scale) ** 2))
    params = dict(zip(("m", "p", "q", "beta"), map(float, r.x), strict=True))
    return Fit(
        "gbm",
        params,
        sse,
        len(n),
        bool(r.x[0] >= upper[0] * 0.999),
        bool(r.x[0] <= lower[0] * 1.001),
        _m_se(r, len(n), scale),
        {"fitted": np.diff(cum(r.x)).tolist()},
    )


def fit_two_waves(n: np.ndarray, tau: int) -> Fit:
    """Two Bass curves, the second launched at the start of year tau (an integer number of years after the first)."""
    n = np.asarray(n, dtype=float)
    edges = np.arange(len(n) + 1, dtype=float)
    scale = max(float(n.max()), 1.0)
    before, after = float(n[:tau].sum()), float(n[tau:].sum())
    lower = np.array([before, 1e-7, 0.0, 0.0, 1e-7, 0.0])
    upper = np.array([M_CAP * max(before, 1.0), 1.0, 3.0, M_CAP * max(after, 1.0), 1.0, 3.0])

    def cum(theta: np.ndarray) -> np.ndarray:
        m1, p1, q1, m2, p2, q2 = theta
        return bass_cumulative(edges, m1, p1, q1) + bass_cumulative(edges - tau, m2, p2, q2)

    def resid(theta: np.ndarray) -> np.ndarray:
        return (np.diff(cum(theta)) - n) / scale

    starts = []
    for a in _starts("bass", n[:tau])[::3]:
        for b in _starts("bass", n[tau:])[::3]:
            a2, b2 = a.copy(), b.copy()
            a2[0], b2[0] = max(a[0], before * 1.05), max(b[0], after * 1.05)
            starts.append(np.concatenate([a2, b2]))
    r = _solve(resid, starts, lower, upper)
    sse = float(np.sum((r.fun * scale) ** 2))
    names = ("m1", "p1", "q1", "m2", "p2", "q2")
    params = dict(zip(names, map(float, r.x), strict=True))
    return Fit("two_waves", params, sse, len(n), False, False, float("nan"), {"tau": tau, "fitted": np.diff(cum(r.x)).tolist()})


def bic(f: Fit, k: int) -> float:
    """Schwarz criterion for a least-squares fit with k estimated parameters (Gaussian errors)."""
    return f.n_obs * float(np.log(f.sse / f.n_obs)) + k * float(np.log(f.n_obs))


def peak_year(f: Fit) -> float | None:
    """Years from launch to the peak of yearly adoptions (Bass: ln(q/p)/(p+q), only when q > p)."""
    if f.curve == "bass":
        p, q = f.params["p"], f.params["q"]
        return float(np.log(q / p) / (p + q)) if q > p else None
    if f.curve == "logistic":
        return f.params["t0"]
    if f.curve == "gompertz":
        b, c = f.params["b"], f.params["c"]
        return float(np.log(b) / c) if b > 1 else None
    return None


def rolling(
    n: np.ndarray, first: int, horizon: int, curves: tuple[str, ...] = ("bass", "logistic", "gompertz")
) -> tuple[list, list]:
    """For every cut-off o >= first, fit on years 0..o-1 and forecast years o..o+horizon-1.

    Returns the fits (one row per cut-off and curve) and the forecasts (one row per cut-off, model and horizon), with
    the naive benchmark that repeats the last year seen."""
    n = np.asarray(n, dtype=float)
    fits, forecasts = [], []
    for o in range(first, len(n) + 1):
        h = min(horizon, len(n) - o)
        preds = {"naive": np.repeat(n[o - 1], h)}
        for curve in curves:
            f = fit(curve, n[:o])
            fits.append(
                {"cutoff": o, "curve": curve, "seen": float(n[:o].sum()), "at_cap": f.at_cap, "at_floor": f.at_floor, **f.params}
            )
            if h:
                preds[curve] = f.increments(h, start=o)
        for model, pred in preds.items():
            for k in range(h):
                forecasts.append({"cutoff": o, "model": model, "h": k + 1, "actual": float(n[o + k]), "pred": float(pred[k])})
    return fits, forecasts
