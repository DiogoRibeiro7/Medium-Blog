"""Structural breaks and the reliability of common one-step forecasting methods.

Everything the companion computes goes through this module. The study is laid out with the
ADEMP structure of Morris, White and Crowther (2019); DESIGN.md states the question, the
hypotheses and the design and was written before the first run.

1. Design and scenarios: ``Design`` (sample size, forecast origins, window, trimming, interval
   level) and ``Scenario`` (an AR(1) process around a level, with a break in the level, the
   innovation variance or the persistence at a known date).
2. Simulation: ``simulate`` draws replications; the infeasible ``oracle`` forecast knows the
   process.
3. Forecasting methods, each re-estimated at every origin with data up to the origin only:
   naive, historical mean, AR(1) on an expanding window, AR(1) on a rolling window, simple
   exponential smoothing, and AR(1) after a sup-F break test.
4. Evaluation: relative mean squared forecast error with bootstrap intervals, win shares,
   selection regret, interval coverage, bias.

All functions are vectorised over replications: a panel is an array of shape (R, n).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

MASTER_SEED: int = 20261201
METHODS: tuple[str, ...] = ("naive", "mean", "ar_expanding", "ar_rolling", "ses", "ar_break")
METHOD_LABELS: dict[str, str] = {
    "naive": "Naive (last value)",
    "mean": "Historical mean",
    "ar_expanding": "AR(1), expanding window",
    "ar_rolling": "AR(1), rolling window",
    "ses": "Exponential smoothing",
    "ar_break": "AR(1) after a break test",
    "oracle": "Oracle (knows the process)",
}
BreakKind = Literal["none", "mean", "variance", "persistence"]
Innovations = Literal["normal", "t5"]


# --------------------------------------------------------------------------------------------
# 1. Design and scenarios
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Design:
    """Fixed features of the experiment.

    Attributes:
        n_obs: observations per replication, indexed 0..n_obs-1.
        first_origin: index of the first forecast origin; forecasts are made at every origin
            t = first_origin, ..., n_obs - 2 for the target t + 1.
        burn_in: discarded steps simulated under the pre-break regime before index 0.
        rolling_window: regression observations used by the rolling-window AR(1).
        trim: minimum share of the sample in each regime for the break test.
        level: nominal coverage of the prediction intervals.
        alpha_grid: smoothing constants searched by exponential smoothing.
    """

    n_obs: int = 301
    first_origin: int = 240
    burn_in: int = 200
    rolling_window: int = 40
    trim: float = 0.15
    level: float = 0.90
    alpha_grid: tuple[float, ...] = field(default_factory=lambda: tuple(round(0.02 * i, 2) for i in range(1, 50)))

    def __post_init__(self) -> None:
        if self.n_obs < self.first_origin + 2:
            raise ValueError("n_obs must leave at least one target after the first origin")
        if self.first_origin < 20:
            raise ValueError("first_origin must be at least 20")
        if not 3 <= self.rolling_window <= self.first_origin:
            raise ValueError("rolling_window must lie between 3 and first_origin")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        if not 0.0 < self.trim < 0.5:
            raise ValueError("trim must lie strictly between 0 and 0.5")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1")
        if len(self.alpha_grid) == 0 or not all(0.0 < a <= 1.0 for a in self.alpha_grid):
            raise ValueError("alpha_grid must be a non-empty set of values in (0, 1]")

    @property
    def origins(self) -> IntArray:
        """Forecast origins t; the target of origin t is t + 1."""
        return np.arange(self.first_origin, self.n_obs - 1, dtype=np.int64)

    @property
    def targets(self) -> IntArray:
        return self.origins + 1

    @property
    def z(self) -> float:
        """Standard normal quantile for a central interval of nominal coverage ``level``."""
        return NormalDist().inv_cdf(0.5 + self.level / 2.0)


@dataclass(frozen=True)
class Scenario:
    """A data-generating process: y_t = mu_t + u_t, u_t = phi_t u_{t-1} + sigma_t e_t.

    Before the break mu = 0, phi = ``phi`` and sigma = 1. At index ``tau`` (the first
    observation of the new regime) one of them changes:

    * ``kind="mean"``: mu becomes ``delta`` (in units of the pre-break innovation s.d.);
    * ``kind="variance"``: sigma becomes ``sigma_after``;
    * ``kind="persistence"``: phi becomes ``phi_after``.
    """

    key: str
    label: str
    kind: BreakKind = "none"
    tau: int | None = None
    delta: float = 0.0
    sigma_after: float = 1.0
    phi: float = 0.6
    phi_after: float | None = None
    innovations: Innovations = "normal"

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("key must be non-empty")
        if self.kind not in ("none", "mean", "variance", "persistence"):
            raise ValueError(f"unknown break kind {self.kind!r}")
        if self.innovations not in ("normal", "t5"):
            raise ValueError(f"unknown innovations {self.innovations!r}")
        if not -1.0 < self.phi < 1.0:
            raise ValueError("phi must lie in (-1, 1) for a stationary pre-break regime")
        if self.kind == "none":
            if self.tau is not None:
                raise ValueError("a no-break scenario takes no tau")
            return
        if self.tau is None or self.tau < 1:
            raise ValueError("a break scenario needs tau >= 1")
        if self.kind == "mean" and self.delta == 0.0:
            raise ValueError("a mean break needs delta != 0")
        if self.kind == "variance" and (self.sigma_after <= 0.0 or self.sigma_after == 1.0):
            raise ValueError("a variance break needs sigma_after > 0 and != 1")
        if self.kind == "persistence" and (self.phi_after is None or not -1.0 < self.phi_after < 1.0):
            raise ValueError("a persistence break needs phi_after in (-1, 1)")

    def paths(self, n: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Deterministic paths (mu_t, phi_t, sigma_t) for t = 0..n-1."""
        if n < 2:
            raise ValueError("n must be at least 2")
        mu = np.zeros(n)
        phi = np.full(n, self.phi)
        sigma = np.ones(n)
        if self.kind != "none":
            assert self.tau is not None
            if self.tau >= n:
                raise ValueError("tau must be inside the sample")
            if self.kind == "mean":
                mu[self.tau :] = self.delta
            elif self.kind == "variance":
                sigma[self.tau :] = self.sigma_after
            else:
                assert self.phi_after is not None
                phi[self.tau :] = self.phi_after
        return mu, phi, sigma

    def post_break_mask(self, targets: IntArray) -> BoolArray:
        """Targets at or after the break (all targets when there is no break)."""
        if self.tau is None:
            return np.ones(len(targets), dtype=bool)
        return np.asarray(targets >= self.tau)


def main_scenarios() -> list[Scenario]:
    """The thirteen scenarios of the main design (phi = 0.6, Gaussian innovations)."""
    out = [Scenario("none", "No break")]
    when = {120: "old", 220: "recent", 270: "in window"}
    for delta in (0.5, 1.0, 2.0):
        for tau, w in when.items():
            out.append(Scenario(f"mean{delta:g}_{tau}", f"Level shift {delta:g}, {w}", "mean", tau, delta=delta))
    out.append(Scenario("var_220", "Variance x4, recent", "variance", 220, sigma_after=2.0))
    out.append(Scenario("var_270", "Variance x4, in window", "variance", 270, sigma_after=2.0))
    out.append(Scenario("phi_220", "Persistence 0.6 to 0.9, recent", "persistence", 220, phi_after=0.9))
    return out


def robustness_variants() -> dict[str, tuple[dict[str, object], dict[str, object]]]:
    """Variant name -> (scenario overrides, design overrides)."""
    return {
        "phi0.3": ({"phi": 0.3}, {}),
        "phi0.9": ({"phi": 0.9}, {}),
        "t5": ({"innovations": "t5"}, {}),
        "window20": ({}, {"rolling_window": 20}),
        "window80": ({}, {"rolling_window": 80}),
    }


ROBUSTNESS_KEYS: tuple[str, ...] = ("none", "mean1_220", "mean1_270", "var_220")


def seed_for(variant: int, scenario: int) -> np.random.SeedSequence:
    """Independent, reproducible stream for a (variant, scenario) pair."""
    if variant < 0 or scenario < 0:
        raise ValueError("indices must be non-negative")
    return np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=(variant, scenario))


# --------------------------------------------------------------------------------------------
# 2. Simulation and the oracle
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    """Simulated replications and the paths that generated them."""

    y: FloatArray  # (R, n)
    mu: FloatArray  # (n,)
    phi: FloatArray  # (n,)
    sigma: FloatArray  # (n,)


def _draw_innovations(rng: np.random.Generator, kind: Innovations, shape: tuple[int, int]) -> FloatArray:
    if kind == "normal":
        return rng.standard_normal(shape)
    df = 5.0
    return rng.standard_t(df, size=shape) / math.sqrt(df / (df - 2.0))


def simulate(scenario: Scenario, design: Design, n_reps: int, seed: np.random.SeedSequence | int) -> Panel:
    """Draw ``n_reps`` replications of ``scenario``.

    Innovations are drawn in one block of shape (n_reps, burn_in + n_obs), filled row by row,
    so the first k replications of a larger draw equal a draw of k replications with the same
    seed. The burn-in runs under the pre-break regime (mu = 0, phi, sigma = 1) from u = 0.
    """
    if n_reps < 1:
        raise ValueError("n_reps must be positive")
    rng = np.random.default_rng(seed)
    n, b = design.n_obs, design.burn_in
    mu, phi, sigma = scenario.paths(n)
    e = _draw_innovations(rng, scenario.innovations, (n_reps, b + n))
    u = np.zeros(n_reps)
    for s in range(b):
        u = scenario.phi * u + e[:, s]
    y = np.empty((n_reps, n))
    for t in range(n):
        u = phi[t] * u + sigma[t] * e[:, b + t]
        y[:, t] = mu[t] + u
    return Panel(y=y, mu=mu, phi=phi, sigma=sigma)


def oracle(panel: Panel, design: Design) -> tuple[FloatArray, FloatArray]:
    """Infeasible forecast E[y_{t+1} | y_t] = mu_{t+1} + phi_{t+1} (y_t - mu_t) and its s.d."""
    t = design.origins
    f = panel.mu[t + 1] + panel.phi[t + 1] * (panel.y[:, t] - panel.mu[t])
    scale = np.broadcast_to(panel.sigma[t + 1], f.shape).copy()
    return f, scale


# --------------------------------------------------------------------------------------------
# 3. Forecasting methods
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecasts:
    """Point forecasts and the standard deviation used for the interval, shape (R, P)."""

    mean: FloatArray
    scale: FloatArray
    diagnostics: dict[str, NDArray] = field(default_factory=dict)


def _check_panel(y: FloatArray, design: Design) -> FloatArray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError("y must have shape (replications, observations)")
    if y.shape[1] != design.n_obs:
        raise ValueError(f"y has {y.shape[1]} observations, the design expects {design.n_obs}")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values")
    return y


@dataclass(frozen=True)
class _Moments:
    """Cumulative sums over regression observations s = 1..k (index k; index 0 is zero) of the
    AR(1) regression of z_s = y_s on x_s = y_{s-1}."""

    x: FloatArray
    z: FloatArray
    xx: FloatArray
    xz: FloatArray
    zz: FloatArray


def _moments(y: FloatArray) -> _Moments:
    x, z = y[:, :-1], y[:, 1:]

    def c(a: FloatArray) -> FloatArray:
        out = np.zeros((a.shape[0], a.shape[1] + 1))
        np.cumsum(a, axis=1, out=out[:, 1:])
        return out

    return _Moments(c(x), c(z), c(x * x), c(x * z), c(z * z))


def _segment_ols(
    m: _Moments, a: IntArray | int, b: IntArray | int, rows: IntArray | None = None
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """OLS of y_s on (1, y_{s-1}) over regression observations s = a..b (inclusive).

    Without ``rows``, ``a`` and ``b`` broadcast against each other and every replication is
    fitted on every segment: outputs have shape (R, *broadcast). With ``rows`` (1-D, same
    length as ``a`` and ``b``), replication rows[i] is fitted on segment a[i]..b[i] only and
    outputs are 1-D. Returns intercept, slope, sum of squared residuals and the number of
    observations.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = (b - a + 1).astype(float)
    if np.any(n < 3):
        raise ValueError("each segment needs at least 3 observations")
    r = slice(None) if rows is None else np.asarray(rows)
    if rows is not None and not (r.shape == a.shape == b.shape and r.ndim == 1):
        raise ValueError("rows, a and b must be 1-D arrays of the same length")

    def seg(c: FloatArray) -> FloatArray:
        return c[r, b] - c[r, a - 1]

    sx, sz, sxx, sxz, szz = (seg(c) for c in (m.x, m.z, m.xx, m.xz, m.zz))
    # Centred cross-products are more accurate than raw ones when the level is large.
    cxx = sxx - sx * sx / n
    cxz = sxz - sx * sz / n
    czz = szz - sz * sz / n
    slope = cxz / cxx
    intercept = (sz - slope * sx) / n
    ssr = np.maximum(czz - slope * cxz, 1e-12)
    return intercept, slope, ssr, np.broadcast_to(n, slope.shape)


def naive(y: FloatArray, design: Design) -> Forecasts:
    """Last value; interval scale is the root mean square of past first differences."""
    y = _check_panel(y, design)
    t = design.origins
    d2 = np.zeros((y.shape[0], y.shape[1]))
    np.cumsum(np.diff(y, axis=1) ** 2, axis=1, out=d2[:, 1:])
    return Forecasts(y[:, t].copy(), np.sqrt(d2[:, t] / t))


def historical_mean(y: FloatArray, design: Design) -> Forecasts:
    """Mean of y_0..y_t; interval scale is the sample s.d. of y_0..y_t."""
    y = _check_panel(y, design)
    t = design.origins
    c1 = np.cumsum(y, axis=1)
    c2 = np.cumsum(y * y, axis=1)
    k = (t + 1).astype(float)
    mean = c1[:, t] / k
    var = (c2[:, t] - k * mean**2) / (k - 1)
    return Forecasts(mean, np.sqrt(np.maximum(var, 0.0)))


def ar_expanding(y: FloatArray, design: Design) -> Forecasts:
    """AR(1) by OLS on all regression observations s = 1..t."""
    y = _check_panel(y, design)
    t = design.origins
    a, b, ssr, n = _segment_ols(_moments(y), np.ones_like(t), t)
    return Forecasts(a + b * y[:, t], np.sqrt(ssr / (n - 2)), {"slope": b})


def ar_rolling(y: FloatArray, design: Design) -> Forecasts:
    """AR(1) by OLS on the last ``design.rolling_window`` regression observations."""
    y = _check_panel(y, design)
    t = design.origins
    w = design.rolling_window
    a, b, ssr, n = _segment_ols(_moments(y), t - w + 1, t)
    return Forecasts(a + b * y[:, t], np.sqrt(ssr / (n - 2)), {"slope": b})


def exponential_smoothing(y: FloatArray, design: Design) -> Forecasts:
    """Simple exponential smoothing with the level started at y_0.

    At each origin t the smoothing constant is the grid value with the smallest in-sample sum
    of squared one-step errors e_s = y_s - level_{s-1}, s = 1..t; the forecast is level_t.
    """
    y = _check_panel(y, design)
    alpha = np.asarray(design.alpha_grid, dtype=float)[None, :]
    r = y.shape[0]
    level = np.repeat(y[:, :1], alpha.shape[1], axis=1)
    sse = np.zeros_like(level)
    origins = set(int(t) for t in design.origins)
    first = design.first_origin
    p = len(design.origins)
    mean = np.empty((r, p))
    scale = np.empty((r, p))
    chosen = np.empty((r, p))
    rows = np.arange(r)
    for s in range(1, y.shape[1]):
        e = y[:, s : s + 1] - level
        sse += e * e
        level += alpha * e
        if s in origins:
            j = np.argmin(sse, axis=1)
            k = s - first
            mean[:, k] = level[rows, j]
            scale[:, k] = np.sqrt(sse[rows, j] / s)
            chosen[:, k] = alpha[0, j]
    return Forecasts(mean, scale, {"alpha": chosen})


def sup_f(y: FloatArray, t: int, trim: float) -> tuple[FloatArray, IntArray, int]:
    """Sup-F statistic for one break in intercept and slope of the AR(1) regression on
    observations s = 1..t (Andrews 1993), with each regime holding at least ``trim`` of them.

    Returns the statistic, the estimated first regression observation of the second regime
    (the least-squares break date) and the minimum regime size.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[1] < t + 1:
        raise ValueError("y must have shape (R, >= t + 1)")
    m = _moments(y[:, : t + 1])
    h = max(int(math.ceil(trim * t)), 3)
    k = np.arange(h + 1, t - h + 2)
    if len(k) == 0:
        raise ValueError("sample too short for this trimming")
    _, _, ssr0, _ = _segment_ols(m, 1, t)
    _, _, ssr1, _ = _segment_ols(m, np.ones_like(k), k - 1)
    _, _, ssr2, _ = _segment_ols(m, k, np.full_like(k, t))
    ssr_k = ssr1 + ssr2
    q = 2
    f = ((ssr0[:, None] - ssr_k) / q) / (ssr_k / (t - 2 * q))
    j = np.argmax(f, axis=1)
    return f[np.arange(len(f)), j], k[j], h


def ar_break(y: FloatArray, design: Design, critical_value: float) -> Forecasts:
    """AR(1) after a sup-F break test at every origin.

    If the statistic exceeds ``critical_value`` the AR(1) is re-estimated on the observations
    from the estimated break date onwards; otherwise on all observations.
    """
    if not np.isfinite(critical_value) or critical_value <= 0:
        raise ValueError("critical_value must be a positive number")
    y = _check_panel(y, design)
    r = y.shape[0]
    p = len(design.origins)
    full = ar_expanding(y, design)
    mean = full.mean.copy()
    scale = full.scale.copy()
    reject = np.zeros((r, p), dtype=bool)
    khat = np.zeros((r, p), dtype=np.int64)
    stat = np.zeros((r, p))
    m = _moments(y)
    for i, t in enumerate(design.origins):
        f, k, _ = sup_f(y, int(t), design.trim)
        stat[:, i], khat[:, i] = f, k
        rej = f > critical_value
        reject[:, i] = rej
        if rej.any():
            rr = np.flatnonzero(rej)
            a, b, ssr, n = _segment_ols(m, k[rr], np.full(len(rr), int(t)), rows=rr)
            mean[rr, i] = a + b * y[rr, t]
            scale[rr, i] = np.sqrt(ssr / (n - 2))
    return Forecasts(mean, scale, {"reject": reject, "break_obs": khat, "sup_f": stat})


def null_critical_value(
    design: Design, n_reps: int, phi: float, seed: np.random.SeedSequence | int
) -> tuple[float, FloatArray]:
    """95th percentile of the sup-F statistic at the first origin in no-break replications."""
    panel = simulate(Scenario("null", "No break", phi=phi), design, n_reps, seed)
    f, _, _ = sup_f(panel.y, design.first_origin, design.trim)
    return float(np.quantile(f, 0.95)), f


def all_forecasts(y: FloatArray, design: Design, critical_value: float) -> dict[str, Forecasts]:
    """Every method of the study, keyed as in ``METHODS``."""
    return {
        "naive": naive(y, design),
        "mean": historical_mean(y, design),
        "ar_expanding": ar_expanding(y, design),
        "ar_rolling": ar_rolling(y, design),
        "ses": exponential_smoothing(y, design),
        "ar_break": ar_break(y, design, critical_value),
    }


# --------------------------------------------------------------------------------------------
# 4. Evaluation
# --------------------------------------------------------------------------------------------


def errors_and_coverage(y: FloatArray, fc: Forecasts, design: Design) -> tuple[FloatArray, BoolArray]:
    """Forecast errors y_{t+1} - forecast and whether each target is inside the interval."""
    y = _check_panel(y, design)
    if fc.mean.shape != (y.shape[0], len(design.origins)) or fc.scale.shape != fc.mean.shape:
        raise ValueError("forecasts do not match the panel and the design")
    err = y[:, design.targets] - fc.mean
    return err, np.abs(err) <= design.z * fc.scale


def per_replication_mse(err: FloatArray, mask: BoolArray | None = None) -> FloatArray:
    """Mean squared error of each replication over the targets selected by ``mask``."""
    err = np.asarray(err, dtype=float)
    if mask is None:
        return np.mean(err * err, axis=1)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (err.shape[1],) or not mask.any():
        raise ValueError("mask must select at least one target")
    return np.mean(err[:, mask] ** 2, axis=1)


def bootstrap_indices(n_reps: int, n_boot: int, seed: int | np.random.SeedSequence) -> IntArray:
    """Resampling indices over replications, shared by every method of a scenario."""
    if n_reps < 2 or n_boot < 1:
        raise ValueError("need at least 2 replications and 1 resample")
    return np.random.default_rng(seed).integers(0, n_reps, size=(n_boot, n_reps))


def relative_msfe(mse: FloatArray, mse_oracle: FloatArray, boot: IntArray) -> tuple[float, float, float]:
    """Ratio of mean MSEs (method / oracle) and its 95% percentile bootstrap interval."""
    mse = np.asarray(mse, dtype=float)
    mse_oracle = np.asarray(mse_oracle, dtype=float)
    if mse.shape != mse_oracle.shape or mse.ndim != 1:
        raise ValueError("per-replication MSEs must be 1-D arrays of the same length")
    ratio = float(mse.mean() / mse_oracle.mean())
    rb = mse[boot].mean(axis=1) / mse_oracle[boot].mean(axis=1)
    lo, hi = np.quantile(rb, [0.025, 0.975])
    return ratio, float(lo), float(hi)


def win_shares(mse_by_method: FloatArray, tol: float = 1e-12) -> FloatArray:
    """Share of replications each method wins (lowest MSE), exact ties split equally.

    ``mse_by_method`` has shape (M, R); the result has shape (M,) and sums to one.
    """
    mse_by_method = np.asarray(mse_by_method, dtype=float)
    if mse_by_method.ndim != 2:
        raise ValueError("expected an (M, R) array")
    best = mse_by_method.min(axis=0)
    is_best = mse_by_method <= best + tol
    credit = is_best / is_best.sum(axis=0)
    return credit.mean(axis=1)


def selection_regret(shares: FloatArray, rel: FloatArray) -> float:
    """Expected relative MSFE of the backtest winner minus that of the population best."""
    shares = np.asarray(shares, dtype=float)
    rel = np.asarray(rel, dtype=float)
    if shares.shape != rel.shape:
        raise ValueError("shares and relative MSFEs must align")
    return float(shares @ rel - rel.min())


def diebold_mariano(e1: FloatArray, e2: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Diebold-Mariano test of equal squared-error loss for one-step forecasts, per replication.

    d_t = e1_t^2 - e2_t^2; the statistic is mean(d) / sqrt(var(d) / P), compared with the
    standard normal (for one-step forecasts no autocorrelation correction is used). Positive
    values mean the first method has the larger loss. Replications with var(d) = 0 (identical
    forecasts) get a statistic of 0 and a p-value of 1.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    if e1.shape != e2.shape or e1.ndim != 2 or e1.shape[1] < 2:
        raise ValueError("errors must be (R, P) arrays of the same shape with P >= 2")
    d = e1 * e1 - e2 * e2
    p = d.shape[1]
    sd = d.std(axis=1, ddof=1)
    ok = sd > 0
    stat = np.zeros(d.shape[0])
    stat[ok] = d[ok].mean(axis=1) / (sd[ok] / math.sqrt(p))
    cdf = np.vectorize(NormalDist().cdf)
    pval = np.ones(d.shape[0])
    if ok.any():
        pval[ok] = 2.0 * (1.0 - cdf(np.abs(stat[ok])))
    return stat, pval
