"""Methods: seasonal adjustment, local projections with instruments, cluster-robust inference and the thresholds at
which a spending cut stops paying for itself."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Seasonal adjustment ---------------------------------------------------------------------------------------------------
def seasonal_adjust(x: pd.Series, years: int = 5, method: str = "median") -> pd.Series:
    """Classical moving-seasonal adjustment of a quarterly series (PeriodIndex).

    Trend by a centred 2x4 moving average, seasonal-irregular ratio around it, seasonal factor for each quarter as the
    centred median of that quarter's ratios over ``years`` years (fewer at the ends), factors normalised to average one
    over four consecutive quarters. The median keeps a one-off (a suspended bonus) out of the factor, so it stays in the
    adjusted series as the cut it was. ``method="mean"`` averages the ratios instead, the variant a one-off leaks into.
    Multiplicative (in logs) for a series that is always positive, additive otherwise. The
    factor may drift, so a change in the timing of a payment (a bonus month moved, a 13th salary paid in twelfths)
    is followed after a year or two.
    """
    x = x.astype(float)
    positive = bool((x > 0).all())
    z = np.log(x) if positive else x
    w = np.array([0.5, 1, 1, 1, 0.5]) / 4
    trend = z.rolling(5, center=True).apply(lambda v: float(np.dot(v, w)), raw=True)
    si = z - trend
    q = np.asarray(x.index.quarter)
    s = pd.Series(np.nan, index=x.index)
    for k in range(1, 5):
        sub = si[q == k]
        roll = sub.rolling(years, center=True, min_periods=2)
        s[q == k] = (roll.median() if method == "median" else roll.mean()).to_numpy()
    s = s.ffill().bfill()
    norm = s.rolling(5, center=True).apply(lambda v: float(np.dot(v, w)), raw=True)
    norm = norm.ffill().bfill()
    s = s - norm
    return np.exp(z - s) if positive else z - s


# Regression machinery --------------------------------------------------------------------------------------------------
def dummies(codes: pd.Series) -> np.ndarray:
    """Indicator matrix, first level dropped."""
    cat = pd.Categorical(codes)
    m = np.zeros((len(codes), len(cat.categories)))
    m[np.arange(len(codes)), cat.codes] = 1.0
    return m[:, 1:]


def residualise(W: np.ndarray, *arrays: np.ndarray) -> list[np.ndarray]:
    """Residuals of each array on W (least squares), the Frisch-Waugh step."""
    out = []
    for a in arrays:
        coef, *_ = np.linalg.lstsq(W, a, rcond=None)
        out.append(a - W @ coef)
    return out


def iv_cluster(y: np.ndarray, X: np.ndarray, Z: np.ndarray, W: np.ndarray, clusters: np.ndarray) -> dict[str, np.ndarray]:
    """Just-identified two-stage least squares of y on X (n x k) with instruments Z (n x k) and exogenous controls W,
    cluster-robust (CR1) covariance by ``clusters``. Returns the coefficients, their covariance, the first-stage
    cluster-robust F statistic of each endogenous variable and the number of observations and clusters."""
    y, X, Z = np.asarray(y, float), np.atleast_2d(np.asarray(X, float).T).T, np.atleast_2d(np.asarray(Z, float).T).T
    yr, Xr, Zr = residualise(W, y, X, Z)
    n, k = Xr.shape
    zx = Zr.T @ Xr
    beta = np.linalg.solve(zx, Zr.T @ yr)
    u = yr - Xr @ beta
    groups = pd.factorize(clusters)[0]
    G = groups.max() + 1
    meat = np.zeros((k, k))
    for g in range(G):
        s = Zr[groups == g].T @ u[groups == g]
        meat += np.outer(s, s)
    p = W.shape[1] + k
    c = G / (G - 1) * (n - 1) / max(n - p, 1)
    inv = np.linalg.inv(zx)
    cov = c * inv @ meat @ inv.T
    fstat = np.empty(k)
    for j in range(k):
        pi, pcov = ols_cluster_resid(Xr[:, j], Zr, groups, W.shape[1])
        # At horizon 0 the instrument is the regressor itself: a perfect first stage.
        fstat[j] = float(pi @ np.linalg.lstsq(pcov, pi, rcond=None)[0]) / k if np.abs(pcov).max() > 1e-12 else np.inf
    return {"beta": beta, "cov": cov, "first_stage_f": fstat, "n": np.array(n), "clusters": np.array(G)}


def ols_cluster_resid(y: np.ndarray, X: np.ndarray, groups: np.ndarray, extra: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """OLS on already residualised data with CR1 covariance (``extra`` counts the parameters partialled out)."""
    n, k = X.shape
    xtx = np.linalg.inv(X.T @ X)
    b = xtx @ X.T @ y
    u = y - X @ b
    G = groups.max() + 1
    meat = np.zeros((k, k))
    for g in range(G):
        s = X[groups == g].T @ u[groups == g]
        meat += np.outer(s, s)
    c = G / (G - 1) * (n - 1) / max(n - k - extra, 1)
    return b, c * xtx @ meat @ xtx


# Local projections -----------------------------------------------------------------------------------------------------
def cumulate(frame: pd.DataFrame, col: str, h: int, base: str = "gdp") -> pd.Series:
    """Sum over j = 0..h of (X[t+j] - X[t-1]) / Y[t-1], within each country, in % of the previous quarter's GDP."""
    out = pd.Series(0.0, index=frame.index)
    by = frame.groupby("geo")[col]
    lag = by.shift(1)
    yl = frame.groupby("geo")[base].shift(1)
    for j in range(h + 1):
        out = out + (by.shift(-j) - lag)
    return 100 * out / yl


def change(frame: pd.DataFrame, col: str, lag: int = 0, base: str = "gdp") -> pd.Series:
    """(X[t-lag] - X[t-lag-1]) / Y[t-1], in %."""
    by = frame.groupby("geo")[col]
    yl = frame.groupby("geo")[base].shift(1)
    return 100 * (by.shift(lag) - by.shift(lag + 1)) / yl


def ratio(frame: pd.DataFrame, col: str, lag: int = 1, base: str = "gdp") -> pd.Series:
    """X[t-lag] / Y[t-lag], in %."""
    by = frame.groupby("geo")
    return 100 * by[col].shift(lag) / by[base].shift(lag)


def controls(frame: pd.DataFrame, cols: list[str], lags: int = 4) -> pd.DataFrame:
    """Lagged changes of every variable (1..lags quarters) and the lagged ratio to GDP of every variable but GDP."""
    c = {}
    for col in cols:
        for lag in range(1, lags + 1):
            c[f"d_{col}_{lag}"] = change(frame, col, lag)
        if col != "gdp":
            c[f"r_{col}"] = ratio(frame, col)
    return pd.DataFrame(c, index=frame.index)


def projection(
    frame: pd.DataFrame, outcome: str, lines: list[str], h: int, ctrl: pd.DataFrame, keep: pd.Series, time_fe: bool = True
) -> dict[str, np.ndarray]:
    """Cumulative multiplier at horizon h (Ramey and Zubairy 2018): the cumulative change of ``outcome`` regressed on the
    cumulative change of each line, each instrumented by the line's change in the first quarter, with lagged controls,
    country and quarter fixed effects, clustered by country."""
    y = cumulate(frame, outcome, h)
    X = pd.concat([cumulate(frame, c, h) for c in lines], axis=1)
    Z = pd.concat([change(frame, c, 0) for c in lines], axis=1)
    ok = keep & y.notna() & X.notna().all(axis=1) & Z.notna().all(axis=1) & ctrl.notna().all(axis=1)
    f = frame[ok]
    parts = [np.ones((ok.sum(), 1)), ctrl[ok].to_numpy(), dummies(f["geo"])]
    if time_fe:
        parts.append(dummies(f["quarter"].astype(str)))
    W = np.hstack(parts)
    return iv_cluster(y[ok].to_numpy(), X[ok].to_numpy(), Z[ok].to_numpy(), W, f["geo"].to_numpy())


# Thresholds --------------------------------------------------------------------------------------------------------------
def debt_ratio_threshold(revenue: float, debt: float) -> float:
    """Multiplier above which a cut raises the debt ratio in its first years: 1 / (tau + b), both as shares of GDP
    (Eyraud and Weber 2013). A cut of g lowers debt by g(1 - tau m) and GDP by m g, so the ratio moves by
    g [m (tau + b) - 1]."""
    return 1.0 / (revenue / 100 + debt / 100)


def debt_ratio_change(m: float, revenue: float, debt: float, cut: float = 1.0) -> float:
    """First-order change in the debt ratio (points of GDP) from a cut of ``cut`` points of GDP at multiplier m."""
    return cut * (m * (revenue / 100 + debt / 100) - 1)


# Wild cluster bootstrap (OLS) --------------------------------------------------------------------------------------------
def wild_cluster_p(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, col: int, draws: int = 9999, seed: int = 20120101) -> float:
    """Two-sided p-value for OLS coefficient ``col`` by a wild cluster bootstrap (Rademacher weights, null imposed),
    comparing cluster-robust t statistics. With 26 clusters the sandwich formula alone is too optimistic."""
    groups = pd.factorize(clusters)[0]

    def tstat(yy: np.ndarray) -> float:
        b, cov = ols_cluster_resid(yy, X, groups)
        return float(b[col] / np.sqrt(cov[col, col]))

    t_obs = tstat(y)
    Xr = np.delete(X, col, axis=1)
    fitted = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    resid = y - fitted
    rng = np.random.default_rng(seed)
    G = groups.max() + 1
    exceed = 0
    for _ in range(draws):
        w = rng.choice([-1.0, 1.0], size=G)[groups]
        exceed += abs(tstat(fitted + resid * w)) >= abs(t_obs) - 1e-12
    return (exceed + 1) / (draws + 1)
