"""Estimators used by analysis.py: turning points, local projections with asymmetric shocks, a
moving-block bootstrap over years, and a distributed-lag asymmetry test with Newey-West errors.

Notation. For country i and year t, du = u_t - u_{t-1}; du_plus = max(du, 0) and
du_minus = min(du, 0). A local projection of variable x at horizon h is

    x_{i,t+h} - x_{i,t-1} = a_i + b_plus(h) du_plus_{i,t} + b_minus(h) du_minus_{i,t}
                            + sum_{l=1..L} [c_l du_{i,t-l} + d_l dx_{i,t-l}] + e

estimated by least squares within countries (country fixed effects). The response to a one-point
rise is b_plus(h); the response to a one-point fall is -b_minus(h). If the effect is symmetric,
the response to a fall is the mirror image of the response to a rise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- turning points
def zigzag(x: pd.Series, threshold: float) -> list[tuple[int, str]]:
    """Alternating troughs ('T') and peaks ('P') of x, each move between them at least `threshold`.

    The first point is the start of the series, labelled by the direction of the first qualifying
    move; the last point is the last extreme reached (labelled as a peak if the series was rising).
    """
    x = x.dropna()
    t, v = list(x.index), x.to_numpy(dtype=float)
    hi = lo = 0  # running extremes since the last confirmed turning point
    points: list[tuple[int, str]] = []
    direction = 0
    for i in range(1, len(v)):
        if direction == 0:
            if v[i] > v[hi]:
                hi = i
            if v[i] < v[lo]:
                lo = i
            if v[hi] - v[lo] >= threshold:
                if hi > lo:  # the first qualifying move is upward: it starts at a trough
                    points.append((t[lo], "T"))
                    direction = 1
                else:
                    points.append((t[hi], "P"))
                    direction = -1
        elif direction == 1:
            if v[i] > v[hi]:
                hi = i
            elif v[hi] - v[i] >= threshold:
                points.append((t[hi], "P"))
                direction, lo = -1, i
        else:
            if v[i] < v[lo]:
                lo = i
            elif v[i] - v[lo] >= threshold:
                points.append((t[lo], "T"))
                direction, hi = 1, i
    if direction == 1:
        points.append((t[hi], "P"))
    elif direction == -1:
        points.append((t[lo], "T"))
    return points


def phase_labels(x: pd.Series, threshold: float) -> tuple[pd.Series, list[tuple[int, str]]]:
    """'up' or 'down' for each year whose change from the year before lies in an upswing (trough to
    peak) or a downswing (peak to trough); years before the first turning point stay missing."""
    points = zigzag(x, threshold)
    labels = pd.Series(np.nan, index=x.index, dtype=object)
    for (a, kind_a), (b, _) in zip(points[:-1], points[1:], strict=True):
        labels.loc[a + 1 : b] = "up" if kind_a == "T" else "down"
    return labels, points


# --------------------------------------------------------------------------- fixed effects
def within_ols(groups: np.ndarray, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted least squares with one fixed effect per group (frequency weights w >= 0)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    Xd, yd = X.astype(float).copy(), y.astype(float).copy()
    for g in np.unique(groups):
        m = groups == g
        sw = w[m].sum()
        if sw > 0:
            Xd[m] -= (w[m, None] * X[m]).sum(axis=0) / sw
            yd[m] -= (w[m] * y[m]).sum() / sw
    r = np.sqrt(w)
    return np.linalg.lstsq(Xd * r[:, None], yd * r, rcond=None)[0]


def demean_by(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    for k in np.unique(keys):
        m = keys == k
        out[m] -= out[m].mean(axis=0)
    return out


# --------------------------------------------------------------------------- local projections
@dataclass
class LPDesign:
    """One regression of a local projection: country codes, shock years, regressors, outcome."""

    c: np.ndarray
    t: np.ndarray
    X: np.ndarray
    y: np.ndarray
    columns: list[str]


def lp_design(
    panel: pd.DataFrame,
    var: str,
    h: int,
    lags: int = 2,
    start: int = 1973,
    end: int = 2019,
    controls: tuple[str, ...] = (),
    require: tuple[str, ...] = (),
) -> LPDesign:
    """Regression data for horizon h. `var` is a level column of `panel` (indexed by c, t); its own
    lagged changes are controls unless var is 'u'. `controls` are extra columns entered with lags
    0..lags; `require` columns must be non-missing (to hold a sample fixed across specifications)."""
    d = panel.reset_index()
    grp = d.groupby("c")
    d["du_plus"] = d.du.clip(lower=0)
    d["du_minus"] = d.du.clip(upper=0)
    lhs = grp[var].shift(-h) - grp[var].shift(1)
    cols = ["du_plus", "du_minus"]
    dx = grp[var].diff() if var != "u" else d.du
    if var == "u":  # u's own change is du; keep the change within one source (German splice)
        lhs = grp["du"].transform(lambda s: s.rolling(h + 1).sum().shift(-h))
    for lag in range(1, lags + 1):
        d[f"du_l{lag}"] = grp.du.shift(lag)
        cols.append(f"du_l{lag}")
        if var != "u":
            d[f"dx_l{lag}"] = dx.groupby(d.c).shift(lag)
            cols.append(f"dx_l{lag}")
    for ctl in controls:
        dc = grp[ctl].diff()
        for lag in range(0, lags + 1):
            d[f"{ctl}_l{lag}"] = dc.groupby(d.c).shift(lag)
            cols.append(f"{ctl}_l{lag}")
    need = cols.copy()
    for r in require:
        dr = grp[r].diff()
        for lag in range(0, lags + 1):
            d[f"req_{r}_l{lag}"] = dr.groupby(d.c).shift(lag)
            need.append(f"req_{r}_l{lag}")
    d["lhs"] = lhs
    keep = (d.t >= start) & (d.t + h <= end)
    d = d[keep].dropna(subset=need + ["lhs"])
    return LPDesign(d.c.to_numpy(), d.t.to_numpy(), d[cols].to_numpy(float), d.lhs.to_numpy(float), cols)


def lp_responses(design: LPDesign, w_year: np.ndarray | None = None, year0: int = 0, year_fe: bool = False) -> tuple[float, float]:
    """(response to a one-point rise, response to a one-point fall) for one horizon."""
    if year_fe:
        X, y = demean_by(design.X, design.t), demean_by(design.y, design.t)
    else:
        X, y = design.X, design.y
    w = None if w_year is None else w_year[design.t - year0]
    b = within_ols(design.c, X, y, w)
    return float(b[0]), float(-b[1])


def block_weights(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """How many times each of n consecutive years is drawn by a moving-block bootstrap."""
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, nblocks)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return np.bincount(idx, minlength=n).astype(float)


def cluster_weights(groups: list[str], rng: np.random.Generator) -> dict[str, float]:
    """How many times each country is drawn when countries are resampled with replacement."""
    draw = rng.integers(0, len(groups), len(groups))
    counts = np.bincount(draw, minlength=len(groups))
    return {g: float(k) for g, k in zip(groups, counts, strict=True)}


# --------------------------------------------------------------------------- distributed lags
def newey_west(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett kernel) covariance of OLS coefficients."""
    xtx_inv = np.linalg.inv(X.T @ X)
    xe = X * e[:, None]
    S = xe.T @ xe
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        G = xe[lag:].T @ xe[:-lag]
        S += weight * (G + G.T)
    return xtx_inv @ S @ xtx_inv


@dataclass
class DLResult:
    n: int
    rise: float
    se_rise: float
    fall: float
    se_fall: float
    p_symmetry: float


def dl_asymmetry(dx: pd.Series, du: pd.Series, k: int = 4, nw_lags: int = 4, first: int | None = None) -> DLResult:
    """dx_t = a + sum_{l=0..k} (bp_l du_plus_{t-l} + bm_l du_minus_{t-l}) + e for one country.

    rise = sum bp_l: change in x k years after unemployment steps up by one point and stays there;
    fall = -sum bm_l: the same after a lasting one-point step down. Symmetry: rise = -fall.
    """
    X = pd.DataFrame({"const": 1.0}, index=dx.index)
    for lag in range(k + 1):
        X[f"p{lag}"] = du.clip(lower=0).shift(lag)
        X[f"m{lag}"] = du.clip(upper=0).shift(lag)
    d = pd.concat([dx.rename("dx"), X], axis=1).dropna()
    if first is not None:
        d = d.loc[first:]
    y, Xv = d.dx.to_numpy(float), d.drop(columns="dx").to_numpy(float)
    b = np.linalg.lstsq(Xv, y, rcond=None)[0]
    V = newey_west(Xv, y - Xv @ b, nw_lags)
    names = list(d.columns[1:])
    rp = np.array([1.0 if n.startswith("p") else 0.0 for n in names])
    rm = np.array([1.0 if n.startswith("m") else 0.0 for n in names])
    diff = rp - rm
    z = (diff @ b) / np.sqrt(diff @ V @ diff)
    return DLResult(
        n=len(y),
        rise=float(rp @ b),
        se_rise=float(np.sqrt(rp @ V @ rp)),
        fall=float(-(rm @ b)),
        se_fall=float(np.sqrt(rm @ V @ rm)),
        p_symmetry=float(2 * stats.norm.sf(abs(z))),
    )
