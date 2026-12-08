"""Methods: Kaplan-Meier with a log-rank test, Aalen-Johansen cumulative incidence for competing risks,
Fisher's exact test, the Mantel-Haenszel odds ratio and a bootstrap that resamples whole categories.

Times are in whole years. At a tied time, events are counted before censorings, and an event in the
year of entry has time 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd


def kaplan_meier(times: np.ndarray, observed: np.ndarray) -> pd.DataFrame:
    """Kaplan-Meier survival curve with Greenwood standard errors and log-log 95% limits."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(observed, dtype=bool)
    if t.shape != e.shape or t.size == 0:
        raise ValueError("times and observed must be non-empty and of equal length")
    surv, var_sum, rows = 1.0, 0.0, []
    for u in np.unique(t[e]):
        n = int(np.sum(t >= u))
        d = int(np.sum((t == u) & e))
        surv *= 1 - d / n
        if n > d:
            var_sum += d / (n * (n - d))
        se = surv * math.sqrt(var_sum)
        if 0 < surv < 1 and n > d:
            half = 1.96 * math.sqrt(var_sum) / abs(math.log(surv))
            lo, hi = surv ** math.exp(half), surv ** math.exp(-half)
        else:
            lo, hi = (0.0, 0.0) if surv == 0 else (np.nan, np.nan)
        rows.append({"time": u, "at_risk": n, "events": d, "survival": surv, "se": se, "lower": lo, "upper": hi})
    return pd.DataFrame(rows, columns=["time", "at_risk", "events", "survival", "se", "lower", "upper"])


def km_survival_at(km: pd.DataFrame, time: float) -> float:
    """Kaplan-Meier survival at ``time`` (a step function, 1 before the first event)."""
    before = km[km["time"] <= time]
    return 1.0 if before.empty else float(before["survival"].iloc[-1])


def km_median(km: pd.DataFrame) -> float:
    """First time the survival curve is at or below one half; NaN if it never gets there."""
    hit = km[km["survival"] <= 0.5]
    return float(hit["time"].iloc[0]) if not hit.empty else float("nan")


def chi2_1_sf(x: float) -> float:
    """Upper tail of the chi-squared distribution with one degree of freedom."""
    return math.erfc(math.sqrt(max(x, 0.0) / 2))


def logrank(times: np.ndarray, observed: np.ndarray, group: np.ndarray) -> dict[str, float]:
    """Two-group log-rank test: observed and expected events in group 1, the chi-squared statistic and p-value."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(observed, dtype=bool)
    g = np.asarray(group, dtype=bool)
    o1 = ex1 = var = 0.0
    for u in np.unique(t[e]):
        at = t >= u
        n, n1 = int(at.sum()), int((at & g).sum())
        d = int(((t == u) & e).sum())
        d1 = int(((t == u) & e & g).sum())
        o1 += d1
        ex1 += d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = (o1 - ex1) ** 2 / var if var > 0 else float("nan")
    return {"observed_1": o1, "expected_1": ex1, "chi2": stat, "p": chi2_1_sf(stat) if var > 0 else float("nan")}


def aalen_johansen(times: np.ndarray, causes: np.ndarray) -> pd.DataFrame:
    """Cumulative incidence of cause 1 and cause 2 (cause 0 is censoring) at each distinct event time.

    CIF_k(t) = sum over event times s <= t of S(s-) * d_k(s) / n(s), where S is the Kaplan-Meier
    survival from any cause. Without censoring it equals the share of units with cause k by t.
    """
    t = np.asarray(times, dtype=float)
    c = np.asarray(causes, dtype=int)
    if t.shape != c.shape or t.size == 0:
        raise ValueError("times and causes must be non-empty and of equal length")
    if not set(np.unique(c)) <= {0, 1, 2}:
        raise ValueError("causes must be 0 (censored), 1 or 2")
    s_prev, f1, f2, rows = 1.0, 0.0, 0.0, []
    for u in np.unique(t[c > 0]):
        n = int(np.sum(t >= u))
        d1 = int(np.sum((t == u) & (c == 1)))
        d2 = int(np.sum((t == u) & (c == 2)))
        f1 += s_prev * d1 / n
        f2 += s_prev * d2 / n
        s_prev *= 1 - (d1 + d2) / n
        rows.append({"time": u, "at_risk": n, "cause_1": d1, "cause_2": d2, "cif_1": f1, "cif_2": f2, "event_free": s_prev})
    return pd.DataFrame(rows, columns=["time", "at_risk", "cause_1", "cause_2", "cif_1", "cif_2", "event_free"])


def cif_at(curve: pd.DataFrame, time: float, column: str = "cif_1") -> float:
    """Cumulative incidence at ``time`` (0 before the first event)."""
    before = curve[curve["time"] <= time]
    return 0.0 if before.empty else float(before[column].iloc[-1])


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for the table [[a, b], [c, d]]: the sum of the probabilities of all
    tables with the same margins that are no more likely than the one observed."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    lo, hi = max(0, c1 - r2), min(r1, c1)
    denom = math.comb(n, c1)

    def prob(x: int) -> float:
        return math.comb(r1, x) * math.comb(r2, c1 - x) / denom

    p_obs = prob(a)
    return float(min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-7))))


def mantel_haenszel_or(tables: list[tuple[int, int, int, int]]) -> float:
    """Mantel-Haenszel common odds ratio over strata; each table is (a, b, c, d) for [[a, b], [c, d]]."""
    num = den = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n == 0:
            continue
        num += a * d / n
        den += b * c / n
    return num / den if den > 0 else float("inf") if num > 0 else float("nan")


def bootstrap_clusters(
    df: pd.DataFrame,
    cluster: str,
    stat: Callable[[pd.DataFrame], float],
    reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Statistic on ``reps`` resamples that draw whole clusters (categories) with replacement.

    A replicate where the statistic cannot be computed (for example a group with no units) returns NaN.
    """
    ids = df[cluster].unique()
    groups = {k: g for k, g in df.groupby(cluster, sort=False)}
    out = np.empty(reps)
    for i in range(reps):
        pick = rng.choice(ids, size=len(ids), replace=True)
        sample = pd.concat([groups[k] for k in pick], ignore_index=True)
        try:
            out[i] = stat(sample)
        except (ValueError, ZeroDivisionError):
            out[i] = np.nan
    return out


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float, int]:
    """Percentile interval of the finite replicates and how many replicates were finite."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan"), float("nan"), 0
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a)), int(v.size)
