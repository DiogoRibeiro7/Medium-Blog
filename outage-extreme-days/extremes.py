"""Tail methods for outage data: the IEEE 1366 major-event-day rule, peaks over threshold and the Hill estimator.

All functions take plain arrays and return plain numbers or small dataclasses, so that the tests can check them on
simulated data with known answers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

BETA_MULTIPLIER = 2.5  # IEEE 1366: a major event day has a daily SAIDI above exp(alpha + 2.5 beta)
HISTORY_YEARS = 5  # IEEE 1366: alpha and beta come from the five years before the reporting year


@dataclass(frozen=True)
class Threshold:
    alpha: float
    beta: float
    value: float
    days: int


def ieee_threshold(daily: np.ndarray, k: float = BETA_MULTIPLIER) -> Threshold:
    """T_MED = exp(alpha + k beta), alpha and beta the mean and standard deviation of log daily SAIDI.

    Days with a daily SAIDI of zero are left out, as the standard prescribes.
    """
    x = np.asarray(daily, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 2:
        return Threshold(np.nan, np.nan, np.nan, len(x))
    lx = np.log(x)
    a, b = float(lx.mean()), float(lx.std(ddof=1))
    return Threshold(a, b, float(np.exp(a + k * b)), len(x))


def major_event_days(series: pd.Series, k: float = BETA_MULTIPLIER, history: int = HISTORY_YEARS) -> pd.DataFrame:
    """Apply the rule year by year: each year's threshold comes from the daily values of the ``history`` years before.

    ``series`` is indexed by date (one value per day, zeros allowed). Returns one row per day of the years that have
    a full history, with the threshold of the year and a flag.
    """
    s = series.sort_index()
    years = sorted(set(s.index.year))
    rows = []
    for y in years:
        past = s[(s.index.year >= y - history) & (s.index.year < y)]
        if len(set(past.index.year)) < history:
            continue
        th = ieee_threshold(past.to_numpy(), k)
        cur = s[s.index.year == y]
        rows.append(
            pd.DataFrame(
                {"value": cur.to_numpy(), "threshold": th.value, "med": cur.to_numpy() > th.value}, index=cur.index
            )
        )
    return pd.concat(rows) if rows else pd.DataFrame(columns=["value", "threshold", "med"])


def lognormal_exceedance(k: float = BETA_MULTIPLIER) -> float:
    """Share of days above exp(alpha + k beta) if daily SAIDI were exactly log-normal."""
    return float(stats.norm.sf(k))


@dataclass(frozen=True)
class GPDFit:
    threshold: float
    n: int
    exceedances: int
    xi: float
    sigma: float
    xi_se: float
    sigma_se: float

    def survival(self, x: float) -> float:
        """P(X > x) for x above the threshold, from the share of exceedances and the fitted tail."""
        rate = self.exceedances / self.n
        return rate * float(stats.genpareto.sf(x - self.threshold, self.xi, scale=self.sigma))

    def return_level(self, per_period: float, periods: float) -> float:
        """The level exceeded on average once in ``periods`` periods of ``per_period`` observations."""
        rate = self.exceedances / self.n
        m = per_period * periods
        if abs(self.xi) < 1e-9:
            return self.threshold + self.sigma * np.log(m * rate)
        return self.threshold + self.sigma / self.xi * ((m * rate) ** self.xi - 1)


def _gpd_nll(params: np.ndarray, y: np.ndarray) -> float:
    xi, log_sigma = params
    sigma = np.exp(log_sigma)
    if abs(xi) < 1e-8:
        return len(y) * log_sigma + y.sum() / sigma
    z = 1 + xi * y / sigma
    if np.any(z <= 0):
        return np.inf
    return len(y) * log_sigma + (1 + 1 / xi) * np.log(z).sum()


def fit_gpd(x: np.ndarray, threshold: float) -> GPDFit:
    """Maximum-likelihood generalised Pareto fit to the excesses over ``threshold``, with standard errors from the
    observed information (numerical Hessian, delta method for sigma)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    y = x[x > threshold] - threshold
    start = np.array([0.1, np.log(y.mean())])
    res = optimize.minimize(
        _gpd_nll, start, args=(y,), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000}
    )
    xi, log_sigma = res.x
    h = _hessian(lambda p: _gpd_nll(p, y), res.x)
    try:
        cov = np.linalg.inv(h)
        xi_se = float(np.sqrt(cov[0, 0]))
        sigma_se = float(np.exp(log_sigma) * np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        xi_se = sigma_se = np.nan
    return GPDFit(float(threshold), len(x), len(y), float(xi), float(np.exp(log_sigma)), xi_se, sigma_se)


def _hessian(f, p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    k = len(p)
    h = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * eps, np.eye(k)[j] * eps
            h[i, j] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * eps * eps)
    return h


def hill(x: np.ndarray, k: int) -> float:
    """Hill estimate of the tail index (1 / xi) from the k largest observations."""
    s = np.sort(np.asarray(x, float)[np.asarray(x) > 0])[::-1]
    top = s[: k + 1]
    return float(1 / np.mean(np.log(top[:k] / top[k])))


def mean_excess(x: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return np.array([np.mean(x[x > u] - u) if np.sum(x > u) > 0 else np.nan for u in thresholds])
