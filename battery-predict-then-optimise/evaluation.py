"""What a forecast is worth to the battery, and how sure we can be about the differences.

- accuracy: mean absolute and root mean squared error, and the mean rank correlation across the 24 hours of a day
  (does the forecast order the hours correctly?);
- money: the profit of the schedule chosen with the forecast and paid at the cleared prices, as a share of the
  profit of perfect foresight (the capture ratio);
- uncertainty: a bootstrap that resamples whole calendar weeks, so that runs of hot or windless days stay together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from battery import Battery, profit, schedule

H = 24


@dataclass
class Score:
    mae: float
    rmse: float
    rank_corr: float
    capture: float
    profit_per_year: float  # per MW
    daily_profit: np.ndarray
    daily_mae: np.ndarray
    sched: np.ndarray


def day_rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation across the 24 hours of each day (0 for a day on which either is flat)."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    return np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1.0), 0.0)


def score(forecast: np.ndarray, truth: np.ndarray, best: np.ndarray, battery: Battery) -> Score:
    sched = schedule(forecast, battery)
    daily = profit(truth, sched)
    err = forecast - truth
    years = len(truth) / 365.25
    return Score(
        mae=float(np.abs(err).mean()),
        rmse=float(np.sqrt((err**2).mean())),
        rank_corr=float(day_rank_corr(forecast, truth).mean()),
        capture=float(daily.sum() / best.sum()),
        profit_per_year=float(daily.sum() / years),
        daily_profit=daily,
        daily_mae=np.abs(err).mean(axis=1),
        sched=sched,
    )


def week_blocks(dates: pd.DatetimeIndex) -> np.ndarray:
    """Calendar-week label of each day."""
    return pd.factorize(dates.to_period("W-SUN"))[0]


def bootstrap_capture_diff(
    a: np.ndarray, b: np.ndarray, best: np.ndarray, dates: pd.DatetimeIndex, reps: int = 2000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Difference in capture ratio (a minus b, in points of perfect-foresight profit), with a 95% interval and the
    share of replicates in which a does not beat b, resampling calendar weeks with replacement."""
    blocks = week_blocks(dates)
    nb = blocks.max() + 1
    da = np.bincount(blocks, weights=a, minlength=nb)
    db = np.bincount(blocks, weights=b, minlength=nb)
    dp = np.bincount(blocks, weights=best, minlength=nb)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, nb, size=(reps, nb))
    stat = (da[draw].sum(axis=1) - db[draw].sum(axis=1)) / dp[draw].sum(axis=1)
    point = (a.sum() - b.sum()) / best.sum()
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return float(point), float(lo), float(hi), float((stat <= 0).mean())


def concentration(daily: np.ndarray, shares: tuple[float, ...] = (0.01, 0.05, 0.10)) -> dict[float, float]:
    """Share of the total earned on the best ``share`` of days."""
    s = np.sort(daily)[::-1]
    return {q: float(s[: int(round(q * len(s)))].sum() / s.sum()) for q in shares}


def lorenz(daily: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative share of the total against the share of days, best days first."""
    s = np.sort(daily)[::-1]
    return np.arange(1, len(s) + 1) / len(s), np.cumsum(s) / s.sum()


def level_and_shape(forecast: np.ndarray, truth: np.ndarray, best: np.ndarray, battery: Battery) -> dict[str, float]:
    """Capture when the forecast's daily level is replaced by the true one, and when its shape is.

    ``true level``: the forecast moved up or down so its daily mean is the cleared mean (the shape is the forecast's);
    ``true shape``: the cleared prices moved so their daily mean is the forecast's mean (the level is the forecast's).
    """
    fm, tm = forecast.mean(axis=1, keepdims=True), truth.mean(axis=1, keepdims=True)
    out = {}
    for name, f in (("forecast", forecast), ("true level", forecast - fm + tm), ("true shape", truth - tm + fm)):
        out[name] = float(profit(truth, schedule(f, battery)).sum() / best.sum())
    return out
