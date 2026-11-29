"""Robust summary statistics, small enough to read in one sitting.

The package exists to give the CI comparison something real to lint, test,
build and publish. The functions are still correct and tested.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

__all__ = ["bootstrap_ci", "mad", "median", "summary", "winsorized_mean"]
__version__ = "0.1.0"


def _clean(values: Sequence[float]) -> list[float]:
    data = [float(v) for v in values]
    if not data:
        raise ValueError("need at least one value")
    if any(math.isnan(v) for v in data):
        raise ValueError("NaN values are not allowed")
    return data


def median(values: Sequence[float]) -> float:
    """Median of a non-empty sequence."""
    data = sorted(_clean(values))
    n = len(data)
    mid = n // 2
    return data[mid] if n % 2 else (data[mid - 1] + data[mid]) / 2.0


def mad(values: Sequence[float], scale: float = 1.4826) -> float:
    """Median absolute deviation, scaled to estimate the standard deviation under normality."""
    data = _clean(values)
    m = median(data)
    return scale * median([abs(v - m) for v in data])


def winsorized_mean(values: Sequence[float], proportion: float = 0.1) -> float:
    """Mean after clamping the lowest and highest `proportion` of values."""
    if not 0.0 <= proportion < 0.5:
        raise ValueError("proportion must be in [0, 0.5)")
    data = sorted(_clean(values))
    k = math.floor(proportion * len(data))
    if k:
        low, high = data[k], data[-k - 1]
        data = [min(max(v, low), high) for v in data]
    return sum(data) / len(data)


def bootstrap_ci(
    values: Sequence[float],
    stat=median,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for `stat`, reproducible through `seed`."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    data = _clean(values)
    rng = random.Random(seed)
    n = len(data)
    draws = sorted(stat([data[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    alpha = (1.0 - level) / 2.0
    lo = draws[math.floor(alpha * (resamples - 1))]
    hi = draws[math.ceil((1.0 - alpha) * (resamples - 1))]
    return lo, hi


def summary(values: Sequence[float]) -> dict[str, float]:
    """Median, MAD and 10% winsorized mean in one dictionary."""
    return {
        "n": float(len(_clean(values))),
        "median": median(values),
        "mad": mad(values),
        "winsorized_mean": winsorized_mean(values),
    }
