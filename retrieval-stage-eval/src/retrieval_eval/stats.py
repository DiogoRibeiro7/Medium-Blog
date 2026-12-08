"""Paired comparisons over queries.

Two retrievers evaluated on the same queries give paired scores. The difference of their means is
estimated with a percentile bootstrap that resamples queries, which treats the query set as a sample
from the questions a system will be asked. The minimum detectable difference is the effect a two-sided
test at 5% would find with 80% power, (1.96 + 0.84) times the standard error of the paired mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Paired:
    n: int
    mean_a: float
    mean_b: float
    diff: float
    lo: float
    hi: float
    p_two_sided: float
    sd_diff: float
    mdd: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int, seed: int) -> Paired:
    """Mean of ``a - b`` with a 95% percentile interval and a bootstrap two-sided p-value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("need two paired 1-D arrays of the same length (at least 2)")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(resamples, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    centred = means - d.mean()
    p = float(np.mean(np.abs(centred) >= abs(d.mean())))
    sd = float(d.std(ddof=1))
    return Paired(
        n=int(d.size),
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=float(d.mean()),
        lo=float(lo),
        hi=float(hi),
        p_two_sided=p,
        sd_diff=sd,
        mdd=float((1.96 + 0.84) * sd / np.sqrt(d.size)),
    )


def miss_overlap(hit_a: np.ndarray, hit_b: np.ndarray) -> dict[str, int]:
    """Counts of queries both find, only one finds, and neither finds (hit at the cut-off)."""
    a = np.asarray(hit_a) > 0
    b = np.asarray(hit_b) > 0
    return {
        "both": int(np.sum(a & b)),
        "only_a": int(np.sum(a & ~b)),
        "only_b": int(np.sum(~a & b)),
        "neither": int(np.sum(~a & ~b)),
    }
