"""Conditional reconstruction of three-condition complete-pair contrasts.

Inputs are marginal moments of participant-level condition summaries from
the same complete cases. The three within-person correlations must be
provided explicitly. This is not a period-adjusted crossover estimator.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from numbers import Real

Triple = tuple[float, float, float]
Pair = tuple[float, float]
Matrix2 = tuple[Pair, Pair]
TOL = 1e-12


def _finite(value: float, name: str) -> float:
    """Check numeric inputs; reject Boolean and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _correlation(value: float, name: str) -> float:
    """Validate a correlation without clipping invalid input."""
    result = _finite(value, name)
    if not -1.0 <= result <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1]")
    return result


def _triple(values: Triple, name: str) -> Triple:
    """Require three finite, explicitly supplied condition values."""
    if not isinstance(values, tuple) or len(values) != 3:
        raise TypeError(f"{name} must be a tuple of three real numbers")
    return (
        _finite(values[0], name),
        _finite(values[1], name),
        _finite(values[2], name),
    )


def remaining_correlation_bounds(r01: float, r02: float) -> Pair:
    """Sharp feasible bounds for r12 given r01 and r02.

    A real symmetric 3x3 correlation matrix is positive semidefinite
    exactly when its pairwise correlations are admissible and its
    determinant is nonnegative. Completing the square gives these bounds.
    Singular matrices are allowed.
    """
    a = _correlation(r01, "r01")
    b = _correlation(r02, "r02")
    centre = a * b
    radius = math.sqrt((1.0 - a * a) * (1.0 - b * b))
    return max(-1.0, centre - radius), min(1.0, centre + radius)


def paired_se_bounds(sd0: float, sd1: float, n: int) -> Pair:
    """Sharp raw-scale mean-difference SE bounds if only marginal SDs are known.

    These are identification bounds, not a confidence interval. They assume
    that both SDs describe exactly the same n complete pairs.
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an integer >= 2")
    a = _finite(sd0, "sd0")
    b = _finite(sd1, "sd1")
    if min(a, b) < 0:
        raise ValueError("standard deviations must be nonnegative")
    return abs(a - b) / math.sqrt(n), (a + b) / math.sqrt(n)


@dataclass(frozen=True)
class ContrastMoments:
    """Raw mean differences and covariance of their sample means."""

    n: int
    differences: Pair
    covariance: Matrix2
    assumed_correlations: Triple

    @property
    def standard_errors(self) -> Pair:
        """Marginal standard errors, conditional on the supplied correlations."""
        return math.sqrt(self.covariance[0][0]), math.sqrt(self.covariance[1][1])


@dataclass(frozen=True)
class ThreeConditionMoments:
    """Marginal moments in fixed order: target, comparator A, comparator B.

    n is the common number of participants with all three condition
    summaries, not the number enrolled or the number of observations.
    Require n >= 4 so any feasible 3x3 sample covariance has enough
    centred-data degrees of freedom; smaller samples have rank constraints.
    SDs are marginal sample SDs, not standard errors of group means.
    """

    n: int
    means: Triple
    sds: Triple

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n < 4:
            raise ValueError("three-condition reconstruction requires integer n >= 4")
        means = _triple(self.means, "means")
        sds = _triple(self.sds, "sds")
        if min(sds) <= 0.0:
            raise ValueError("all three marginal SDs must be positive")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "sds", sds)

    def contrasts(self, correlations: Triple) -> ContrastMoments:
        """Return target-minus-A and target-minus-B jointly.

        correlations = (r01, r02, r12). For B = [[1,-1,0],[1,0,-1]],
        the covariance of the sample-mean contrasts is B Sigma B.T / n.
        Correlations describe within-participant condition summaries,
        not correlations among endpoints or repeated weekly observations.
        """
        raw = _triple(correlations, "correlations")
        a = _correlation(raw[0], "r01")
        b = _correlation(raw[1], "r02")
        c = _correlation(raw[2], "r12")
        lo, hi = remaining_correlation_bounds(a, b)
        if c < lo - TOL or c > hi + TOL:
            raise ValueError("correlation matrix is not positive semidefinite")

        s0, s1, s2 = self.sds
        # Stable form of Var(X-Y) avoids cancellation at r=1.
        v01 = ((s0 - s1) ** 2 + 2.0 * s0 * s1 * (1.0 - a)) / self.n
        v02 = ((s0 - s2) ** 2 + 2.0 * s0 * s2 * (1.0 - b)) / self.n
        # The two differences share the same target-condition observations.
        cross = math.fsum((s0 * s0, -a * s0 * s1, -b * s0 * s2, c * s1 * s2))
        cross /= self.n
        m0, m1, m2 = self.means
        return ContrastMoments(
            n=self.n,
            differences=(m0 - m1, m0 - m2),
            covariance=((v01, cross), (cross, v02)),
            assumed_correlations=(a, b, c),
        )

    def sensitivity(self, grid: Iterable[float]) -> list[ContrastMoments]:
        """Enumerate jointly feasible correlation triples on a supplied grid.

        This assigns no probabilities to scenarios. Invalid marginal
        correlations raise; jointly impossible combinations are excluded.
        """
        values = tuple(dict.fromkeys(_correlation(r, "grid value") for r in grid))
        if not values:
            raise ValueError("correlation grid must not be empty")
        results: list[ContrastMoments] = []
        for a, b, c in product(values, repeat=3):
            lo, hi = remaining_correlation_bounds(a, b)
            if lo - TOL <= c <= hi + TOL:
                results.append(self.contrasts((a, b, c)))
        return results
