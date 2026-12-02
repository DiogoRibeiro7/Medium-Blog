"""Conditional marginal-SD effects and dependence bounds within one cohort.

The estimand is the mean difference divided by the root mean of the two
condition variances. It is not the paired-difference standardized effect
or a reproduction of the historical bias correction. Plug-in variances
use a first-order delta method under bivariate normal complete-pair data.
No cross-endpoint covariance is identified by the primary marginal tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

Pair = tuple[float, float]
REQUIRED = {
    "report_id", "cohort_id", "construct", "endpoint_id",
    "n_complete_assumed", "mean_target", "sd_target",
    "mean_comparator", "sd_comparator", "rho_reference",
    "rho_lower", "rho_upper",
}
Z95 = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class Endpoint:
    """One endpoint and an explicitly supplied within-person r scenario.

    All marginal moments must describe the same complete pairs. The
    correlation range is a sensitivity set, not a sampling interval.
    Endpoint directions must already be harmonized within a construct.
    """

    n: int
    mean_target: float
    sd_target: float
    mean_comparator: float
    sd_comparator: float
    rho_reference: float
    rho_lower: float
    rho_upper: float

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n < 3:
            raise ValueError("n must be an integer >= 3")
        values = (
            self.mean_target, self.sd_target, self.mean_comparator,
            self.sd_comparator, self.rho_reference, self.rho_lower, self.rho_upper,
        )
        if any(isinstance(v, bool) or not math.isfinite(v) for v in values):
            raise ValueError("All moments and correlation inputs must be finite real numbers")
        if min(self.sd_target, self.sd_comparator) <= 0:
            raise ValueError("Both marginal SDs must be positive")
        if not -1 <= self.rho_lower <= self.rho_reference <= self.rho_upper <= 1:
            raise ValueError("Invalid reference correlation or sensitivity range")

    @property
    def standardizer(self) -> float:
        """Root mean of marginal variances, computed without squaring raw SDs."""
        return math.hypot(self.sd_target, self.sd_comparator) / math.sqrt(2)

    @property
    def effect(self) -> float:
        """Uncorrected standardized target-minus-comparator contrast."""
        return (self.mean_target - self.mean_comparator) / self.standardizer

    def variance(self, rho: float) -> float:
        """First-order plug-in variance, conditional on a supplied correlation.

        Let A=(s0^2+s1^2)/2. For normal paired observations, sample means
        are independent of sample covariance. The sample variance of A
        is approximated by (s0^4+s1^4+2*rho^2*s0^2*s1^2)/(2*(n-1)).
        Applying the delta method to D/sqrt(A) gives the two terms below.
        Normalize the SDs first to keep the arithmetic scale invariant.
        """
        if isinstance(rho, bool) or not math.isfinite(rho) or not -1 <= rho <= 1:
            raise ValueError("rho must be finite and in [-1, 1]")
        x = self.sd_target / self.standardizer
        y = self.sd_comparator / self.standardizer
        mean_term = ((x - y) ** 2 + 2 * x * y * (1 - rho)) / self.n
        scale_term = self.effect**2 * (
            x**4 + y**4 + 2 * rho**2 * x**2 * y**2
        ) / (8 * (self.n - 1))
        value = mean_term + scale_term
        if not math.isfinite(value) or value < 0:
            raise ArithmeticError("Non-finite or invalid delta variance")
        return value

    def variance_bounds(self) -> Pair:
        """Exact extrema of the plug-in quadratic on the declared r interval.

        These are conditional sensitivity bounds, not an exact sampling
        variance or a confidence interval for the correlation.
        """
        lo, hi = self.rho_lower, self.rho_upper
        candidates = [self.variance(lo), self.variance(hi)]
        x = self.sd_target / self.standardizer
        y = self.sd_comparator / self.standardizer
        quadratic = self.effect**2 * x**2 * y**2 / (4 * (self.n - 1))
        if quadratic > 0:
            vertex = x * y / (self.n * quadratic)
            if lo < vertex < hi:
                candidates.append(self.variance(vertex))
        return min(candidates), max(candidates)


def dependence_se_bounds(weighted_ses: Sequence[float]) -> Pair:
    """Sharp SE range over arbitrary PSD correlation matrices.

    The inputs are abs(weight_i)*marginal_SE_i. Represent correlated
    estimation errors by vectors of those lengths: the maximal norm of
    their sum is the sum of lengths, and the minimal norm is the polygon
    inequality lower bound max(0, 2*largest - sum). No independence or
    common endpoint-correlation assumption is required for these bounds.
    Actual attainable covariances under a particular joint data-generating
    process can be more restricted than the PSD-only set.
    """
    if not weighted_ses or any(
        isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in weighted_ses
    ):
        raise ValueError("Need a nonempty sequence of finite nonnegative SE lengths")
    total = math.fsum(weighted_ses)
    return max(0.0, 2 * max(weighted_ses) - total), total


def summarize_construct(endpoints: Sequence[Endpoint]) -> dict[str, Any]:
    """Equal-weight endpoint average within ONE cohort and construct.

    No pooling of cohorts or constructs occurs. The 95% normal intervals
    are approximate, conditional on plug-in variances and the covariance
    scenarios; they are not exact small-sample or simultaneous intervals.
    """
    if not endpoints:
        raise ValueError("A construct requires at least one endpoint")
    k = len(endpoints)
    estimate = math.fsum(e.effect for e in endpoints) / k
    lengths = [math.sqrt(e.variance(e.rho_reference)) / k for e in endpoints]
    lower, upper = dependence_se_bounds(lengths)
    independent = math.hypot(*lengths)
    worst_lengths = [math.sqrt(e.variance_bounds()[1]) / k for e in endpoints]
    worst = dependence_se_bounds(worst_lengths)[1]
    result = {
        "endpoint_count": k,
        "effect_equal_weight": estimate,
        "reference_independence_se": independent,
        "reference_psd_se_lower": lower,
        "reference_psd_se_upper": upper,
        "correlation_range_psd_se_upper": worst,
        "reference_independence_ci95_approx": [
            estimate - Z95 * independent, estimate + Z95 * independent,
        ],
        "reference_psd_upper_ci95_approx": [
            estimate - Z95 * upper, estimate + Z95 * upper,
        ],
        "correlation_range_psd_upper_ci95_approx": [
            estimate - Z95 * worst, estimate + Z95 * worst,
        ],
        "reference_dependence_inflation": upper / independent if independent > 0 else None,
    }
    return result


def audit_csv(payload: bytes) -> dict[str, Any]:
    """Read authorized local input and group by report/cohort/construct.

    Selection, harmonization, complete-case n and correlation provenance
    are the caller's responsibility. The module refuses duplicate endpoint
    identifiers within each cohort and rejects cohort IDs reused across
    reports (which require explicit upstream linkage). No records are
    silently dropped, no correlation is defaulted, and no data are fetched.
    """
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
    fields = reader.fieldnames or []
    if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("Missing or duplicate required CSV fields")
    groups: dict[tuple[str, str, str], list[Endpoint]] = defaultdict(list)
    endpoint_ids: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    cohort_reports: dict[str, str] = {}
    for row in reader:
        if None in row or any(not row.get(k) for k in REQUIRED):
            raise ValueError("Malformed row or missing required value")
        report, cohort, construct, endpoint = (
            row[k].strip() for k in ("report_id", "cohort_id", "construct", "endpoint_id")
        )
        if not all((report, cohort, construct, endpoint)):
            raise ValueError("Empty identifier")
        if cohort_reports.setdefault(cohort, report) != report:
            raise ValueError("Cohort reused across reports; resolve dependencies upstream")
        key = (cohort, endpoint)
        if key in seen:
            raise ValueError("Duplicate endpoint within a cohort")
        seen.add(key)
        group = (report, cohort, construct)
        groups[group].append(Endpoint(
            n=int(row["n_complete_assumed"]),
            mean_target=float(row["mean_target"]),
            sd_target=float(row["sd_target"]),
            mean_comparator=float(row["mean_comparator"]),
            sd_comparator=float(row["sd_comparator"]),
            rho_reference=float(row["rho_reference"]),
            rho_lower=float(row["rho_lower"]),
            rho_upper=float(row["rho_upper"]),
        ))
        endpoint_ids[group].append(endpoint)
    if not seen:
        raise ValueError("Empty endpoint table")
    return {
        "status": "conditional-within-cohort-construct-sensitivity-not-meta-analysis",
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "source_endpoint_count": len(seen),
        "construct_group_count": len(groups),
        "assumptions": [
            "root-mean-variance standardized uncorrected contrasts",
            "marginal moments from assumed complete pairs",
            "iid bivariate normal pairs per endpoint; first-order plug-in variance",
            "supplied correlations and ranges are scenarios, not known population values",
            "equal endpoint weights within a cohort and construct",
            "PSD-only cross-endpoint correlation bounds, no cross-cohort pooling",
            "approximate pointwise normal intervals; not equivalence or clinical inference",
        ],
        "groups": [
            {
                "report_id": report,
                "cohort_id": cohort,
                "construct": construct,
                "endpoint_ids": endpoint_ids[(report, cohort, construct)],
                **summarize_construct(endpoints),
            }
            for (report, cohort, construct), endpoints in sorted(groups.items())
        ],
    }


def main() -> None:
    """Write a new local JSON audit; do not overwrite existing evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_csv(args.source.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
