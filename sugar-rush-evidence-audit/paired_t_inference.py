"""Conditional paired-difference effect inference from a reported paired t test.

No trial data are bundled. The target parameter is population mean paired
difference divided by population SD of paired differences (delta_z), not
a marginal-SD standardized difference. Assumes iid normal paired differences
and the specified complete-pair n. The noncentral-t inversion is exact under
those assumptions for unrounded t. Rounding envelopes are sensitivity bounds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import chi2, nct, t

Interval = tuple[float, float]
MARGINS = (0.10, 0.20, 0.30, 0.50, 0.60, 0.80)
REQUIRED = {
    "endpoint_record_id",
    "n_paired_endpoint_assumed",
    "sucrose_mean",
    "aspartame_mean",
    "sucrose_sd",
    "aspartame_sd",
    "t_abs_printed",
    "p_interpretation",
}


def _decimal(value: str) -> Decimal:
    """Preserve printed precision and reject non-finite numeric fields."""
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError("Non-finite printed value")
    return result


def _half_unit(value: Decimal) -> Decimal:
    """Half a unit in the last printed decimal place."""
    return Decimal("0.5").scaleb(int(value.as_tuple().exponent))


def signed_t_bounds(
    magnitude: str, mean_target: str, mean_comparator: str
) -> Interval:
    """Bound signed t given rounded absolute t and rounded condition means.

    Do not infer the sign when the rounded mean-difference range spans zero.
    The calculation assumes conventional rounding to the final printed digit;
    endpoints of the rounding intervals are included conservatively.
    """
    statistic = _decimal(magnitude)
    target = _decimal(mean_target)
    comparator = _decimal(mean_comparator)
    if statistic < 0:
        raise ValueError("Absolute t cannot be negative")
    lo = float(max(Decimal(0), statistic - _half_unit(statistic)))
    hi = float(statistic + _half_unit(statistic))
    difference = target - comparator
    error = _half_unit(target) + _half_unit(comparator)
    if difference - error >= 0:
        return lo, hi
    if difference + error <= 0:
        return -hi, -lo
    return -hi, hi


def _noncentral_cdf(statistic: float, df: int, noncentrality: float) -> float:
    """Evaluate the noncentral-t CDF, with a checked quadrature fallback.

    If the fast SciPy CDF fails, use T=(Z+lambda)/sqrt(V/df), with
    independent standard normal Z and chi-square V. Integration in the
    uniform quantile of V avoids missing the mass of high-df densities.
    No probability is clipped or substituted by a normal approximation.
    """
    value = float(nct.cdf(statistic, df, noncentrality))
    if math.isfinite(value) and 0 <= value <= 1:
        return value

    def integrand(u: float) -> float:
        scale = math.sqrt(float(chi2.ppf(u, df)) / df)
        return float(ndtr(statistic * scale - noncentrality))

    value, error = quad(integrand, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    if not math.isfinite(value) or not 0 <= value <= 1 or error > 1e-9:
        raise ArithmeticError("Noncentral-t CDF quadrature failed")
    return float(value)


def dz_interval(statistic: float, n: int, level: float = 0.90) -> Interval:
    """Invert the noncentral-t CDF for the population standardized difference.

    T has df=n-1 and noncentrality sqrt(n)*delta_z. Solve the CDF equations
    at 1-alpha/2 and alpha/2; do not approximate the effect CI by t/sqrt(n)
    plus a central-t critical value. Fail if numerical inversion fails.
    """
    if type(n) is not int or n < 2:
        raise ValueError("Complete-pair n must be an integer >= 2")
    if not math.isfinite(statistic) or not 0 < level < 1:
        raise ValueError("Invalid t or confidence level")
    # Reflection avoids known numerical issues in negative-tail CDF evaluation.
    if statistic < 0:
        lower, upper = dz_interval(-statistic, n, level)
        return -upper, -lower
    tail = (1 - level) / 2

    def invert(probability: float) -> float:
        def objective(noncentrality: float) -> float:
            return _noncentral_cdf(statistic, n - 1, noncentrality) - probability

        bound = max(8.0, 2 * abs(statistic) + 8.0)
        for _ in range(12):
            if objective(-bound) >= 0 and objective(bound) <= 0:
                return float(brentq(objective, -bound, bound, xtol=1e-11))
            bound *= 2
        raise ArithmeticError("Unable to bracket noncentrality confidence limit")

    lower = invert(1 - tail) / math.sqrt(n)
    upper = invert(tail) / math.sqrt(n)
    if not lower < upper:
        raise ArithmeticError("Inverted or degenerate confidence interval")
    return lower, upper


def minimum_margin(statistic: float, n: int) -> float:
    """Infimum symmetric equivalence margin for a 90% delta_z interval."""
    return max(map(abs, dz_interval(statistic, n)))


def rounding_audit(
    magnitude: str, mean_target: str, mean_comparator: str, n: int
) -> dict[str, Any]:
    """Report nominal and rounding-sensitive equivalence, not pooled evidence.

    For symmetric equivalence the threshold is even in t and increases with
    abs(t), since both inverted limits increase monotonically in observed t.
    Keep the magnitude interval separate from the signed hull: unknown sign
    does not make zero magnitude feasible for a nonzero printed abs(t).
    """
    statistic = _decimal(magnitude)
    lo, hi = signed_t_bounds(magnitude, mean_target, mean_comparator)
    absolute_t = float(statistic)
    closest = float(max(Decimal(0), statistic - _half_unit(statistic)))
    farthest = float(statistic + _half_unit(statistic))
    nominal = minimum_margin(absolute_t, n)
    best = minimum_margin(closest, n)
    worst = minimum_margin(farthest, n)
    return {
        "complete_pairs_assumed": n,
        "signed_t_rounding_bounds": [lo, hi],
        "absolute_dz_nominal": absolute_t / math.sqrt(n),
        "ci90_rounding_envelope": [dz_interval(lo, n)[0], dz_interval(hi, n)[1]],
        "ci95_rounding_envelope": [
            dz_interval(lo, n, 0.95)[0], dz_interval(hi, n, 0.95)[1],
        ],
        "p_two_sided_nominal": float(2 * t.sf(absolute_t, n - 1)),
        "minimum_margin_nominal": nominal,
        "minimum_margin_best_rounding": best,
        "minimum_margin_worst_rounding": worst,
        "equivalence": {
            f"{margin:.2f}": {
                "nominal": nominal < margin,
                "all_rounding_values": worst < margin,
                "any_rounding_value": best < margin,
            }
            for margin in MARGINS
        },
    }


def audit_csv(payload: bytes) -> dict[str, Any]:
    """Run a local audit of a user-supplied paired t transcription.

    The expected source schema uses explicit assumed complete-pair n. An
    all-zero placeholder is excluded and recorded, never interpreted as p=0.
    A valid rounded t=0 with nonzero marginal dispersion is retained even
    when raw paired variance cannot be reconstructed. Neither a missing
    t nor an omnibus F is admissible input.
    """
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
    fields = reader.fieldnames or []
    if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("Missing or duplicate required CSV fields")
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    for row in reader:
        key = row["endpoint_record_id"]
        if not key or key in seen or None in row:
            raise ValueError("Empty or duplicate row ID, or malformed CSV")
        seen.add(key)
        means = tuple(_decimal(row[k]) for k in ("sucrose_mean", "aspartame_mean"))
        sds = tuple(_decimal(row[k]) for k in ("sucrose_sd", "aspartame_sd"))
        statistic = _decimal(row["t_abs_printed"])
        n = int(row["n_paired_endpoint_assumed"])
        if n < 2 or statistic < 0 or min(sds) < 0:
            raise ValueError(f"{key}: invalid sample size, t, or SD")
        interpretation = row["p_interpretation"]
        if interpretation == "all-zero-printed-undefined-test":
            if any(x != 0 for x in (*means, *sds, statistic)):
                raise ValueError(f"{key}: inconsistent zero-placeholder label")
            exclusions.append({"id": key, "reason": interpretation})
            continue
        if interpretation != "two-sided-reported" or max(sds) == 0:
            raise ValueError(f"{key}: not an interpretable paired t test")
        audit = rounding_audit(
            row["t_abs_printed"], row["sucrose_mean"], row["aspartame_mean"], n
        )
        results.append({"id": key, **audit})
    if not seen:
        raise ValueError("Empty source table")
    summary = {
        f"{margin:.2f}": {
            classification: sum(
                row["equivalence"][f"{margin:.2f}"][classification] for row in results
            )
            for classification in ("nominal", "all_rounding_values", "any_rounding_value")
        }
        for margin in MARGINS
    }
    return {
        "status": "conditional-experimental-audit-not-pooled",
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "estimand": "population mean paired difference / population SD of paired differences",
        "assumptions": [
            "iid normally distributed paired differences",
            "reported statistic is an ordinary paired t",
            "complete-pair n is supplied, not inferred or independently verified",
            "rounding to the last printed digit",
            "illustrative equivalence margins; no clinical threshold",
            "dependent endpoints are not independent studies",
        ],
        "source_rows": len(seen),
        "analysed_rows": len(results),
        "exclusions": exclusions,
        "nominal_significant_count": sum(r["p_two_sided_nominal"] < 0.05 for r in results),
        "equivalence_counts": summary,
        "rows": results,
    }


def main() -> None:
    """Write local JSON only; never fetch or distribute the source CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_csv(args.source.read_bytes())
    # Refuse to overwrite an input, an existing result or a pinned snapshot.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
