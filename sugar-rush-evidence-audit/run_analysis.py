"""Run the observational reproduction and write machine-readable evidence."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from fetch_data import ROOT, fetch
from meta_analysis import Effect, Fit, fit, leave_one_out, load_evidence, on_or_scale


def serialize(model: Fit) -> dict[str, Any]:
    """Report estimates and intervals on the OR scale, preserving model metadata."""
    return {
        "method": model.method,
        "k": model.k,
        "or": math.exp(model.mean),
        "tau2_log_or": model.tau2,
        "q_common": model.q_common,
        "i2_percent": model.i2 * 100,
        "hk_scale": model.hk_scale,
        "ci95_wald": on_or_scale(model.ci_wald),
        "ci95_hk": on_or_scale(model.ci_hk),
        "ci95_modified_hk": on_or_scale(model.ci_modified_hk),
        "pi95_normal": on_or_scale(model.pi_normal),
        "pi95_t": on_or_scale(model.pi_t),
    }


def benchmark_check(primary: dict[str, Any], published: dict[str, Any]) -> dict[str, Any]:
    """Compare rounded source benchmarks with independent estimates.

    Tolerances allow modest rounding error in the printed study-level ORs/CIs.
    Differences are exported, not silently calibrated away.
    """
    comparisons = {
        "pooled_or": (primary["or"], published["pooled_or"], 0.01),
        "ci95_lower": (primary["ci95_hk"][0], published["ci95"][0], 0.015),
        "ci95_upper": (primary["ci95_hk"][1], published["ci95"][1], 0.015),
        "pi95_normal_lower": (primary["pi95_normal"][0], published["pi95"][0], 0.02),
        "pi95_normal_upper": (primary["pi95_normal"][1], published["pi95"][1], 0.02),
        "tau2": (primary["tau2_log_or"], published["tau_squared_log_or"], 0.002),
        "i2_percent": (primary["i2_percent"], published["i2_percent"], 0.5),
    }
    return {
        name: {
            "reproduced": actual, "published": expected, "difference": actual - expected,
            "absolute_tolerance": tol, "within_tolerance": abs(actual - expected) <= tol,
        }
        for name, (actual, expected, tol) in comparisons.items()
    }


def subset(effects: list[Effect], ids: set[str]) -> dict[str, Any]:
    """Report an exploratory subgroup, suppressing pooling when k is below three."""
    selected = [e for e in effects if e.study_id in ids]
    if len(selected) < 3:
        return {"k": len(selected), "status": "too-few-studies-for-subgroup-pooling"}
    return {"status": "exploratory-heterogeneous-contrasts", **serialize(fit(selected))}


def run(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Verify inputs, reproduce primary and sensitivity models, then export."""
    fetch(data_dir, offline=True)
    studies, effects = load_evidence(data_dir)
    published = json.loads((data_dir / "published_summary.json").read_text(encoding="utf-8"))
    primary = serialize(fit(effects))
    loo = {key: serialize(model) for key, model in leave_one_out(effects).items()}
    checks = benchmark_check(primary, published)
    if not all(row["within_tolerance"] for row in checks.values()):
        raise RuntimeError(f"Published benchmark mismatch: {checks}")
    report = {
        "status": "independent-reproduction-of-observational-review",
        "causal": False,
        "participants": sum(s.n for s in studies),
        "study_count": len(studies),
        "primary": primary,
        "published": published,
        "benchmark_checks": checks,
        "alternative_models": {m: serialize(fit(effects, m)) for m in ("common", "dl")},
        "leave_one_out": loo,
        "subsets": {
            "categorical_only": subset(effects, {s.study_id for s in studies if s.contrast_type == "categorical"}),
            "cross_sectional_only": subset(effects, {s.study_id for s in studies if s.design == "cross-sectional"}),
            "hyperactivity": subset(effects, {s.study_id for s in studies if s.outcome_group == "hyperactivity"}),
            "adhd_specific": subset(effects, {s.study_id for s in studies if s.outcome_group == "adhd-specific"}),
            "exclude_converted_hr": subset(effects, {s.study_id for s in studies if s.study_id != "kim-2024"}),
        },
        "experimental_1995": {
            "status": "blocked-study-level-estimates-unavailable",
            "source": "https://pubmed.ncbi.nlm.nih.gov/7474248/",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "observational_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output_dir / "study_effects.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["study_id", "n", "design", "outcome_group", "contrast_type", "log_or", "variance"])
        for study, effect in zip(studies, effects, strict=True):
            writer.writerow(
                [study.study_id, study.n, study.design, study.outcome_group, study.contrast_type,
                 effect.log_or, effect.variance]
            )
    with (output_dir / "leave_one_out.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["omitted_study", "or", "ci95_lower", "ci95_upper", "i2_percent", "tau2_log_or"])
        for study_id, model in loo.items():
            writer.writerow([study_id, model["or"], *model["ci95_hk"], model["i2_percent"], model["tau2_log_or"]])
    return report


def main() -> None:
    """Reproduce registered evidence without accessing floating source URLs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    result = run(args.data_dir, args.output_dir)
    print(json.dumps(result["primary"], indent=2))


if __name__ == "__main__":
    main()
