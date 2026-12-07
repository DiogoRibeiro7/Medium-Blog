"""Consolidate existing pre-fit evidence without promoting it to causality."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from causal_tax_cuts.outcome_hull import CASES


def index_rows(
    rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index diagnostic rows, refusing ambiguous duplicate configurations."""
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate diagnostic configuration: {key}")
        result[key] = row
    return result


def nonnegative(value: Any) -> float:
    """Validate a finite nonnegative numerical error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected numerical error")
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative error")
    return float(value)


def consolidate(
    hull: dict[str, Any],
    approximation: dict[str, Any],
    prediction: dict[str, Any],
    components: dict[str, Any],
) -> dict[str, Any]:
    """Join same-vintage diagnostics and report descriptive design gates."""
    panel_hash = hull["panel_sha256"]
    if (
        approximation["panel_sha256"] != panel_hash
        or prediction["panel_sha256"] != panel_hash
        or components["joined_panel_sha256"] != panel_hash
    ):
        raise ValueError("Mismatched panel vintages")
    h = index_rows(
        hull["rows"], ("country", "year", "horizon", "last_outcome_lag", "mode")
    )
    a = index_rows(approximation["rows"], ("country", "year", "horizon", "mode"))
    p = index_rows(prediction["summary"], ("country", "year", "horizon", "method"))
    if (len(h), len(a), len(p)) != (24, 8, 12):
        raise ValueError("Unexpected configuration counts")
    rows = []
    for country, year in CASES:
        for horizon in (0, 5):
            key = (country, year, horizon)
            support = {
                f"{mode}_lag{lag}": h[(*key, lag, mode)]["supported"]
                for lag in (1, 2)
                for mode in ("macro", "level_slope", "trajectory")
            }
            if not all(isinstance(value, bool) for value in support.values()):
                raise ValueError("Expected boolean hull classifications")
            errors = {
                method: nonnegative(p[(*key, method)]["rmse_pp"])
                for method in ("convex_outcome", "equal_weight", "persistence")
            }
            fits = {
                mode: {
                    field: nonnegative(a[(*key, mode)][field])
                    for field in (
                        "objective_norm",
                        "outcome_rmse_pp",
                        "macro_standardized_rmse",
                        "effective_donors",
                        "max_weight",
                        "worst_deletion_norm",
                    )
                }
                for mode in ("outcome_only", "equal_blocks")
            }
            rows.append(
                {
                    "country": country,
                    "year": year,
                    "horizon": horizon,
                    "exact_support": support,
                    "approximation": fits,
                    "heldout_rmse_pp": errors,
                    "beats_both_baselines": (
                        errors["convex_outcome"]
                        < min(errors["equal_weight"], errors["persistence"])
                    ),
                    "causal_estimation_authorized": False,
                }
            )
    return {
        "panel_sha256": panel_hash,
        "status": "descriptive_design_assessment_no_causal_estimate",
        "rows": rows,
        "documented_onsets": components[
            "n_eligible_onsets_with_statutory_or_contemporaneous_context"
        ],
        "verified_flag_attributions": components[
            "n_composite_flag_to_statute_attributions_verified"
        ],
        "limitations": [
            "No independently justified pre-fit acceptance threshold.",
            "Only three conditional holdouts per case and donor pool.",
            "Donor selection conditions on future policy and outcome availability.",
            "Policy-specific exposure and causal exchangeability not established.",
        ],
    }


def main() -> None:
    """Write joined evidence and input hashes for independent reproduction."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hull", "approximation", "prediction", "components", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.hull, args.approximation, args.prediction, args.components]
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = consolidate(*inputs)
    result["input_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "final_feasibility.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
