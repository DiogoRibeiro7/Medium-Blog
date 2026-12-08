"""Reproduce the companion's human-readable reference output from frozen evidence.

Numerical estimators are in fit_baseline.py and robustness.py. This program
projects already-reviewed results, never refits models or changes source pins.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def render(summary: dict[str, Any]) -> str:
    """Format the verified publication projection deterministically."""
    provenance = summary["provenance"]
    lines = [
        "ELECTORAL FATIGUE — REVIEWED PARLGOV PILOT",
        "Source-defined retrospective analysis; associations, not causal effects or real-time forecasts.",
        f"Reviewed robustness run: {summary['reviewed_run']}",
        f"Registry commit: {provenance['registry_commit']}",
        f"Panel SHA-256: {provenance['panel_sha256']}",
        f"Normalized SHA-256: {provenance['normalized_sha256']}",
        "", "COVERAGE",
    ]
    for key, value in sorted(summary["coverage"].items()):
        if not isinstance(value, dict):
            lines.append(f"{key}: {value}")
    lines.extend(["", "OBSERVED RETENTION (retained/observed)"])
    for row in summary["retention"]:
        lines.append(
            f"{row['era']} prior={row['prior_elections']}: {row['retained']}/{row['retention_n']}"
        )
    for key, heading in (
        ("historical", "HISTORICAL PROBABILITY CONTRASTS (percentage points; country-clustered 95% CI)"),
        ("economic", "ECONOMIC PROBABILITY CONTRASTS (percentage points; matched rows)"),
    ):
        lines.extend(["", heading])
        for row in summary[key]:
            lines.append(
                f"{row['model']} {row['contrast']} n={row['n']} G={row['clusters']}: "
                f"{100 * row['estimate']:.4f} [{100 * row['ci95_low']:.4f}, {100 * row['ci95_high']:.4f}]"
            )
    lines.extend(["", "NONLINEAR TENURE CONTRASTS (percentage points)"])
    for row in summary["nonlinear"]:
        lines.append(
            f"era={row['era']} {row['contrast']}: {100 * row['estimate']:.4f} "
            f"[{100 * row['ci95_low']:.4f}, {100 * row['ci95_high']:.4f}]"
        )
    lines.extend(["", "COUNTRY DELETION RANGES (percentage points, not confidence intervals)"])
    for row in summary["influence"]:
        lines.append(
            f"{row['sample']} {row['contrast']} omissions={row['omissions']}: "
            f"{100 * row['minimum']:.4f} ({row['min_country']}) to "
            f"{100 * row['maximum']:.4f} ({row['max_country']})"
        )
    lines.extend(["", "WILD CLUSTER BOOTSTRAP"])
    for row in summary["bootstrap"]:
        lines.append(
            f"{row['sample']} {row['contrast']}: p={row['bootstrap_p']:.4f} "
            f"draws={row['draws']} seed={row['seed']}"
        )
    lines.extend(["", "FORWARD PREDICTION (held-out, distinct samples)"])
    for row in summary["metrics"]:
        lines.append(
            f"{row['sample']} {row['model']} n={row['n']}: "
            f"Brier={row['brier']:.6f} log_loss={row['log_loss']:.6f} AUC={row['auc']:.6f}"
        )
    lines.extend(["", "PAIRED BRIER DIFFERENCES (candidate - reference; country bootstrap)"])
    for row in summary["paired"]:
        lines.append(
            f"{row['sample']} {row['candidate']} vs {row['reference']} n={row['n']}: "
            f"{row['difference']:.6f} [{row['ci95_low']:.6f}, {row['ci95_high']:.6f}]"
        )
    lines.extend(["", "No pre-1990 GDP coverage; final REPDEM population and household-economic extension not estimated."])
    return "\n".join(lines) + "\n"


def main() -> int:
    """Print the reference output or check the committed copy byte-for-byte."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary = json.loads((ROOT / "results/publication-summary.json").read_bytes())
    output = render(summary)
    if args.check:
        if (ROOT / "output.txt").read_bytes() != output.encode("utf-8"):
            raise SystemExit("output.txt differs from the frozen publication projection")
        print("Verified output.txt against the reviewed publication projection.")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
