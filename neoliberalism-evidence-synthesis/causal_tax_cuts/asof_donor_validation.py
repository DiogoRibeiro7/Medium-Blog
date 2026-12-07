"""As-of donor screening for retrospective, pre-reform held-out validation.

A donor is selected using only outcomes and treatment flags through the
training cutoff. The later donor outcome is consulted *after* selection only
to score a prediction. This does not recreate historical data vintages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from causal_tax_cuts.analysis import Key, Observation, load_panel
from causal_tax_cuts.heldout_prefit import predict
from causal_tax_cuts.outcome_hull import CASES


def asof_donors(
    panel: dict[Key, Observation],
    treated_country: str,
    first_year: int,
    cutoff_year: int,
) -> list[str]:
    """Screen countries without reading information after cutoff_year.

    Preconditions require at least two training years. Historical donor
    treatment histories must exactly match the treated training history.
    Availability at the held-out year never influences eligibility.
    """
    if not isinstance(first_year, int) or not isinstance(cutoff_year, int):
        raise TypeError("Years must be integers")
    if cutoff_year - first_year < 1:
        raise ValueError("At least two training observations are required")
    years = range(first_year, cutoff_year + 1)
    treated = [panel.get((treated_country, year)) for year in years]
    if any(row is None for row in treated):
        raise ValueError("Missing treated training history")
    if any(not np.isfinite(row.outcome) for row in treated if row is not None):
        raise ValueError("Nonfinite treated training outcome")
    treated_flags = tuple(row.treated for row in treated if row is not None)
    names: list[str] = []
    for country in sorted({country for country, _ in panel} - {treated_country}):
        rows = [panel.get((country, year)) for year in years]
        if any(row is None for row in rows):
            continue
        valid = [row for row in rows if row is not None]
        if tuple(row.treated for row in valid) != treated_flags:
            continue
        if not all(np.isfinite(row.outcome) for row in valid):
            continue
        names.append(country)
    return names


def audit(panel: dict[Key, Observation]) -> list[dict[str, object]]:
    """Evaluate every historical case/holdout without future donor selection.

    For transparency, donors lacking the later observation are counted as
    unscored rather than silently treated as valid evaluated predictions.
    Such missingness can still bias the scored subset.
    """
    rows: list[dict[str, object]] = []
    for country, reform_year in sorted(CASES):
        for lag in (3, 2, 1):
            holdout_year = reform_year - lag
            cutoff = holdout_year - 1
            first = reform_year - 5
            names = asof_donors(panel, country, first, cutoff)
            scored = [
                name
                for name in names
                if (name, holdout_year) in panel
                and np.isfinite(panel[name, holdout_year].outcome)
            ]
            actual = panel.get((country, holdout_year))
            if actual is None or not np.isfinite(actual.outcome):
                raise ValueError("Missing treated holdout outcome")
            result: dict[str, object] = {
                "country": country,
                "reform_year": reform_year,
                "training_cutoff_year": cutoff,
                "holdout_year": holdout_year,
                "asof_donor_count": len(names),
                "scored_donor_count": len(scored),
                "unscored_donor_count": len(names) - len(scored),
                "status": "scored" if scored else "no_scored_donors",
            }
            if scored:
                target = np.array(
                    [panel[country, y].outcome for y in range(first, cutoff + 1)]
                )
                training = np.array(
                    [
                        [panel[name, y].outcome for y in range(first, cutoff + 1)]
                        for name in scored
                    ]
                )
                held = np.array([panel[name, holdout_year].outcome for name in scored])
                result["actual_pp"] = float(actual.outcome)
                for method, forecast in (
                    ("convex_outcome", predict(target, training, held)[0]),
                    ("equal_weight", float(held.mean())),
                    ("persistence", float(target[-1])),
                ):
                    result[f"{method}_error_pp"] = float(forecast - actual.outcome)
            rows.append(result)
    return rows


def main() -> None:
    """Write the explicitly retrospective as-of screening diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel, "top1_share_pct", ())
    rows = audit(panel)
    output = {
        "status": "retrospective_asof_training_screen_not_prospective",
        "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "selection_window": "training years only; no post-cutoff treatment or outcome",
        "evaluation": "holdout donor availability is post-selection; missing donors unscored",
        "limitations": [
            "The set of recorded countries and WID values reflect today's data vintage.",
            "The historical treated reform cases were selected using later information.",
            "Missing evaluation observations may produce selection bias.",
            "No prospective prediction, causal ATT, or policy-specific attribution.",
        ],
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "asof_donor_validation.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
