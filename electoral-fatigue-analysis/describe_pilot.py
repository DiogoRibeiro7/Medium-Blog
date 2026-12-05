"""Descriptive electoral-fatigue evidence from a hash-verified pilot panel.

The tables are descriptive, not causal estimates. Wilson intervals assume
independent Bernoulli observations and are not country-clustered inference.
Missing outcomes, tenure and economic data are never treated as zero.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from normalize_parlgov import DATABASE_SHA256, WDI_FILES

REGISTRY_COMMIT = "b05ff640b1cd94121822be4b7b1b8b0322ca3fb0"
Z95 = 1.959963984540054
TENURE_LABELS = ("0", "1", "2", "3+")
ERAS = ("all", "pre1990", "post1990")
SAMPLES = ("all", "gdp_observed", "gdp_gt_2")


@dataclass(frozen=True)
class ElectionRow:
    """One election's observed descriptive variables."""

    country: str
    election_id: str
    when: date
    tenure: int | None
    retained: int | None
    membership: int | None
    vote_change: float | None
    seat_change: float | None
    gdp: float | None

    @property
    def era(self) -> str:
        """Return the prespecified historical period."""
        return "post1990" if self.when.year >= 1990 else "pre1990"


def optional_float(value: str) -> float | None:
    """Parse CSV nulls without manufacturing zero-valued observations."""
    if value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite numerical observation")
    return result


def optional_int(value: str) -> int | None:
    """Parse a nonnegative integer or a missing value."""
    if value == "":
        return None
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("Invalid nonnegative integer")
    return int(value)


def parse_rows(path: Path) -> list[ElectionRow]:
    """Validate the source panel's identifiers, dates and outcome domains."""
    required = {
        "country_iso3", "election_id", "election_date", "prior_incumbent_elections",
        "retained_pm_party", "retained_cabinet_membership", "vote_share_change_pp",
        "seat_share_change_pp", "real_gdp_growth_pct", "era_post_1990", "macro_year",
        "tenure_status",
    }
    rows: list[ElectionRow] = []
    seen: set[tuple[str, str]] = set()
    seen_dates: set[tuple[str, date]] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing required pilot panel columns")
        if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError("Duplicate panel columns")
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError("Malformed CSV row")
            country, election_id = raw["country_iso3"], raw["election_id"]
            if not re.fullmatch(r"[A-Z]{3}", country) or not election_id:
                raise ValueError("Invalid election identity")
            when = date.fromisoformat(raw["election_date"])
            if not 1952 <= when.year <= 2023:
                raise ValueError("Election outside the observed pilot window")
            key, date_key = (country, election_id), (country, when)
            if key in seen or date_key in seen_dates:
                raise ValueError("Duplicate election key or date")
            seen.add(key)
            seen_dates.add(date_key)
            tenure = optional_int(raw["prior_incumbent_elections"])
            retained = optional_int(raw["retained_pm_party"])
            membership = optional_int(raw["retained_cabinet_membership"])
            if retained not in (0, 1, None) or membership not in (0, 1, None):
                raise ValueError("Nonbinary retention outcome")
            if retained == 1 and membership == 0:
                raise ValueError("Inconsistent PM and cabinet retention")
            if (tenure is not None) != (raw["tenure_status"] == "known"):
                raise ValueError("Inconsistent tenure censoring")
            if raw["era_post_1990"] != str(int(when.year >= 1990)):
                raise ValueError("Inconsistent historical era")
            if raw["macro_year"] != str(when.year - 1):
                raise ValueError("Macro observation not lagged")
            vote = optional_float(raw["vote_share_change_pp"])
            seat = optional_float(raw["seat_share_change_pp"])
            if any(v is not None and not -100 <= v <= 100 for v in (vote, seat)):
                raise ValueError("Share change outside percentage-point domain")
            rows.append(ElectionRow(country, election_id, when, tenure, retained,
                                    membership, vote, seat,
                                    optional_float(raw["real_gdp_growth_pct"])))
    if not rows:
        raise ValueError("Empty empirical panel")
    return sorted(rows, key=lambda row: (row.country, row.when, row.election_id))


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    """Return descriptive 95% Wilson bounds in probability units."""
    if not 0 <= successes <= n:
        raise ValueError("Invalid binomial counts")
    if n == 0:
        return None, None
    p = successes / n
    den = 1 + Z95**2 / n
    center = (p + Z95**2 / (2 * n)) / den
    margin = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def bin_label(tenure: int) -> str:
    """Use prespecified groups; zero denotes the first incumbent election."""
    if type(tenure) is not int or tenure < 0:
        raise ValueError("Invalid tenure")
    return TENURE_LABELS[min(tenure, 3)]


def eligible(row: ElectionRow, era: str, sample: str) -> bool:
    """Select a historical/economic subgroup without imputing missing GDP."""
    return ((era == "all" or row.era == era)
            and (sample == "all" or
                 (row.gdp is not None and
                  (sample == "gdp_observed" or row.gdp > 2.0))))


def summarize_group(rows: Sequence[ElectionRow]) -> dict[str, Any]:
    """Report each outcome using its own explicit observed denominator."""
    retained = [row for row in rows if row.retained is not None]
    members = [row for row in rows if row.membership is not None]
    votes = [row.vote_change for row in rows if row.vote_change is not None]
    seats = [row.seat_change for row in rows if row.seat_change is not None]
    successes = sum(row.retained == 1 for row in retained)
    lower, upper = wilson(successes, len(retained))
    return {
        "elections": len(rows),
        "countries": len({row.country for row in rows}),
        "retention_n": len(retained),
        "retained": successes,
        "retention_countries": len({row.country for row in retained}),
        "retention_rate": successes / len(retained) if retained else None,
        "wilson95_low": lower,
        "wilson95_high": upper,
        "membership_n": len(members),
        "membership_retained": sum(row.membership == 1 for row in members),
        "vote_change_n": len(votes),
        "vote_change_mean_pp": statistics.mean(votes) if votes else None,
        "vote_change_median_pp": statistics.median(votes) if votes else None,
        "seat_change_n": len(seats),
        "seat_change_mean_pp": statistics.mean(seats) if seats else None,
        "seat_change_median_pp": statistics.median(seats) if seats else None,
    }


def describe(rows: Sequence[ElectionRow]) -> dict[str, Any]:
    """Compute coverage, tenure groups and era-by-growth descriptive tables."""
    groups = []
    for sample in SAMPLES:
        for era in ERAS:
            selected = [row for row in rows if eligible(row, era, sample)]
            for label in TENURE_LABELS:
                subset = [row for row in selected if row.tenure is not None
                          and bin_label(row.tenure) == label]
                groups.append({"sample": sample, "era": era, "prior_elections": label,
                               **summarize_group(subset)})
    by_country = []
    for country in sorted({row.country for row in rows}):
        country_rows = [row for row in rows if row.country == country]
        by_country.append({
            "country_iso3": country, "total_elections": len(country_rows),
            "first_election": min(row.when for row in country_rows).isoformat(),
            "last_election": max(row.when for row in country_rows).isoformat(),
            "known_tenure": sum(row.tenure is not None for row in country_rows),
            "known_retention": sum(row.retained is not None for row in country_rows),
            "known_tenure_and_retention": sum(
                row.tenure is not None and row.retained is not None for row in country_rows),
            "complete_gdp_model": sum(
                row.tenure is not None and row.retained is not None and row.gdp is not None
                for row in country_rows),
        })
    tenure_rows = [row for row in rows if row.tenure is not None]
    return {
        "schema_version": 1,
        "interpretation": "source-defined ParlGov pilot; descriptive associations only",
        "interval_note": "Wilson intervals are descriptive independent-binomial intervals, not country-clustered confidence intervals.",
        "growth_note": "GDP is t-1/t-2 real aggregate GDP growth, revised WDI vintage; >2 is strict. Missing GDP is not below-threshold GDP.",
        "tenure_note": "Prior incumbent elections: 0 is first, 1 is second, 2 is third, 3+ is fourth or later. Unknown or left-censored tenure is excluded from grouped estimates.",
        "coverage": {
            "total_elections": len(rows),
            "countries": len(by_country),
            "first_election": min(row.when for row in rows).isoformat(),
            "last_election": max(row.when for row in rows).isoformat(),
            "known_tenure": len(tenure_rows),
            "known_retention": sum(row.retained is not None for row in rows),
            "known_tenure_and_retention": sum(row.retained is not None for row in tenure_rows),
            "complete_gdp_model": sum(
                row.retained is not None and row.gdp is not None for row in tenure_rows),
            "vote_change_observed": sum(row.vote_change is not None for row in rows),
            "seat_change_observed": sum(row.seat_change is not None for row in rows),
            "elections_by_era": dict(sorted(Counter(row.era for row in rows).items())),
        },
        "tenure_groups": groups,
        "country_coverage": by_country,
    }


def file_hash(path: Path) -> str:
    """Hash exact bytes in a streaming read."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic CSV with missing values left blank."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(directory: Path, output: Path) -> dict[str, Any]:
    """Verify the pilot's provenance and reconcile its coverage before reporting."""
    panel_path = directory / "panel.csv"
    audit = json.loads((directory / "audit.json").read_bytes())
    source = json.loads((directory / "source-audit.json").read_bytes())
    registry = (directory / "registry-commit.txt").read_text().strip()
    companion = (directory / "companion-commit.txt").read_text().strip()
    if registry != REGISTRY_COMMIT or not re.fullmatch(r"[a-f0-9]{40}", companion):
        raise ValueError("Unexpected registry or companion revision")
    if source.get("database_sha256") != DATABASE_SHA256:
        raise ValueError("Unexpected database vintage")
    expected_macro = {key: list(value) for key, value in WDI_FILES.items()}
    if source.get("macro_source_hashes") != expected_macro:
        raise ValueError("Unexpected WDI vintage")
    panel_sha = file_hash(panel_path)
    normalized_sha = file_hash(directory / "normalized.json")
    if (audit.get("panel_sha256") != panel_sha
            or audit.get("normalized_input_sha256") != normalized_sha
            or source.get("normalized_sha256") != normalized_sha):
        raise ValueError("Pilot input hash mismatch")
    rows = parse_rows(panel_path)
    if file_hash(panel_path) != panel_sha:
        raise ValueError("Panel changed while reading")
    report = describe(rows)
    coverage = report["coverage"]
    for field in ("complete_gdp_model", "vote_change_observed", "seat_change_observed"):
        expected = "complete_primary_rows" if field == "complete_gdp_model" else field
        if coverage[field] != audit[expected]:
            raise ValueError(f"Pilot coverage mismatch: {field}")
    if coverage["total_elections"] != audit["row_count"]:
        raise ValueError("Pilot row count mismatch")
    actual_counts = dict(sorted(Counter(row.country for row in rows).items()))
    if actual_counts != audit["countries"]:
        raise ValueError("Country coverage mismatch")
    report["provenance"] = {
        "registry_commit": registry, "companion_commit": companion,
        "panel_sha256": panel_sha, "normalized_sha256": normalized_sha,
        "source_audit_sha256": file_hash(directory / "source-audit.json"),
        "panel_audit_sha256": file_hash(directory / "audit.json"),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "tenure_groups.csv", report["tenure_groups"])
    write_csv(output / "country_coverage.csv", report["country_coverage"])
    (output / "descriptive-summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Generate evidence from a completed and pinned pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.pilot, args.output)
    print(json.dumps(report["coverage"], indent=2, sort_keys=True))
    for group in report["tenure_groups"]:
        if group["sample"] in ("all", "gdp_gt_2"):
            print(f"{group['sample']} {group['era']} tenure={group['prior_elections']}: "
                  f"{group['retained']}/{group['retention_n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
