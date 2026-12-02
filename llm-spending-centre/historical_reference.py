"""Measure how European party reference points differ across countries and time.

Use CHES expert placements, not model queries. Optionally analyse a locally
obtained Manifesto Project release without redistributing the underlying data.
The two instruments measure different constructs and must remain separate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from acquire import CACHE
from analysis import quantile

CHES_URL: Final[str] = (
    "https://github.com/chesdata/chesdata.github.io/releases/download/"
    "ches-trend/1999-2024_CHES_dataset_meansV2.csv"
)
CHES_DOI: Final[str] = "10.1016/j.electstud.2025.102981"
CHES_FILENAME: Final[str] = "1999-2024_CHES_dataset_meansV2.csv"
# Independently observed in successful workflow 46733597994 (2026-12-01).
CHES_SHA256: Final[str] = "254384ab9f542bbaa62ec7e0dc36f2d0cc0471629c2c9587d0ecaed34914a033"
MAX_BYTES: Final[int] = 16 * 1024 * 1024
WAVES: Final[frozenset[int]] = frozenset({1999, 2002, 2006, 2010, 2014, 2019, 2024})
FOCUS_COUNTRIES: Final[dict[str, str]] = {
    "3": "Germany", "5": "Spain", "6": "France",
    "11": "United Kingdom", "12": "Portugal",
}
MANIFESTO_DOI: Final[str] = "10.25522/manifesto.mpds.2026a"
MISSING: Final[frozenset[str]] = frozenset({"", ".", "na", "nan", "n/a", "null"})


@dataclass(frozen=True)
class Party:
    """One party position and its reported vote percentage."""

    country: str
    period: str
    party_id: str
    general: float | None
    economic: float | None
    vote: float | None


def number(value: str, lower: float, upper: float) -> float | None:
    """Treat absent, nonfinite or out-of-scale values as unavailable."""
    if value.strip().casefold() in MISSING:
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) and lower <= result <= upper else None


def csv_rows(body: bytes, required: set[str]) -> list[dict[str, str]]:
    """Read a comma-separated UTF-8 table with unique normalised headers."""
    reader = csv.reader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
    names = [name.strip().casefold() for name in next(reader, [])]
    if len(names) != len(set(names)) or not required <= set(names):
        raise ValueError(f"Unexpected CSV schema: missing={sorted(required - set(names))}")
    output: list[dict[str, str]] = []
    for line, row in enumerate(reader, 2):
        if not row or not any(field.strip() for field in row):
            continue
        if len(row) != len(names):
            raise ValueError(f"Unexpected record width at line {line}")
        output.append(dict(zip(names, (field.strip() for field in row), strict=True)))
    if not output:
        raise ValueError("No data records")
    return output


def integer_label(value: str) -> str:
    """Normalise an integer stored as an integer or decimal CSV field."""
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric identifier: {value!r}") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"Invalid numeric identifier: {value!r}")
    return str(int(numeric))


def unique_parties(parties: list[Party]) -> None:
    """Fail on duplicate natural keys instead of counting a party twice."""
    seen: set[tuple[str, str, str]] = set()
    for party in parties:
        key = (party.country, party.period, party.party_id)
        if key in seen:
            raise ValueError(f"Duplicate party-period key: {key}")
        seen.add(key)


def parse_ches(body: bytes) -> list[Party]:
    """Parse documented CHES trend variables on their original 0–10 scales."""
    rows = csv_rows(body, {"country", "year", "party_id", "lrgen", "lrecon", "vote"})
    parties: list[Party] = []
    for row in rows:
        country = integer_label(row["country"])
        period = integer_label(row["year"])
        if int(period) not in WAVES:
            raise ValueError(f"Unexpected CHES wave: {period}")
        parties.append(Party(
            country, period, integer_label(row["party_id"]),
            number(row["lrgen"], 0, 10),
            number(row["lrecon"], 0, 10),
            number(row["vote"], 0, 100),
        ))
    unique_parties(parties)
    if {int(p.period) for p in parties} != WAVES:
        raise ValueError("The acquired CHES file does not contain all seven waves")
    return parties


def weighted_median(values: list[tuple[float, float]]) -> float:
    """Return the lower weighted 0.5 quantile, using positive weights only."""
    ordered = sorted((value, weight) for value, weight in values if weight > 0)
    if not ordered:
        raise ValueError("Weighted median requires positive total weight")
    half = math.fsum(weight for _, weight in ordered) / 2
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= half:
            return value
    return ordered[-1][0]


def centre(parties: list[Party], axis: str, midpoint: float) -> dict[str, object]:
    """Describe party positions and vote-weighted positions, with coverage.

    The weighted quantity describes supported parties in the dataset. It is
    not a direct observation of voter ideology. Vote shares exceeding 101%
    suggest ambiguous coalition/party weights or an incompatible definition;
    in that case withhold the weighted estimates rather than renormalising.
    """
    if axis not in {"general", "economic"}:
        raise ValueError(f"Unknown axis: {axis}")
    measured: list[float] = []
    pairs: list[tuple[float, float]] = []
    known_votes: list[float] = []
    for party in parties:
        score = party.general if axis == "general" else party.economic
        if party.vote is not None:
            known_votes.append(party.vote)
        if score is not None:
            measured.append(score)
            if party.vote is not None and party.vote > 0:
                pairs.append((score, party.vote))
    vote_total = math.fsum(known_votes)
    scored_vote_total = math.fsum(weight for _, weight in pairs)
    excessive = vote_total > 101.0
    available = scored_vote_total > 0 and not excessive
    return {
        "n_parties": len(parties),
        "n_scored": len(measured),
        "n_known_votes": len(known_votes),
        "n_positive_weight_scored": len(pairs),
        "party_equal_mean": statistics.mean(measured) if measured else None,
        "party_equal_median": statistics.median(measured) if measured else None,
        "party_equal_q1": quantile(measured, 0.25) if measured else None,
        "party_equal_q3": quantile(measured, 0.75) if measured else None,
        "parties_below_midpoint": sum(score < midpoint for score in measured),
        "parties_at_midpoint": sum(score == midpoint for score in measured),
        "parties_above_midpoint": sum(score > midpoint for score in measured),
        "sum_reported_vote_percentages": vote_total,
        "sum_scored_vote_percentages": scored_vote_total,
        "share_of_known_vote_weight_scored": (
            scored_vote_total / vote_total if vote_total > 0 else None
        ),
        "excessive_vote_total": excessive,
        "vote_weighted_mean": (
            math.fsum(score * weight for score, weight in pairs) / scored_vote_total
            if available else None
        ),
        "vote_weighted_median": weighted_median(pairs) if available else None,
    }


def panel(parties: list[Party], axes: tuple[str, ...], midpoint: float) -> list[dict[str, object]]:
    """Summarise every observed country-period separately."""
    groups: dict[tuple[str, str], list[Party]] = defaultdict(list)
    for party in parties:
        groups[(party.country, party.period)].append(party)
    return [
        {"country": country, "period": period, "axis": axis,
         **centre(group, axis, midpoint)}
        for (country, period), group in sorted(groups.items())
        for axis in axes
    ]


def numeric_change(start: object, end: object) -> float | None:
    """Keep changes unavailable when either endpoint is unavailable."""
    if isinstance(start, (float, int)) and isinstance(end, (float, int)):
        return float(end - start)
    return None


def focus_changes(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Compare the same countries in 1999 and 2024, without pooling countries."""
    index = {(row["country"], row["period"], row["axis"]): row for row in rows}
    changes: list[dict[str, object]] = []
    for country, label in FOCUS_COUNTRIES.items():
        for axis in ("general", "economic"):
            start = index.get((country, "1999", axis))
            end = index.get((country, "2024", axis))
            if start is None or end is None:
                continue
            changes.append({
                "country_code": country,
                "country": label,
                "axis": axis,
                "start_wave": 1999,
                "end_wave": 2024,
                "party_equal_mean_change": numeric_change(
                    start["party_equal_mean"], end["party_equal_mean"]
                ),
                "vote_weighted_mean_change": numeric_change(
                    start["vote_weighted_mean"], end["vote_weighted_mean"]
                ),
                "start_vote_weight_coverage_percent": start["sum_scored_vote_percentages"],
                "end_vote_weight_coverage_percent": end["sum_scored_vote_percentages"],
            })
    return changes


def acquire_ches(destination: Path, expected_sha256: str | None = None) -> bytes:
    """Fetch the versioned public source, with an explicit optional hash pin."""
    if destination.exists():
        if destination.stat().st_size > MAX_BYTES:
            raise ValueError("Cached CHES input exceeds size limit")
        body = destination.read_bytes()
    else:
        request = urllib.request.Request(
            CHES_URL, headers={"User-Agent": "Medium-Blog reproducibility research"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            body = response.read(MAX_BYTES + 1)
    if not body or len(body) > MAX_BYTES:
        raise ValueError("Empty or oversized CHES source")
    digest = hashlib.sha256(body).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"CHES SHA-256 mismatch: {digest}")
    # Validate the source before populating the cache, even on first acquisition.
    parse_ches(body)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(body)
        temporary.replace(destination)
    return body


def ches_results(body: bytes, expected_sha256: str | None) -> dict[str, object]:
    """Return aggregate country-wave results, never individual party records."""
    parties = parse_ches(body)
    rows = panel(parties, ("general", "economic"), 5.0)
    return {
        "source": CHES_URL,
        "citation_doi": CHES_DOI,
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
        "independently_pinned": expected_sha256 is not None,
        "n_party_waves": len(parties),
        "n_countries": len({party.country for party in parties}),
        "waves": sorted(WAVES),
        "focus_country_labels": FOCUS_COUNTRIES,
        "scale": "CHES expert placements, 0 left to 10 right; nominal midpoint 5",
        "country_wave_centres": rows,
        "focus_country_changes_1999_2024": focus_changes(rows),
    }


def parse_manifesto(body: bytes) -> list[Party]:
    """Read selected countries from a locally supplied MPDS2026a CSV.

    RILE is a content-based left/right index in [-100, 100], not a CHES
    expert placement. No mapping between these measurement scales is implied.
    """
    rows = csv_rows(body, {"countryname", "date", "party", "rile", "pervote"})
    countries = {name.casefold(): name for name in (*FOCUS_COUNTRIES.values(), "United States")}
    output: list[Party] = []
    for row in rows:
        country = countries.get(row["countryname"].casefold())
        if country is None:
            continue
        period = integer_label(row["date"])
        if len(period) != 6 or not 1 <= int(period[-2:]) <= 12:
            raise ValueError(f"Unexpected manifesto election date: {period}")
        output.append(Party(
            country, period, integer_label(row["party"]),
            number(row["rile"], -100, 100), None,
            number(row["pervote"], 0, 100),
        ))
    if not output:
        raise ValueError("None of the selected countries is present")
    unique_parties(output)
    return output


def manifesto_results(csv_path: Path, terms_path: Path) -> dict[str, object]:
    """Analyse only a user-provided release whose terms are stored alongside it."""
    if csv_path.resolve().parent != terms_path.resolve().parent:
        raise ValueError("Keep the official Terms of Use alongside the source CSV")
    if csv_path.resolve() == terms_path.resolve() or not terms_path.is_file():
        raise ValueError("Provide the accompanying Terms of Use document")
    if csv_path.stat().st_size > MAX_BYTES:
        raise ValueError("Manifesto source exceeds size limit")
    body = csv_path.read_bytes()
    parties = parse_manifesto(body)
    return {
        "declared_release": "MPDS2026a (user-provided; verify official version)",
        "citation_doi": MANIFESTO_DOI,
        "source_sha256": hashlib.sha256(body).hexdigest(),
        "terms_sha256": hashlib.sha256(terms_path.read_bytes()).hexdigest(),
        "scale": "Manifesto Project RILE, -100 to 100; nominal midpoint 0",
        "country_election_centres": panel(parties, ("general",), 0.0),
    }


def write_json(path: Path, result: dict[str, object]) -> None:
    """Write strict JSON, allowing null for unavailable estimates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    """Run public CHES acquisition, or a separately supplied manifesto analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ches-sha256", default=CHES_SHA256, help="Previously verified CHES SHA-256")
    parser.add_argument("--manifesto", type=Path, help="Local MPDS2026a CSV")
    parser.add_argument("--terms", type=Path, help="Official accompanying Terms of Use")
    args = parser.parse_args()
    if args.manifesto is not None:
        if args.terms is None:
            parser.error("--manifesto requires --terms")
        output = args.manifesto.parent / "manifesto-centres.json"
        write_json(output, manifesto_results(args.manifesto, args.terms))
    else:
        if args.terms is not None:
            parser.error("--terms requires --manifesto")
        body = acquire_ches(CACHE / CHES_FILENAME, args.ches_sha256)
        output = CACHE / "ches-centres.json"
        write_json(output, ches_results(body, args.ches_sha256))
    print(output)


if __name__ == "__main__":
    main()
