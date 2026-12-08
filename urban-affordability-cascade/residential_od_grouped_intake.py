"""Audit a future *coarsely grouped* INE Census 2021 residential OD release.

The public INE indicator 0011631 gives current-municipality destination
margins, NOT previous municipalities. This module is only an intake validator
for a future, explicitly authorized custom 3-origin-group x 17-destination
aggregate. It never fabricates a residential origin or a housing cause.

Origin groups use the 2019-12-31 previous municipality:
    PORTO     = municipality 1312;
    OTHER_AMP = another AMP municipality other than Porto, excluding the
                current destination municipality when that is in OTHER_AMP;
    REST_PT   = a Portuguese municipality outside the 17-municipality AMP.

The population universe excludes people still living in the same municipality
and moves from abroad. There is exactly one structural zero, PORTO -> PORTO.
Origin-group labels are *research delivery labels*, not official INE codes.
No person-level records, inferred moves, or unreviewed output uploads.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from extract_commuting import municipality_codes_from_panel
from residential_identifiability import DestinationMargins, load_margins
from residential_od_intake import (
    GroupBounds,
    ODCell,
    REFERENCE_END,
    REFERENCE_START,
    _bounds_for_group,
    amp_codes,
    load_official_destination_margins,
    MUNICIPAL_CSV_SHA256,
)

PORTO_GROUP = "PORTO"
OTHER_AMP_GROUP = "OTHER_AMP"
REST_PT_GROUP = "REST_PT"
ORIGIN_GROUPS = (PORTO_GROUP, OTHER_AMP_GROUP, REST_PT_GROUP)
CSV_FIELDS = ("origin_group", "destination_dico", "count", "disclosure_status")
CONTRACT_VERSION = "census2021_residential_od_amp_grouped_v1"
ORIGIN_SCOPE = "PORTO_OTHER_AMP_REST_PT"
POPULATION_UNIVERSE = (
    "2021 usual residents with previous residence in another Portuguese municipality"
)


def read_metadata(path: Path, *, source_bytes: bytes) -> dict[str, Any]:
    """Validate a declared release contract and exact user-supplied CSV bytes.

    Metadata and hashes establish consistency, not independent INE
    authenticity. Official citation, licence and release must be checked
    before results are published.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Grouped residential OD metadata must be an object")

    expected: dict[str, str | bool] = {
        "contract_version": CONTRACT_VERSION,
        "publisher": "INE",
        "reference_start": REFERENCE_START,
        "census_reference": REFERENCE_END,
        "population_universe": POPULATION_UNIVERSE,
        "origin_scope": ORIGIN_SCOPE,
        "destination_scope": "AMP17",
        "unit": "persons",
        "domestic_previous_residence_only": True,
        "origin_grouping_excludes_destination_municipality": True,
    }
    for field, value in expected.items():
        current: object = raw.get(field)
        if type(current) is not type(value) or current != value:
            raise ValueError(f"Incorrect grouped residential OD metadata: {field}")

    for field in ("source_title", "source_citation", "license", "disclosure_policy"):
        value = raw.get(field)
        if (not isinstance(value, str) or not value.strip()
                or "<" in value or ">" in value):
            raise ValueError(f"Missing or placeholder grouped residential OD source field: {field}")

    digest = hashlib.sha256(source_bytes).hexdigest()
    if raw.get("source_csv_sha256") != digest:
        raise ValueError("Grouped residential OD CSV SHA-256 differs from metadata")
    return raw


def read_cells(path: Path, *, codes: Sequence[str]) -> list[ODCell]:
    """Parse 51 unique group/destination cells with no imputed suppressions."""
    destinations = set(codes)
    if len(codes) != 17 or len(destinations) != 17 or "1312" not in destinations:
        raise ValueError("Expected the complete 17-municipality AMP geography")

    expected = {(origin, destination)
                for origin in ORIGIN_GROUPS for destination in destinations}
    records: dict[tuple[str, str], ODCell] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError("Unexpected grouped residential OD schema; personal fields forbidden")
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed grouped residential OD row {line}")
            origin, destination = row["origin_group"], row["destination_dico"]
            key = (origin, destination)
            if key not in expected:
                raise ValueError(f"Unknown grouped OD origin/destination at row {line}")
            if key in records:
                raise ValueError(f"Duplicate grouped OD cell at row {line}")

            raw_count, status = row["count"], row["disclosure_status"]
            if key == (PORTO_GROUP, "1312"):
                if status != "structural_zero" or raw_count != "0":
                    raise ValueError("Porto-to-Porto grouped OD cell must be structural zero")
                count: int | None = 0
            elif status == "structural_zero":
                raise ValueError("Off-diagonal grouped OD cells cannot be structural zeros")
            elif status == "suppressed":
                if raw_count != "":
                    raise ValueError("Suppressed grouped OD count must be blank")
                count = None
            elif status == "observed":
                if not re.fullmatch(r"0|[1-9][0-9]*", raw_count):
                    raise ValueError(f"Invalid canonical grouped OD integer at row {line}")
                count = int(raw_count)
            else:
                raise ValueError(f"Unknown grouped OD disclosure status at row {line}")
            records[key] = ODCell(origin, destination, count, status)

    if set(records) != expected:
        raise ValueError(f"Incomplete 3x17 grouped residential OD grid: "
                         f"{len(expected - set(records))} missing cells")
    return [records[key] for key in sorted(records)]


def audit(
    cells: Sequence[ODCell], *,
    codes: Sequence[str],
    margins: DestinationMargins,
    municipal_margins: Mapping[str, int],
    metadata: Mapping[str, Any],
) -> dict[str, object]:
    """Derive sharp grouped Porto-flow bounds using all 17 source margins.

    Destination constraints are independent. Porto flows to different
    destinations therefore sum their individually sharp intervals; no
    suppressed residual can be borrowed from another destination.
    """
    destinations = set(codes)
    if (
        len(codes) != 17 or len(destinations) != 17 or "1312" not in destinations
        or set(municipal_margins) != destinations
        or any(type(value) is not int or value < 0 for value in municipal_margins.values())
        or municipal_margins["1312"] != margins.porto
        or sum(municipal_margins.values()) != margins.amp
    ):
        raise ValueError("Incomplete or inconsistent official AMP destination margins")

    by_destination: dict[str, list[ODCell]] = {code: [] for code in codes}
    keys: set[tuple[str, str]] = set()
    for cell in cells:
        key = (cell.origin, cell.destination)
        if (cell.destination not in destinations or cell.origin not in ORIGIN_GROUPS
                or key in keys):
            raise ValueError("Unknown or duplicate grouped OD cell")
        by_destination[cell.destination].append(cell)
        keys.add(key)

    expected_keys = {(origin, destination)
                     for origin in ORIGIN_GROUPS for destination in destinations}
    if keys != expected_keys:
        raise ValueError("Grouped residential OD audit requires all 51 cells")

    names = municipality_codes_from_panel()
    outbound_lower = outbound_upper = 0
    inbound: GroupBounds | None = None
    by_municipality: list[dict[str, str | int]] = []
    for destination in sorted(destinations):
        rows = by_destination[destination]
        try:
            bound = _bounds_for_group(
                rows,
                margin=municipal_margins[destination],
                target_origin=(
                    {OTHER_AMP_GROUP} if destination == "1312" else {PORTO_GROUP}
                ),
            )
        except ValueError as exc:
            raise ValueError(
                f"Grouped OD destination {destination} fails published municipal margin: {exc}"
            ) from exc
        if destination == "1312":
            inbound = bound
        else:
            outbound_lower += bound.lower
            outbound_upper += bound.upper
            by_municipality.append({
                "destination_dico": destination,
                "destination_municipality": names[destination],
                "official_other_municipality_residents_2021": municipal_margins[destination],
                "from_porto_lower": bound.lower,
                "from_porto_upper": bound.upper,
            })
    if inbound is None or len(by_municipality) != 16:
        raise ValueError("Incomplete grouped Porto residential exchange")

    outward = GroupBounds(outbound_lower, outbound_upper)
    return {
        "evidence_class": "future_grouped_census_residential_od_validation_not_causal",
        "reference_start": REFERENCE_START,
        "census_reference": REFERENCE_END,
        "municipalities": 17,
        "origin_groups": list(ORIGIN_GROUPS),
        "cells": len(cells),
        "suppressed_cells": sum(cell.status == "suppressed" for cell in cells),
        "source": {
            "claimed_publisher": metadata["publisher"],
            "title": metadata["source_title"],
            "citation": metadata["source_citation"],
            "license": metadata["license"],
            "source_csv_sha256": metadata["source_csv_sha256"],
            "independently_authenticated_as_ine": False,
        },
        "official_destination_constraints": {
            "indicator": "0011631",
            "municipalities_validated_individually": 17,
            "source_derived_csv_sha256": MUNICIPAL_CSV_SHA256,
            "porto_count": margins.porto,
            "other_amp_destinations_total": margins.rest_amp,
            "whole_amp_count": margins.amp,
        },
        "porto_origin_by_other_amp_destination_bounds": by_municipality,
        "porto_to_other_amp_bounds": asdict(outward),
        "other_amp_to_porto_bounds": asdict(inbound),
        "net_outward_porto_to_other_amp_bounds": {
            "lower": outward.lower - inbound.upper,
            "upper": outward.upper - inbound.lower,
        },
        "net_direction_identified": (
            outward.lower > inbound.upper or
            outward.upper < inbound.lower or
            (outward.lower == outward.upper == inbound.lower == inbound.upper)
        ),
        "caveats": [
            "The grouped release is not available in the public research repository; tests use synthetic OD counts only.",
            "A declared INE publisher and SHA-256 do not independently authenticate a supplied release; verify authorization and licence.",
            "OTHER_AMP excludes the destination municipality itself, because Census category 33 counts previous residence in ANOTHER municipality.",
            "This is a retrospective 2019-to-2021 comparison of 2021 residents, not annual departures, moving motives, or a housing-price treatment effect.",
            "Suppressed values are bounded by their own independently verified destination totals and are never imputed as zero.",
        ],
    }


def run(source_csv: Path, metadata_json: Path, output_json: Path) -> dict[str, object]:
    """Write deterministic aggregate diagnostics for an authorized grouped release."""
    source_bytes = source_csv.read_bytes()
    metadata = read_metadata(metadata_json, source_bytes=source_bytes)
    codes = amp_codes()
    result = audit(
        read_cells(source_csv, codes=codes),
        codes=codes,
        margins=load_margins(),
        municipal_margins=load_official_destination_margins(),
        metadata=metadata,
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point; no external source is fetched by this script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.source_csv, args.metadata_json, args.output_json)
    print(json.dumps(result["net_outward_porto_to_other_amp_bounds"], sort_keys=True))


if __name__ == "__main__":
    main()
