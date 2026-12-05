"""Aggregate public 2019 manufactured-home applications and originations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from openpyxl import load_workbook

from acquire import CACHE, LAR_MEMBER, SOURCES, lar_header, lar_stream, lender_sheet, verify

CATEGORIES = ("home_and_land", "chattel", "unknown_collateral")
PRICE_FIELDS = ("interest_rate", "rate_spread", "income", "loan_amount", "loan_term")


def number(value: str, *, positive: bool = False) -> float | None:
    """Parse a finite numeric value without turning missing codes into zero."""
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(result) or (positive and result <= 0):
        return None
    return result


def normalized_name(value: str) -> str:
    """Normalize names only for candidate identification, never ownership proof."""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


@dataclass(frozen=True)
class Lender:
    """Public institution fields; ORG is a publisher-estimated group."""

    name: str
    org: str | None
    org_name: str


def load_lenders(path: Path, year: int = 2019) -> dict[str, Lender]:
    """Read required columns only and reject ambiguous same-year LEI mappings."""
    sheet_name, indices = lender_sheet(path)
    result: dict[str, Lender] = {}
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            for row in workbook[sheet_name].iter_rows(min_row=2, values_only=True):
                value = row[indices["YEAR"]]
                if value is None or str(value).strip() == "":
                    continue
                try:
                    row_year = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("Invalid lender YEAR") from exc
                if row_year != year:
                    continue

                def get(field_name: str) -> str:
                    value = row[indices[field_name]]
                    return str(value).strip() if value is not None else ""

                lei = get("LEI").upper()
                if not re.fullmatch(r"[A-Z0-9]{20}", lei):
                    raise ValueError("Invalid lender LEI")
                if lei in result:
                    raise ValueError(f"Duplicate lender-year LEI: {lei}")
                raw_org = get("ORG")
                numeric_org = number(raw_org)
                org = (
                    str(int(numeric_org)) if numeric_org is not None
                    and numeric_org != 0 and numeric_org.is_integer() else None
                )
                result[lei] = Lender(get("NAMET"), org, get("NAMEOR"))
        finally:
            workbook.close()
    if not result:
        raise ValueError("No matching lender-year rows")
    return result


def collateral(row: dict[str, str]) -> str:
    """Use reported secured property type, not assumptions about legal title."""
    return {"1": "home_and_land", "2": "chattel"}.get(
        row["manufactured_home_secured_property_type"], "unknown_collateral"
    )


def fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class Group:
    """Maintain counts and originations-only numeric samples."""

    actions: Counter[str] = field(default_factory=Counter)
    values: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, row: dict[str, str]) -> None:
        action = row["action_taken"]
        self.actions[action] += 1
        if action != "1":
            return
        for key in PRICE_FIELDS:
            value = number(row[key], positive=key in {"loan_amount", "loan_term"})
            if value is not None:
                self.values[key].append(value)

    def report(self) -> dict:
        decided = sum(self.actions[k] for k in ("1", "2", "3"))
        return {
            "records": sum(self.actions.values()),
            "action_counts": dict(sorted(self.actions.items())),
            "originations": self.actions["1"],
            "decided_applications": decided,
            "denied": self.actions["3"],
            "denial_fraction_decided": fraction(self.actions["3"], decided),
            "originated_numeric": {
                key: {"n": len(self.values[key]),
                      "median": median(self.values[key]) if self.values[key] else None}
                for key in PRICE_FIELDS
            },
        }


def hhi(counts: Counter[str]) -> float | None:
    """Compute HHI in conventional 0–10,000 units."""
    total = sum(counts.values())
    if not total:
        return None
    return 10_000 * sum((count / total) ** 2 for count in counts.values())


def analyze(
    path: Path, lenders: dict[str, Lender], *,
    archive_member: str = LAR_MEMBER, archive_delimiter: str = "|",
    source_scope: str | None = None,
) -> dict:
    """Validate all input rows and aggregate the prespecified pilot populations."""
    aliases = lar_header(
        path, archive_member=archive_member, archive_delimiter=archive_delimiter
    )
    flow: Counter[str] = Counter()
    broad: Counter[str] = Counter()
    filers: Counter[str] = Counter()
    orgs: Counter[str] = Counter()
    lender_candidates: Counter[str] = Counter()
    candidate_ids: dict[str, set[str]] = defaultdict(set)
    groups = {name: Group() for name in CATEGORIES}
    landowners = {name: Group() for name in CATEGORIES}
    unknown_flags: Counter[str] = Counter()
    with lar_stream(
        path, archive_member=archive_member, archive_delimiter=archive_delimiter
    ) as (stream, delimiter):
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader)
        year_index = header.index("activity_year")
        construction_index = header.index("construction_method")
        for values in reader:
            if len(values) != len(header):
                raise ValueError(f"Malformed LAR row {reader.line_num}")
            if values[year_index] != "2019":
                raise ValueError(f"Unexpected year at row {reader.line_num}")
            construction = values[construction_index]
            if construction not in {"1", "2"}:
                raise ValueError(f"Unexpected construction method at row {reader.line_num}")
            flow["national_input_records"] += 1
            if construction != "2":
                # Avoid building dictionaries for millions of site-built rows.
                continue
            row = dict(zip(header, values, strict=True))
            if row["action_taken"] not in {"1", "2", "3", "4", "5", "6", "7", "8"}:
                raise ValueError(f"Invalid action code at row {reader.line_num}")
            flow["input_records"] += 1
            if row["loan_purpose"] != "1":
                continue
            flow["home_purchase"] += 1
            category = collateral(row)
            if row["action_taken"] == "1":
                broad[category] += 1
            if row["occupancy_type"] != "1" or row["lien_status"] != "1" or row["total_units"] != "1":
                continue
            flow["principal_first_lien_one_unit"] += 1
            flags = {
                "reverse": row["reverse_mortgage"],
                "open_end": row[aliases["open_end"]],
                "business": row["business_or_commercial_purpose"],
            }
            if "1" in flags.values():
                flow["excluded_known_nonstandard"] += 1
                continue
            if any(value != "2" for value in flags.values()):
                flow["excluded_uncertain_nonstandard"] += 1
                for key, value in flags.items():
                    if value != "2":
                        unknown_flags[key] += 1
                continue
            flow["primary_records"] += 1
            groups[category].add(row)
            if row["manufactured_home_land_property_interest"] == "1":
                landowners[category].add(row)
            if row["action_taken"] != "1" or category != "chattel":
                continue
            lei = row["lei"].strip().upper()
            if not re.fullmatch(r"[A-Z0-9]{20}", lei):
                raise ValueError(f"Invalid originated chattel LEI at row {reader.line_num}")
            filers[lei] += 1
            lender = lenders.get(lei)
            if lender is not None:
                flow["chattel_lender_matched"] += 1
            if lender is not None and lender.org is not None:
                flow["chattel_org_matched"] += 1
                orgs["org:" + lender.org] += 1
            else:
                orgs["filer:" + lei] += 1
            if lender is not None:
                name = normalized_name(lender.name)
                # NAMET has a documented 30-character limit.
                for prefix, label in (("VANDERBILTMORTGAGE", "vanderbilt_candidate"),
                                      ("21STMORTGAGE", "21st_mortgage_candidate")):
                    if name.startswith(prefix):
                        lender_candidates[label] += 1
                        candidate_ids[label].add(lei)
    if not flow["input_records"] or not flow["primary_records"]:
        raise ValueError("Empty input or primary population")
    if not filers or not groups["home_and_land"].actions["1"]:
        raise ValueError("Missing either primary financing category")
    chattel = broad["chattel"]
    known = chattel + broad["home_and_land"]
    total = sum(broad.values())
    chattel_primary = sum(filers.values())
    return {
        "activity_year": 2019,
        "source_scope": source_scope or (
            "2019 three-year national public LAR; construction method 2 selected locally"
            if path.suffix.lower() == ".zip"
            else "local CSV fixture; construction method 2 selected locally"
        ),
        "population_flow": dict(sorted(flow.items())),
        "uncertain_flag_counts_nonexclusive": dict(sorted(unknown_flags.items())),
        "primary_by_collateral": {k: v.report() for k, v in groups.items()},
        "direct_landowners_by_collateral": {k: v.report() for k, v in landowners.items()},
        "broad_purchase_originations": {
            "counts": {k: broad[k] for k in CATEGORIES},
            "chattel_fraction_known_collateral": fraction(chattel, known),
            "chattel_fraction_all": fraction(chattel, total),
            "cfpb_published_approx_fraction": 0.42,
            "comparison_note": "Approximate published benchmark; vintage/population may differ",
        },
        "primary_chattel_concentration": {
            "originations": chattel_primary,
            "filer_count": len(filers),
            "estimated_org_or_filer_count": len(orgs),
            "filer_hhi": hhi(filers),
            "estimated_org_with_filer_fallback_hhi": hhi(orgs),
            "lender_match_fraction": fraction(flow["chattel_lender_matched"], chattel_primary),
            "org_match_fraction": fraction(flow["chattel_org_matched"], chattel_primary),
            "candidate_name_matches_not_verified_ownership": {
                k: {"lei_count": len(candidate_ids[k]), "originations": lender_candidates[k],
                    "share": fraction(lender_candidates[k], chattel_primary)}
                for k in ("vanderbilt_candidate", "21st_mortgage_candidate")
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    receipts = [verify(args.cache, source) for source in SOURCES]
    result = analyze(args.cache / SOURCES[0].filename, load_lenders(args.cache / SOURCES[1].filename))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("pilot.json", result), ("source-receipts.json", receipts)):
        (args.output / name).write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
