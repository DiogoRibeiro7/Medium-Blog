"""Acquire and verify public HMDA pilot inputs without storing raw data in Git."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from openpyxl import load_workbook

CACHE = Path(".cache")
LAR_FIELDS = frozenset({
    "activity_year", "lei", "action_taken", "construction_method",
    "loan_purpose", "occupancy_type", "lien_status", "total_units",
    "reverse_mortgage", "business_or_commercial_purpose",
    "manufactured_home_secured_property_type",
    "manufactured_home_land_property_interest", "interest_rate",
    "rate_spread", "loan_amount", "income", "loan_term",
    "debt_to_income_ratio", "combined_loan_to_value_ratio",
    "state_code", "county_code",
})
LENDER_FIELDS = frozenset({"YEAR", "LEI", "NAMET", "ORG", "NAMEOR"})
BLOCK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class Source:
    """A publisher-documented acquisition route and advertised release."""

    filename: str
    url: str
    release: str
    max_bytes: int


SOURCES = (
    Source(
        "hmda-2019-manufactured.csv",
        "https://ffiec.cfpb.gov/v2/data-browser-api/view/nationwide/csv"
        "?years=2019&construction_methods=2",
        "2019 three-year browser dataset; advertised freeze 2022-12-31",
        600 * BLOCK_SIZE,
    ),
    Source(
        "avery-2018-2025.xlsx",
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
        "hmda/hmda-2018-present.xlsx",
        "2018–2025 Avery File; advertised version 2026-07-15",
        100 * BLOCK_SIZE,
    ),
)


def sha256_file(path: Path) -> str:
    """Compute a streamed SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lar_header(path: Path) -> dict[str, str]:
    """Validate a CSV header and normalize the documented open-end alias."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate LAR columns")
    missing = LAR_FIELDS.difference(columns)
    aliases = {"open-end_line_of_credit", "open_end_line_of_credit"} & set(columns)
    if missing or len(aliases) != 1:
        raise ValueError(f"Unexpected LAR header; missing {sorted(missing)}, open-end={aliases}")
    return {"open_end": aliases.pop()}


def lender_sheet(path: Path) -> tuple[str, dict[str, int]]:
    """Locate exactly one worksheet containing all required lender columns."""
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            candidates = []
            for sheet in workbook.worksheets:
                row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), ())
                columns = [str(x).strip().upper() if x is not None else "" for x in row]
                if LENDER_FIELDS <= set(columns):
                    if any(columns.count(field) != 1 for field in LENDER_FIELDS):
                        raise ValueError("Duplicate required lender columns")
                    candidates.append((sheet.title, {field: columns.index(field) for field in LENDER_FIELDS}))
            if len(candidates) != 1:
                raise ValueError("Expected exactly one lender sheet with documented header")
            return candidates[0]
        finally:
            workbook.close()


def validate_file(path: Path, source: Source) -> None:
    """Check size and expected format; full row validation is in analysis.py."""
    if not 0 < path.stat().st_size <= source.max_bytes:
        raise ValueError(f"Invalid source size: {source.filename}")
    if source.filename.endswith(".csv"):
        lar_header(path)
    else:
        lender_sheet(path)


def receipt_path(cache: Path, source: Source) -> Path:
    return cache / (source.filename + ".receipt.json")


def verify(cache: Path, source: Source) -> dict:
    """Fail closed on mismatched URL, release, byte count or digest."""
    path = cache / source.filename
    receipt = json.loads(receipt_path(cache, source).read_text(encoding="utf-8"))
    if (
        receipt["url"] != source.url or receipt["advertised_release"] != source.release
        or receipt["filename"] != source.filename or receipt["bytes"] != path.stat().st_size
        or receipt["sha256"] != sha256_file(path)
    ):
        raise ValueError(f"Cache integrity or source identity mismatch: {path}")
    validate_file(path, source)
    return receipt


def acquire(cache: Path, source: Source, *, live: bool = False) -> dict:
    """Reuse verified bytes, or explicitly stream one bounded HTTPS download."""
    cache.mkdir(parents=True, exist_ok=True)
    path, receipt_file = cache / source.filename, receipt_path(cache, source)
    if path.exists() or receipt_file.exists():
        return verify(cache, source)
    if not live:
        raise FileNotFoundError(f"No verified cache for {source.filename}; use --live after source review")
    fd, name = tempfile.mkstemp(dir=cache, prefix=".download-")
    temp = Path(name)
    receipt_temp = temp.with_suffix(".json")
    try:
        count = 0
        request = Request(source.url, headers={
            "User-Agent": "Reproducible manufactured housing research/1.0",
            "Accept-Encoding": "identity",
        })
        with os.fdopen(fd, "wb") as target, urlopen(request, timeout=180) as response:
            final = urlparse(response.geturl())
            if final.scheme != "https" or final.hostname != urlparse(source.url).hostname:
                raise ValueError("Unexpected redirect; review publisher source URL")
            if response.status != 200 or "text/html" in response.headers.get("Content-Type", "").lower():
                raise ValueError("Unexpected source response")
            declared = response.headers.get("Content-Length")
            if declared and int(declared) > source.max_bytes:
                raise ValueError("Source exceeds download budget")
            while chunk := response.read(BLOCK_SIZE):
                count += len(chunk)
                if count > source.max_bytes:
                    raise ValueError("Source exceeds download budget")
                target.write(chunk)
            if declared and count != int(declared):
                raise ValueError("Truncated response")
            receipt = {
                "filename": source.filename,
                "url": source.url,
                "final_url": response.geturl(),
                "advertised_release": source.release,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "content_type": response.headers.get("Content-Type"),
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
                "bytes": count,
                "sha256": sha256_file(temp),
            }
        validate_file(temp, source)
        receipt_temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # A partial publication fails closed on subsequent verification.
        if path.exists() or receipt_file.exists():
            raise FileExistsError("Concurrent writer detected; use one cache writer")
        temp.replace(path)
        receipt_temp.replace(receipt_file)
        return verify(cache, source)
    finally:
        temp.unlink(missing_ok=True)
        receipt_temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    for source in SOURCES:
        result = acquire(args.cache, source, live=args.live)
        print(f"{source.filename}: {result['bytes']} bytes; SHA-256 {result['sha256']}")


if __name__ == "__main__":
    main()
