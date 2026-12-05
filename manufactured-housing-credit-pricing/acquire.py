"""Acquire and verify public HMDA pilot inputs without storing raw data in Git."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO
from urllib.error import HTTPError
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
LAR_MEMBER = "2019_public_lar_three_year_pipe.txt"
MAX_LAR_UNCOMPRESSED_BYTES = 16 * 1024 * BLOCK_SIZE


@dataclass(frozen=True)
class Source:
    """A publisher-documented acquisition route and advertised release."""

    filename: str
    url: str
    release: str
    max_bytes: int


SOURCES = (
    Source(
        "2019_public_lar_three_year_pipe.zip",
        # Current production host and path from the CFPB HMDA frontend.
        # See README for the pinned frontend configuration and release definition.
        "https://files.ffiec.cfpb.gov/static-data/three-year/2019/"
        "2019_public_lar_three_year_pipe.zip",
        "2019 three-year national LAR; advertised freeze 2022-12-31",
        2048 * BLOCK_SIZE,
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


@contextmanager
def lar_stream(
    path: Path, *, archive: bool | None = None,
    archive_member: str = LAR_MEMBER, archive_delimiter: str = "|",
) -> Iterator[tuple[TextIO, str]]:
    """Read the exact publisher archive member without extracting raw records.

    Plain CSV is supported for small offline fixtures. Explicit archive=True
    validates newly downloaded temporary files that do not yet have a suffix.
    """
    is_archive = path.suffix.lower() == ".zip" if archive is None else archive
    if not is_archive:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield stream, ","
        return
    if archive_delimiter not in {"|", ","}:
        raise ValueError("Unsupported LAR delimiter")
    with zipfile.ZipFile(path) as zipped:
        members = [member for member in zipped.infolist() if member.filename == archive_member]
        if len(members) != 1:
            raise ValueError(f"Expected exactly one {archive_member} in LAR archive")
        member = members[0]
        if member.is_dir() or not 0 < member.file_size <= MAX_LAR_UNCOMPRESSED_BYTES:
            raise ValueError("Invalid LAR archive member size")
        # No archive extraction; reading to EOF in analysis checks the ZIP CRC.
        with zipped.open(member) as binary, io.TextIOWrapper(
            binary, encoding="utf-8-sig", newline=""
        ) as stream:
            yield stream, archive_delimiter


def lar_header(
    path: Path, *, archive: bool | None = None,
    archive_member: str = LAR_MEMBER, archive_delimiter: str = "|",
) -> dict[str, str]:
    """Validate the public LAR header and normalize its open-end alias."""
    with lar_stream(
        path, archive=archive, archive_member=archive_member,
        archive_delimiter=archive_delimiter,
    ) as (stream, delimiter):
        columns = next(csv.reader(stream, delimiter=delimiter), [])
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
    if source.filename.endswith(".zip"):
        lar_header(path, archive=True)
    elif source.filename.endswith(".csv"):
        lar_header(path, archive=False)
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
        if source.filename.endswith(".zip"):
            receipt["archive_member"] = LAR_MEMBER
        receipt_temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # A partial publication fails closed on subsequent verification.
        if path.exists() or receipt_file.exists():
            raise FileExistsError("Concurrent writer detected; use one cache writer")
        temp.replace(path)
        receipt_temp.replace(receipt_file)
        return verify(cache, source)
    except HTTPError as exc:
        # Preserve provider status and asset identity; do not retry access denial.
        raise RuntimeError(
            f"{source.filename}: HTTP {exc.code} from {source.url}"
        ) from exc
    finally:
        temp.unlink(missing_ok=True)
        receipt_temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    for source in SOURCES:
        print(f"Acquiring or verifying {source.filename}: {source.url}", flush=True)
        result = acquire(args.cache, source, live=args.live)
        print(f"{source.filename}: {result['bytes']} bytes; SHA-256 {result['sha256']}")


if __name__ == "__main__":
    main()
