"""Run the 2019 pilot offline using operator-reviewed, hash-pinned local inputs."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from acquire import LAR_MEMBER, SOURCES, lar_header, sha256_file, validate_file
from analysis import analyze, load_lenders

ARCHIVED_URL = (
    "https://www.datalumos.org/datalumos/project/234943/version/V1/view?"
    "path=%2Fdatalumos%2F234943%2Ffcr%3Aversions%2FV1"
    "%2FHDMA-public-data--starting-in-2017-%2Fdata"
    "%2Fdynamic---retrieved-2-27-25%2F2019_lar.zip&type=file"
)


@dataclass(frozen=True)
class LocalInput:
    """An explicitly reviewed source and original local file."""

    path: Path
    sha256: str
    retrieved: date

    def receipt(self, *, url: str, release: str, max_bytes: int) -> dict:
        """Check exact bytes before returning path-free provenance."""
        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.sha256):
            raise ValueError("Expected a complete SHA-256 hex digest")
        if self.retrieved > date.today():
            raise ValueError("Retrieval date cannot be in the future")
        size = self.path.stat().st_size
        if not 0 < size <= max_bytes:
            raise ValueError("Local input exceeds source bounds or is empty")
        digest = sha256_file(self.path)
        if digest != self.sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {self.path.name}")
        return {
            "url": url,
            "release": release,
            "operator_retrieved_date": self.retrieved.isoformat(),
            "bytes": size,
            "sha256": digest,
            "acquisition_mode": "operator-reviewed local file",
        }


def local_run(
    lar: LocalInput, lenders: LocalInput, *, lar_source: str,
    member: str, format_name: str, output: Path, reviewed: bool,
) -> dict:
    """Validate explicit vintage, archive and workbook; write aggregate evidence only."""
    if not reviewed:
        raise ValueError("Operator review of source, terms, vintage and hashes is required")
    if lar.path.suffix.lower() != ".zip" or lenders.path.suffix.lower() != ".xlsx":
        raise ValueError("Provide the original LAR ZIP and Avery XLSX")
    if format_name not in {"pipe", "csv"} or not member:
        raise ValueError("Specify the reviewed member name and pipe/csv format")
    if lar_source == "official-static":
        if member != LAR_MEMBER or format_name != "pipe":
            raise ValueError("Static source requires its documented pipe-delimited member")
        url, release = SOURCES[0].url, SOURCES[0].release
    elif lar_source == "datalumos-dynamic":
        url = ARCHIVED_URL
        release = "2019 dynamic national LAR; DataLumos E234943V1, captured 2025-02-27"
    else:
        raise ValueError("Unknown LAR source/vintage")
    delimiter = "|" if format_name == "pipe" else ","
    lar_receipt = lar.receipt(url=url, release=release, max_bytes=SOURCES[0].max_bytes)
    lender_receipt = lenders.receipt(
        url=SOURCES[1].url, release=SOURCES[1].release, max_bytes=SOURCES[1].max_bytes
    )
    lar_receipt.update({"source_variant": lar_source, "archive_member": member,
                        "archive_format": format_name})
    lar_header(lar.path, archive_member=member, archive_delimiter=delimiter)
    validate_file(lenders.path, SOURCES[1])
    result = analyze(
        lar.path, load_lenders(lenders.path), archive_member=member,
        archive_delimiter=delimiter,
        source_scope=release + "; construction method 2 selected locally",
    )
    # Guard against accidentally passing a filtered or tiny sample as national.
    # The operator must still compare the count to the matching release.
    flow = result["population_flow"]
    if flow["national_input_records"] < 1_000_000 or (
        flow["national_input_records"] <= flow["input_records"]
    ):
        raise ValueError("Input does not resemble a full national LAR; review coverage")
    # Ensure no local input changed during processing.
    if sha256_file(lar.path) != lar_receipt["sha256"] or (
        sha256_file(lenders.path) != lender_receipt["sha256"]
    ):
        raise ValueError("Source changed during analysis")
    result["source_variant"] = lar_source
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in (("pilot.json", result),
                          ("source-receipts.json", [lar_receipt, lender_receipt])):
        (output / name).write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lar", required=True, type=Path)
    parser.add_argument("--lar-source", required=True, choices=["official-static", "datalumos-dynamic"])
    parser.add_argument("--lar-member", required=True)
    parser.add_argument("--lar-format", required=True, choices=["pipe", "csv"])
    parser.add_argument("--lar-sha256", required=True)
    parser.add_argument("--lar-retrieved", required=True, type=date.fromisoformat)
    parser.add_argument("--lenders", required=True, type=Path)
    parser.add_argument("--lenders-sha256", required=True)
    parser.add_argument("--lenders-retrieved", required=True, type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reviewed-inputs", action="store_true", required=True)
    args = parser.parse_args()
    result = local_run(
        LocalInput(args.lar, args.lar_sha256, args.lar_retrieved),
        LocalInput(args.lenders, args.lenders_sha256, args.lenders_retrieved),
        lar_source=args.lar_source, member=args.lar_member,
        format_name=args.lar_format, output=args.output, reviewed=args.reviewed_inputs,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
