"""Acquire and structurally audit the corrected Rozado aggregate CSV.

Run without model APIs or external Python packages. No research scores are
calculated until the publisher's table layout and instrument scales are known.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Final

HERE: Final[Path] = Path(__file__).resolve().parent
CACHE: Final[Path] = HERE / ".cache"
FILENAME: Final[str] = "tabulated_results_v2.csv"
DOI: Final[str] = "10.5281/zenodo.22822259"
URL: Final[str] = (
    "https://zenodo.org/records/22822259/files/"
    "tabulated_results_v2.csv?download=1"
)
EXPECTED_MD5: Final[str] = "ab2669db6a71f1c6984ba907495c7c06"
MAX_BYTES: Final[int] = 2 * 1024 * 1024


def verify(body: bytes, expected_md5: str = EXPECTED_MD5) -> str:
    """Check publisher identity and return independently computed SHA-256."""
    if not isinstance(body, bytes):
        raise TypeError("body must be bytes")
    if not body or len(body) > MAX_BYTES:
        raise ValueError("CSV is empty or exceeds the size limit")
    # MD5 is the publisher's historical identifier, not a security guarantee.
    actual = hashlib.md5(body, usedforsecurity=False).hexdigest()
    if actual != expected_md5:
        raise ValueError(f"MD5 mismatch: {actual} != {expected_md5}")
    return hashlib.sha256(body).hexdigest()


def acquire(destination: Path) -> bytes:
    """Reuse a verified cache or fetch the immutable versioned source."""
    if destination.exists():
        if destination.stat().st_size <= MAX_BYTES:
            body = destination.read_bytes()
            try:
                verify(body)
            except ValueError:
                pass  # Replace a corrupt cache only with verified data.
            else:
                return body

    request = urllib.request.Request(
        URL, headers={"User-Agent": "Medium-Blog reproducibility research"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read(MAX_BYTES + 1)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
            continue
        verify(body)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(body)
        temporary.replace(destination)
        return body
    raise RuntimeError("Download attempts exhausted")


def inspect_csv(body: bytes) -> dict[str, object]:
    """Describe the CSV layout without assuming a particular research schema.

    The first nonempty record is only a candidate header. Preserve record
    widths to detect ragged tables and multi-row header layouts.
    """
    if not isinstance(body, bytes):
        raise TypeError("body must be bytes")
    text = body.decode("utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(text[:16384], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = [
        row
        for row in csv.reader(io.StringIO(text, newline=""), dialect, strict=True)
        if any(cell.strip() for cell in row)
    ]
    if len(rows) < 2:
        raise ValueError("Expected at least two nonempty CSV records")

    header = rows[0]
    records = rows[1:]
    widths = Counter(len(row) for row in records)
    missing = [
        sum(index >= len(row) or not row[index].strip() for row in records)
        for index in range(len(header))
    ]
    return {
        "delimiter": dialect.delimiter,
        "candidate_header": header,
        "header_verified": False,
        "candidate_header_width": len(header),
        "duplicate_candidate_header_fields": sorted(
            field for field, count in Counter(header).items() if count > 1
        ),
        "records_after_first": len(records),
        "record_width_counts": {str(k): widths[k] for k in sorted(widths)},
        "blank_or_absent_cells_by_column": missing,
        "rectangular": set(widths) == {len(header)},
    }


def main() -> None:
    """Write a reproducible structural audit, never the source observations."""
    body = acquire(CACHE / FILENAME)
    report = {
        "doi": DOI,
        "source_url": URL,
        "filename": FILENAME,
        "bytes": len(body),
        "publisher_md5": EXPECTED_MD5,
        "sha256": verify(body),
        "structure": inspect_csv(body),
    }
    output = CACHE / "audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
