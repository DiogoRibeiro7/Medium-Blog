"""Acquire, verify and parse the Chapel Hill Expert Survey trend file.

The file is the official CHES Europe trend release, 1999-2024 (CSV V2). It is
recorded in the DiogoRibeiro7/data registry as the external reference
``ches-europe-trend-1999-2024``. Its redistribution terms are unresolved, so
the CSV is downloaded into an ignored local cache, checked against the
SHA-256 recorded in the registry, and never committed or uploaded.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Final

HERE: Final[Path] = Path(__file__).resolve().parent
CACHE: Final[Path] = HERE / ".cache"
FILENAME: Final[str] = "1999-2024_CHES_dataset_meansV2.csv"
URL: Final[str] = (
    "https://github.com/chesdata/chesdata.github.io/releases/download/ches-trend/1999-2024_CHES_dataset_meansV2.csv"
)
DOI: Final[str] = "10.1016/j.electstud.2025.102981"
# Same digest as the registry record and the llm-spending-centre consumer.
SHA256: Final[str] = "254384ab9f542bbaa62ec7e0dc36f2d0cc0471629c2c9587d0ecaed34914a033"
EXPECTED_BYTES: Final[int] = 634_466
MAX_BYTES: Final[int] = 16 * 1024 * 1024
WAVES: Final[tuple[int, ...]] = (1999, 2002, 2006, 2010, 2014, 2019, 2024)
MISSING: Final[frozenset[str]] = frozenset({"", ".", "na", "nan", "n/a", "null"})
REQUIRED: Final[frozenset[str]] = frozenset(
    {"year", "country", "party_id", "party", "family", "vote", "lrgen", "lrecon", "galtan", "immigrate_policy"}
)


@dataclass(frozen=True)
class PartyWave:
    """One party in one CHES wave, on the survey's native 0-10 scales."""

    country: int
    year: int
    party_id: int
    party: str
    family: int | None
    vote: float | None
    lrgen: float | None
    lrecon: float | None
    galtan: float | None
    immigration: float | None


def verify(body: bytes, expected: str = SHA256) -> str:
    """Return the SHA-256 of ``body`` or fail if it is not the pinned file."""
    if not body or len(body) > MAX_BYTES:
        raise ValueError("CHES file is empty or larger than the size limit")
    digest = hashlib.sha256(body).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {digest} != {expected}")
    return digest


def acquire(destination: Path = CACHE / FILENAME) -> bytes:
    """Reuse a verified cached copy or download and verify the pinned file."""
    if destination.exists() and destination.stat().st_size <= MAX_BYTES:
        body = destination.read_bytes()
        try:
            verify(body)
        except ValueError:
            pass  # a corrupt cache is replaced only by verified bytes
        else:
            return body
    request = urllib.request.Request(URL, headers={"User-Agent": "Medium-Blog reproducibility research"})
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
        partial = destination.with_suffix(".part")
        partial.write_bytes(body)
        partial.replace(destination)
        return body
    raise RuntimeError("Download attempts exhausted")


def number(value: str, lower: float, upper: float) -> float | None:
    """Parse a score; absent, non-finite or out-of-range values become None."""
    if value.strip().casefold() in MISSING:
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    if not math.isfinite(result) or not lower <= result <= upper:
        return None
    return result


def integer(value: str) -> int:
    """Parse an identifier stored as an integer or as a whole decimal."""
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"Invalid identifier: {value!r}")
    return int(numeric)


def parse(body: bytes) -> list[PartyWave]:
    """Parse the trend file and reject unknown waves or duplicate party-waves."""
    reader = csv.reader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
    header = [name.strip().casefold() for name in next(reader, [])]
    if len(header) != len(set(header)) or not REQUIRED <= set(header):
        raise ValueError(f"Unexpected CHES schema; missing {sorted(REQUIRED - set(header))}")
    rows: list[PartyWave] = []
    seen: set[tuple[int, int, int]] = set()
    for line, record in enumerate(reader, 2):
        if not any(field.strip() for field in record):
            continue
        if len(record) != len(header):
            raise ValueError(f"Unexpected record width at line {line}")
        row = dict(zip(header, (field.strip() for field in record), strict=True))
        year = integer(row["year"])
        if year not in WAVES:
            raise ValueError(f"Unexpected CHES wave {year} at line {line}")
        key = (integer(row["country"]), year, integer(row["party_id"]))
        if key in seen:
            raise ValueError(f"Duplicate party-wave {key}")
        seen.add(key)
        family = row["family"]
        rows.append(
            PartyWave(
                country=key[0],
                year=year,
                party_id=key[2],
                party=row["party"],
                family=None if family.casefold() in MISSING else integer(family),
                vote=number(row["vote"], 0, 100),
                lrgen=number(row["lrgen"], 0, 10),
                lrecon=number(row["lrecon"], 0, 10),
                galtan=number(row["galtan"], 0, 10),
                immigration=number(row["immigrate_policy"], 0, 10),
            )
        )
    if not rows:
        raise ValueError("No CHES records")
    return rows
