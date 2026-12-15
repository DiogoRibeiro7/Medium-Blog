"""Download every input of house-votes-seats-gerrymandering and check it against the data registry.

    python fetch.py

Five contracts in ``../data_sources/`` pin each file to a commit of the registry
(DiogoRibeiro7/data) with its URL, size and SHA-256:

  us-house-2026-statewide-results.json   statewide House vote and seats, 2026 (canonical)
  us-house-map-drawers-1972-2026.json    who drew each map, 1972-2026 (canonical)
  medsl-us-house-1976-2022.json          MEDSL U.S. House 1976-2022, TidyTuesday mirror (external)
  judgeit-house6311.json                 ICPSR 6311 via the JudgeIt R package, 1972-1974 (external)
  medsl-2024-precinct-returns.json       MEDSL 2024 precinct returns, 51 state files (external)

Each file is saved under ``data/raw/`` (not tracked by git) and every table is rebuilt
from these files at each run. A file already present with the right checksum is not
downloaded again; a file whose size or checksum differs stops the run.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACTS = [
    "us-house-2026-statewide-results",
    "us-house-map-drawers-1972-2026",
    "medsl-us-house-1976-2022",
    "judgeit-house6311",
    "medsl-2024-precinct-returns",
]
DATA = HERE / "data"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def fetch_contract(name: str) -> tuple[int, int]:
    contract = json.loads((HERE.parent / "data_sources" / f"{name}.json").read_text())
    bad = 0
    for f in contract["files"]:
        dest = DATA / f["path"]
        if dest.exists() and dest.stat().st_size == f["bytes"] and sha256(dest.read_bytes()) == f["sha256"]:
            continue
        body = download(f["url"])
        if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
            print(f"BAD     {f['path']}: got {len(body)} bytes, sha256 {sha256(body)}; "
                  f"expected {f['bytes']} bytes, sha256 {f['sha256']}", file=sys.stderr)
            bad += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
        print(f"fetched {f['path']} ({len(body):,} bytes)")
    n = len(contract["files"])
    print(f"{name}: {n - bad} of {n} files match registry commit {contract['commit'][:12]}")
    return n, bad


def main() -> int:
    bad = sum(fetch_contract(name)[1] for name in CONTRACTS)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
