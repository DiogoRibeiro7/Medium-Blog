"""Download every input file, pinned and checked, into data/external/.

    python fetch.py                     # stop if any file differs from its pinned size and SHA-256
    python fetch.py --accept-revision   # keep a file that differs (a new AMECO or OECD release) and say so

Two contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256; each points
to a record in the data registry (DiogoRibeiro7/data):

* ``ec-ameco-autumn-2026-2026-11-27.json``: the AMECO bulk file, autumn 2026 release, as re-issued on
  27 November 2026, read from the stored snapshot ``datasets/ec-ameco-autumn-2026-2026-11-27`` at a
  fixed commit (not from the Commission's live URL).
* ``oecd-trade-union-density-eu12.json``: one OECD SDMX response, trade union density for the twelve
  countries, 1960-2025, retrieved on 30 November 2026, read from the stored snapshot
  ``datasets/oecd-trade-union-density-eu12-2026-12-02`` at a fixed commit (not from the live OECD API).

No bytes are committed here. A file already present with the right checksum is not downloaded again.
Both snapshots are immutable, so a new AMECO or OECD release changes nothing here. --accept-revision
only matters if a contract is pointed at a live URL again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "data_sources"
CONTRACTS = [
    "ec-ameco-autumn-2026-2026-11-27.json",
    "oecd-trade-union-density-eu12.json",
]
DATA = HERE / "data"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-revision", action="store_true")
    args = ap.parse_args()
    total = bad = 0
    for name in CONTRACTS:
        contract = json.loads((SOURCES / name).read_text())
        for f in contract["files"]:
            total += 1
            dest = DATA / f["path"]
            if dest.exists() and sha256(dest.read_bytes()) == f["sha256"]:
                print(f"ok      {f['path']}")
                continue
            body = download(f["url"])
            if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
                msg = f"{f['path']}: got {len(body)} bytes, sha256 {sha256(body)}; expected {f['bytes']} bytes, sha256 {f['sha256']}"
                if not args.accept_revision:
                    print(f"BAD     {msg}", file=sys.stderr)
                    bad += 1
                    continue
                print(f"REVISED {msg} (kept because of --accept-revision; the numbers will differ from output.txt)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            print(f"fetched {f['path']} ({len(body):,} bytes)")
    print(f"{total - bad} of {total} files verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
