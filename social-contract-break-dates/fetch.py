"""Download every input file, pinned and checked, into data/external/.

    python fetch.py                     # stop if any file differs from its pinned size and SHA-256
    python fetch.py --accept-revision   # keep a file that differs (a new AMECO or OECD release) and say so

Four contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256; each points
to an external-reference record in the data registry (DiogoRibeiro7/data):

* ``owid-datasets-inequality-and-trust.json``: three CSV files of the Our World in Data datasets
  repository at one commit (WID pre-tax top 1% shares, the 2018 World Wealth and Income Database
  fiscal-income shares, and the GSS interpersonal-trust series).
* ``ec-ameco-autumn-2026-2026-11-27.json``: the AMECO bulk file, autumn 2026 release, as re-issued on
  27 November 2026 (shared with europe-pay-ratchet), read from the stored snapshot
  ``datasets/ec-ameco-autumn-2026-2026-11-27`` in the data registry at a fixed commit. This folder
  first pinned the 24 November re-issue; the two differ only in general government revenue, so
  ALCD0 and ZUTN are unchanged.
* ``oecd-union-density-life-expectancy.json``: two OECD SDMX responses (trade union density and life
  expectancy at birth) retrieved on 28 November 2026, read from the stored snapshot
  ``datasets/oecd-union-density-life-expectancy-2026-12-02`` at a fixed commit.
* ``anes-time-series-cumulative-1948-2016.json``: the ANES cumulative data file as packaged in the
  anesr R package, at one commit.

No bytes are committed here. A file already present with the right checksum is not downloaded again.
Every file, including the AMECO and OECD snapshots, is immutable at its commit, so a new release
changes nothing here. --accept-revision only matters if a contract is pointed at a live URL again.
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
    "owid-datasets-inequality-and-trust.json",
    "ec-ameco-autumn-2026-2026-11-27.json",
    "oecd-union-density-life-expectancy.json",
    "anes-time-series-cumulative-1948-2016.json",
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
