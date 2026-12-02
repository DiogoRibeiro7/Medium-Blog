"""Download every input file, pinned and checked, into data/<dataset>/.

    python fetch.py

Four contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256; all point to canonical
records in the data registry (DiogoRibeiro7/data):

* ``ecb-distributional-wealth-accounts-2026-12-01.json``: ECB Distributional Wealth Accounts, households by wealth
  group, euro area and countries, 2009-Q1 to 2026-Q2 (one SDMX-CSV response, about 9.6 MB).
* ``oecd-household-distribution-sector-debt-2026-12-01.json``: OECD financial dashboard, distributional household
  accounts by income quintile and wealth distribution database (three SDMX-CSV responses, about 8 MB).
* ``eurostat-income-consumption-wealth-2026-12-01.json``: Eurostat icw_sr_10 and icw_res_01 (JSON-stat, 3.2 MB).
* ``ec-ameco-autumn-2026-2026-11-27-canonical.json``: the AMECO autumn 2026 bulk file (7.4 MB).

No bytes are committed here. A file already present with the right checksum is not downloaded again. The URLs point at
fixed registry commits, so the bytes never change; a mismatch means a corrupted download.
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
SOURCES = HERE.parent / "data_sources"
CONTRACTS = [
    "ecb-distributional-wealth-accounts-2026-12-01.json",
    "oecd-household-distribution-sector-debt-2026-12-01.json",
    "eurostat-income-consumption-wealth-2026-12-01.json",
    "ec-ameco-autumn-2026-2026-11-27-canonical.json",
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
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def main() -> int:
    total = bad = 0
    for name in CONTRACTS:
        contract = json.loads((SOURCES / name).read_text())
        for f in contract["files"]:
            total += 1
            dest = DATA / contract["dataset"] / f["path"]
            if dest.exists() and sha256(dest.read_bytes()) == f["sha256"]:
                print(f"ok      {contract['dataset']}/{f['path']}")
                continue
            body = download(f["url"])
            if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
                print(f"BAD     {f['path']}: got {len(body)} bytes, sha256 {sha256(body)}; expected {f['bytes']}, {f['sha256']}", file=sys.stderr)
                bad += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            print(f"fetched {contract['dataset']}/{f['path']} ({len(body):,} bytes)")
    print(f"{total - bad} of {total} files verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
