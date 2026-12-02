"""Download every input file, pinned and checked, into data/<dataset>/.

    python fetch.py

Three contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256; all point to
canonical records in the data registry (DiogoRibeiro7/data):

* ``portal-base-contracts-extract-2026-11-29.json``: the pseudonymised extract of the IMPIC Portal BASE
  contract files of 29 November 2026 (one gzipped CSV per signing year, 2012-2026, about 109 MB in all;
  suppliers as integer codes, no names).
* ``ine-portugal-municipal-population-2023.json``: INE resident population by municipality, 2023.
* ``eurostat-government-ppp-off-balance-2026-12-01.json``: Eurostat gov_cl_ppp, PPPs recorded off the
  government balance sheet, EU27, 2010-2024.

No bytes are committed here. A file already present with the right checksum is not downloaded again. The
URLs point at a fixed registry commit, so the bytes never change; a mismatch means a corrupted download.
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
    "portal-base-contracts-extract-2026-11-29.json",
    "ine-portugal-municipal-population-2023.json",
    "eurostat-government-ppp-off-balance-2026-12-01.json",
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
