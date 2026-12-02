"""Download every input file, pinned and checked, into data/<dataset>/.

    python fetch.py

Five contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256:

* ``eurostat-government-spending-lines-2026-12-02.json``: Eurostat quarterly government expenditure by transaction
  (gov_10q_ggnfa), quarterly GDP and consumption (namq_10_gdp) and annual social protection by function (gov_10a_exp),
  canonical in the data registry (2.0 MB).
* ``eurostat-government-subsector-accounts-2026-12-01.json``: annual government accounts (gov_10a_main), registry (1.9 MB).
* ``eurostat-government-spending-gdp-2026-11-28.json``: annual expenditure in % of GDP, nominal GDP and real growth,
  registry (0.1 MB).
* ``ec-ameco-autumn-2026-2026-11-27-canonical.json``: the AMECO autumn 2026 bulk file, registry (7.4 MB).
* ``ec-ameco-vintages-2011-2021.json``: archived AMECO releases, downloaded from the Commission's archive and checked
  against the hashes recorded in the registry. Only the eight autumn releases 2011-2018 are fetched (43 MB).

No bytes are committed here. A file already present with the right checksum is not downloaded again. The URLs point at
fixed registry commits or at archived releases that do not change, so the bytes never change. A mismatch means a
corrupted download.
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
    "eurostat-government-spending-lines-2026-12-02.json",
    "eurostat-government-subsector-accounts-2026-12-01.json",
    "eurostat-government-spending-gdp-2026-11-28.json",
    "ec-ameco-autumn-2026-2026-11-27-canonical.json",
    "ec-ameco-vintages-2011-2021.json",
]
DATA = HERE / "data"
# Files of a contract this folder does not read are skipped.
WANTED = {"ec-ameco-vintages-2011-2021.json": lambda path: "autumn" in path and "2021" not in path}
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
            if not WANTED.get(name, lambda _: True)(f["path"]):
                continue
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
