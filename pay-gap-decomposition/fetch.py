"""Download every input file, pinned and checked, into data/.

    python fetch.py

Four contracts in ``../data_sources/`` list the files, each with its URL, size and SHA-256. Each points to a
record in the data registry (DiogoRibeiro7/data):

* ``ec-ameco-autumn-2026-2026-11-27-canonical.json``: the AMECO bulk file, autumn 2026 release as re-issued on
  27 November 2026, read from the stored snapshot ``datasets/ec-ameco-autumn-2026-2026-11-27``.
* ``oecd-minimum-to-mean-median-wages-2026-12-07.json``: the OECD earnings dataflow MIN2AVE (minimum wage as a
  percentage of mean and of median full-time earnings), read from the stored snapshot of the same name.
* ``world-bank-wdi-deflators-cpi-productivity-2026-12-07.json``: five WDI indicators for every economy, read from
  the stored snapshot of the same name.
* ``penn-world-table-10-01.json``: the Penn World Table 10.01 R data file from the read-only GitHub mirror of
  CRAN at a fixed commit (external record ``penn-world-table-10-01``).

No bytes are committed here. A file already present with the right checksum is not downloaded again, and any
file that differs from its pin stops the run.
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
# Contract file name -> local subfolder of data/.
CONTRACTS = {
    "ec-ameco-autumn-2026-2026-11-27-canonical.json": "ameco",
    "oecd-minimum-to-mean-median-wages-2026-12-07.json": "oecd",
    "world-bank-wdi-deflators-cpi-productivity-2026-12-07.json": "wdi",
    "penn-world-table-10-01.json": "pwt",
}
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


def local_path(folder: str, contract_path: str) -> Path:
    """data/<folder>/<file name>: the contract path without its directories."""
    return DATA / folder / Path(contract_path).name


def main() -> int:
    total = bad = 0
    for name, folder in CONTRACTS.items():
        contract = json.loads((SOURCES / name).read_text())
        for f in contract["files"]:
            total += 1
            dest = local_path(folder, f["path"])
            if dest.exists() and sha256(dest.read_bytes()) == f["sha256"]:
                print(f"ok      {folder}/{dest.name}")
                continue
            body = download(f["url"])
            if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
                print(
                    f"BAD     {folder}/{dest.name}: got {len(body)} bytes, sha256 {sha256(body)}; expected {f['bytes']} bytes, sha256 {f['sha256']}",
                    file=sys.stderr,
                )
                bad += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            print(f"fetched {folder}/{dest.name} ({len(body):,} bytes)")
    print(f"{total - bad} of {total} files verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
