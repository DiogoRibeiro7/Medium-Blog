"""Download every input file, pinned and checked, into data/.

    python fetch.py

One contract in ``../data_sources/`` lists the files, each with its URL, size and SHA-256:

* ``masselot-gasparrini-2023-eu-city-erf.json``: the temperature-mortality exposure-response functions for
  854 European cities and five adult age groups, the city metadata, the published health impact results
  and the daily ERA5-Land city temperatures 1990-2019, from Masselot and Gasparrini's Zenodo record
  10.5281/zenodo.10288665 (version 2.0.0, CC BY 4.0). The 1,000 simulated coefficient draws
  (``coef_simu.csv``, 491 MB) are not used.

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
CONTRACTS = {"masselot-gasparrini-2023-eu-city-erf.json": "masselot-gasparrini-2023-eu-city-erf"}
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
    total = bad = 0
    for name, folder in CONTRACTS.items():
        contract = json.loads((SOURCES / name).read_text())
        for f in contract["files"]:
            total += 1
            dest = DATA / folder / Path(f["path"]).name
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
