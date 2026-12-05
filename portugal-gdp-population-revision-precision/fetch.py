"""Download every input file, pinned and checked, into data/.

    python fetch.py

Four contracts in ``../data_sources/`` list the registry files (DiogoRibeiro7/data), each with its URL,
size and SHA-256:

* ``eurostat-portugal-population-revision-2026-12-05.json``: eight Eurostat API responses (the two
  population bases, GDP and wages, employment and employees, GDP per head, the headline index, the
  price level index and LFS employment rates).
* ``oecd-migration-employment-portugal-2026-12-05.json``: OECD employment by place of birth, Portugal.
* ``world-bank-portugal-gdp-history-2026-12-05.json``: eight World Bank indicators for Portugal.
* ``portugal-gdp-population-revision-anchors-2026-12-05.json``: the hand-compiled tables (declared
  remuneration per job, official anchors, rebenchmarking episodes).

The pre-registered forecast is read from the public study ``DiogoRibeiro7/portugal-gdp-bayesian-revision``
at the merge commit that froze it, checked against the SHA-256 the study records for it.

No bytes are committed here. A file already present with the right checksum is not downloaded again,
and any file that differs from its pin stops the run.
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
    "eurostat-portugal-population-revision-2026-12-05",
    "oecd-migration-employment-portugal-2026-12-05",
    "world-bank-portugal-gdp-history-2026-12-05",
    "portugal-gdp-population-revision-anchors-2026-12-05",
]
STUDY_COMMIT = "aa85afce3b60145b1c2aecd2ad3743bb3a9236a5"
STUDY_FILES = [
    {
        "path": "forecast_2027-03.json",
        "url": f"https://raw.githubusercontent.com/DiogoRibeiro7/portugal-gdp-bayesian-revision/{STUDY_COMMIT}/preregistration/forecast_2027-03.json",
        "bytes": 92779,
        "sha256": "46636d6548b5a1d09242bae1e778d7d4050dfc1a5cac6f11365dcdfc69eaf5cb",
    }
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


def get(folder: str, f: dict) -> bool:
    """Download one pinned file into data/<folder>/<path>; False if the bytes differ from the pin."""
    dest = DATA / folder / f["path"]
    if dest.exists() and sha256(dest.read_bytes()) == f["sha256"]:
        print(f"ok      {folder}/{f['path']}")
        return True
    body = download(f["url"])
    if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
        print(
            f"BAD     {folder}/{f['path']}: got {len(body)} bytes, sha256 {sha256(body)}; expected {f['bytes']} bytes, sha256 {f['sha256']}",
            file=sys.stderr,
        )
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(dest)
    print(f"fetched {folder}/{f['path']} ({len(body):,} bytes)")
    return True


def main() -> int:
    jobs = []
    for name in CONTRACTS:
        contract = json.loads((SOURCES / f"{name}.json").read_text())
        jobs += [(name, f) for f in contract["files"]]
    jobs += [("portugal-gdp-bayesian-revision", f) for f in STUDY_FILES]
    good = sum(get(folder, f) for folder, f in jobs)
    print(f"{good} of {len(jobs)} files verified")
    return 0 if good == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
