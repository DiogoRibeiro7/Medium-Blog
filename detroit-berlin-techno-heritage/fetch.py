"""Download the pinned techno-heritage tables and Detroit's census population into data/.

    python fetch.py

Two contracts in ../data_sources give each file's URL at a fixed commit of the data registry
(DiogoRibeiro7/data), its size and its SHA-256:

- detroit-berlin-techno-heritage-2026-12-02.json: the five tables compiled for this article;
- house-techno-origins-and-earnings-2026-12-01-detroit-population.json: Detroit's census population,
  reused from the house-and-techno dataset at its pinned commit instead of being compiled again.

Both are canonical datasets in the registry, so the pinned bytes do not change. A mismatch means a broken
download, and the script stops with a non-zero exit code.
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
    HERE.parent / "data_sources" / "detroit-berlin-techno-heritage-2026-12-02.json",
    HERE.parent / "data_sources" / "house-techno-origins-and-earnings-2026-12-01-detroit-population.json",
]
DATA = HERE / "data"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def main() -> int:
    bad = 0
    for path in CONTRACTS:
        contract = json.loads(path.read_text())
        for f in contract["files"]:
            dest = DATA / Path(f["path"]).name
            if dest.exists() and sha256(dest.read_bytes()) == f["sha256"]:
                print(f"ok      {dest.name}")
                continue
            body = download(f["url"])
            if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
                print(f"BAD     {dest.name}: got {len(body)} bytes, sha256 {sha256(body)}", file=sys.stderr)
                bad += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            print(f"fetched {dest.name} ({len(body)} bytes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
