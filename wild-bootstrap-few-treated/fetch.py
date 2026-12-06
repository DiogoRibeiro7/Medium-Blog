"""Download Penn World Table 10.01, pinned and checked, into data/.

    python fetch.py            # download if missing, then verify
    python fetch.py --check    # verify only; exit 1 if the file is missing or altered

The contract ../data_sources/penn-world-table-10-01.json (shared with estado-novo-legacy) lists the file: the
PWT 10.01 data of the CRAN package pwt10 10.01-0, read from the GitHub mirror of CRAN at one commit, with its
size and SHA-256. The data registry records it as the external reference penn-world-table-10-01 in
DiogoRibeiro7/data. The bytes are never committed here.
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
CONTRACT = HERE.parent / "data_sources" / "penn-world-table-10-01.json"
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


def main(check_only: bool) -> int:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    bad = 0
    for f in contract["files"]:
        dest = DATA / f["path"]
        if dest.exists() and dest.stat().st_size == f["bytes"] and sha256(dest.read_bytes()) == f["sha256"]:
            print(f"ok      {f['path']}")
            continue
        if check_only:
            print(f"MISSING {f['path']}", file=sys.stderr)
            bad += 1
            continue
        body = download(f["url"])
        if len(body) != f["bytes"] or sha256(body) != f["sha256"]:
            print(f"BAD     {f['path']}: got {len(body)} bytes, sha256 {sha256(body)}", file=sys.stderr)
            bad += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        print(f"fetched {f['path']} ({len(body):,} bytes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
