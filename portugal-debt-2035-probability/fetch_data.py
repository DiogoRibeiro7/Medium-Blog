"""Download the Eurostat series for Portugal and check them against the pinned contract.

The contract (data_sources/eurostat-portugal-government-finance.json at the repository root,
mirroring external/eurostat-portugal-government-finance in DiogoRibeiro7/data) records, for each
API response, the query URL, the byte count, the SHA-256 and Eurostat's own "updated"
timestamp at retrieval. Eurostat revises these datasets twice a year (April and October
EDP notifications) and the API serves only the latest vintage, so since 1 December 2026 the
URLs point at the exact responses stored in the data registry
(datasets/eurostat-portugal-government-finance-2026-12-01) at a fixed commit; ``source_url``
keeps the live query. A revision can no longer change or stop this run; a mismatch means a
damaged download.

    python fetch_data.py                   # stop on a mismatch
    python fetch_data.py --accept-revision # continue anyway, and print the hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "eurostat-portugal-government-finance.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-revision", action="store_true", help="continue when a file does not match its pin")
    args = ap.parse_args()

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    revised = []
    for item in contract["files"]:
        out = HERE / item["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(item["url"], headers={"User-Agent": "Medium-Blog/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out.write_bytes(r.read())
        digest = sha256(out)
        updated = json.loads(out.read_text(encoding="utf-8")).get("updated")
        ok = digest == item["sha256"]
        print(f"{item['path']:<22} {'ok' if ok else 'REVISED'}  updated={updated}")
        if not ok:
            revised.append(
                {"path": item["path"], "sha256": digest, "bytes": out.stat().st_size, "provider_updated": updated}
            )

    if revised:
        print("\nThe downloaded files do not match the pinned snapshot:")
        print(json.dumps(revised, indent=2))
        if not args.accept_revision:
            print("Re-run with --accept-revision to continue on the new vintage.")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
