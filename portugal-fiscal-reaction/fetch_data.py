"""Download the AMECO bulk file and check it against the pinned contract.

The contract (data_sources/ec-ameco-autumn-2026.json at the repository root) records the URL,
bytes and SHA-256 of ameco0.zip, autumn 2026 release as re-issued on 27 November 2026. The URL
is the stored snapshot datasets/ec-ameco-autumn-2026-2026-11-27 in DiogoRibeiro7/data at a
fixed commit, not the Commission's live URL, so a new AMECO release cannot change or stop this
run; a mismatch means a damaged download.

    python fetch_data.py                   # stop on a mismatch
    python fetch_data.py --accept-revision # continue anyway, and print the hash
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "ec-ameco-autumn-2026.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-revision", action="store_true", help="continue on a newer AMECO release")
    args = ap.parse_args()
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    revised = []
    for item in contract["files"]:
        out = HERE / item["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(item["url"], headers={"User-Agent": "Medium-Blog/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out.write_bytes(r.read())
        digest = sha256(out)
        ok = digest == item["sha256"]
        print(f"{item['path']:<18} {'ok' if ok else 'REVISED'}  {out.stat().st_size} bytes")
        if not ok:
            revised.append({"path": item["path"], "sha256": digest, "bytes": out.stat().st_size})
    if revised:
        print("\nThe downloaded file does not match the pinned snapshot:")
        print(json.dumps(revised, indent=2))
        if not args.accept_revision:
            print("Re-run with --accept-revision to continue with it anyway.")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
