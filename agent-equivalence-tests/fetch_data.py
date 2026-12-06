"""Download the stored results of FareedKhan-dev/thirty-agents at a pinned commit and check them byte for byte.

The analysis reads 34 files from that repository: the per-item results of the chapters (runs/results/chNN.json
and runs/ch05/summary.json) and five sample files that hold gold labels or training rows (data/samples/...).
Each file is fetched from raw.githubusercontent.com at the pinned commit, written under data/ (not committed)
and checked against the SHA-256 and size in digests.txt.

    python fetch_data.py            # download what is missing, then verify everything
    python fetch_data.py --check    # verify only; exit 1 if a file is missing or altered
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = "FareedKhan-dev/thirty-agents"
COMMIT = "8e681bacb117101d347eee69de1596be0e5c2b76"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"


def pinned() -> list[tuple[str, str, int]]:
    """(path, sha256, bytes) for every file the analysis reads, from digests.txt."""
    rows = []
    for line in (HERE / "digests.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, digest, size = line.split()
            rows.append((path, digest, int(size)))
    return rows


def main(check_only: bool) -> int:
    bad = []
    for path, digest, size in pinned():
        target = DATA / path
        if not target.exists():
            if check_only:
                bad.append(f"missing {path}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(RAW + path, timeout=120) as r:
                target.write_bytes(r.read())
        body = target.read_bytes()
        if len(body) != size or hashlib.sha256(body).hexdigest() != digest:
            bad.append(f"digest mismatch {path}")
    for line in bad:
        print(line, file=sys.stderr)
    print(f"{len(pinned()) - len(bad)} of {len(pinned())} files verified against digests.txt ({REPO} @ {COMMIT[:12]})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
