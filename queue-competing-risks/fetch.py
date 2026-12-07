"""Download and verify the three source files of the queue study.

    python fetch.py

Every file in ``../data_sources/queue-competing-risks.json`` is downloaded to ``.cache/`` unless a copy with the
pinned size and SHA-256 is already there, and checked against the pin. Nothing is committed: the LBNL workbook and
the REPD come from their publishers, the NESO TEC register from the copy stored in the data registry.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "queue-competing-risks.json"
CACHE = HERE / ".cache"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/queue-competing-risks (dfr@esmad.ipp.pt)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path: Path, attempts: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for i in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(r.read())
                tmp.replace(path)
                return
        except Exception as exc:  # noqa: BLE001 - network errors are retried, then reported
            last = exc
            time.sleep(10 * 2**i)
    raise RuntimeError(f"{url}: {last}")


def fetch_all() -> dict[str, Path]:
    """Path of each verified file, keyed by its contract path."""
    files = json.loads(CONTRACT.read_text())["files"]
    out = {}
    for f in files:
        p = CACHE / f["path"]
        if not (p.exists() and p.stat().st_size == f["bytes"] and sha256(p) == f["sha256"]):
            download(f["url"], p)
        got = sha256(p)
        if p.stat().st_size != f["bytes"] or got != f["sha256"]:
            raise RuntimeError(f"{f['path']}: {p.stat().st_size} bytes, SHA-256 {got}, pinned {f['sha256']}")
        out[f["path"]] = p
    return out


def main() -> int:
    for name, p in fetch_all().items():
        print(f"verified {name}: {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
