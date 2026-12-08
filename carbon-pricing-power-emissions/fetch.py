"""Download and verify the files of the contract.

    python fetch.py              # check every file against the contract, download what is missing
    python fetch.py --upstream   # also download each file from its provider and report any revision

The files are pinned by URL, size and SHA-256 in ``../data_sources/carbon-pricing-power-emissions.json`` and read from
the copies the data registry stores, because the providers replace their files in place:

- ``eia/``: EIA state historical tables (public domain): estimated power-sector CO2 by state, producer type and energy
  source (1990-2024), net generation by the same dimensions (1990-2025) and retail sales by state (1990-2025).
- ``desnz/``: DESNZ final UK greenhouse gas emissions statistics 1990-2024, dataset of emissions by source (Open
  Government Licence v3.0). The whole series is revised at every edition.
- ``eurostat/``: Eurostat env_air_gge, CO2 from public electricity and heat production (CRF 1.A.1.a), 1990-2024.
- ``ember/``: Ember yearly electricity data, global release of 8 December 2026 (CC BY 4.0).

Nothing is committed: the files are downloaded on each run, or restored from the workflow cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "carbon-pricing-power-emissions.json"
CACHE = HERE / ".cache"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/carbon-pricing-power-emissions (dfr@esmad.ipp.pt)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, tmp.open("wb") as fh:
                while block := r.read(1 << 22):
                    fh.write(block)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(10 * (attempt + 1))


def matches(entry: dict, path: Path) -> bool:
    return path.exists() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def files() -> list[dict]:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))["files"]


def fetch() -> None:
    for entry in files():
        path = CACHE / entry["path"]
        if not matches(entry, path):
            download(entry["url"], path)
        if not matches(entry, path):
            raise RuntimeError(
                f"{entry['path']}: {path.stat().st_size} bytes, sha256 {sha256(path)}; the contract pins {entry['bytes']} bytes,"
                f" sha256 {entry['sha256']}. The file has changed: review it and update the contract."
            )
        print(f"ok  {entry['path']}  {entry['bytes']:,} bytes")


def upstream() -> None:
    """Download each file from its provider and say whether it still matches the pinned bytes (it may not)."""
    for entry in files():
        dest = CACHE / "upstream" / entry["path"]
        try:
            download(entry["source_url"], dest, tries=3)
        except RuntimeError as e:
            print(f"--  {entry['path']}: provider not reached ({e})")
            continue
        same = matches(entry, dest)
        print(
            f"{'==' if same else '!='}  {entry['path']}: provider {'serves the pinned bytes' if same else 'has revised the file'}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", action="store_true", help="also compare each pinned file with its provider's copy")
    args = parser.parse_args(argv)
    fetch()
    if args.upstream:
        upstream()
    return 0


if __name__ == "__main__":
    sys.exit(main())
