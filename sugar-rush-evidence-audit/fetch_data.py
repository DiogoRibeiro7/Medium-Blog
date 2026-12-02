"""Fetch and verify only the three immutable registered evidence tables."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "data_sources" / "shi-2026-ssb-adhd-study-estimates.json"


def verify(payload: bytes, expected: str) -> None:
    """Fail closed if a file's exact bytes disagree with the registered digest."""
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Pinned registry SHA-256 mismatch")


def fetch(destination: Path, *, offline: bool = False) -> None:
    """Read cached bytes or fetch the immutable commit; verify every file."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    repository = contract["registry_repository"]
    revision = contract["registry_commit"]
    if repository != "DiogoRibeiro7/data" or len(revision) != 40:
        raise ValueError("Invalid immutable source contract")
    destination.mkdir(parents=True, exist_ok=True)
    for entry in contract["files"]:
        path = destination / Path(entry["path"]).name
        if path.exists():
            verify(path.read_bytes(), entry["sha256"])
            continue
        if offline:
            raise FileNotFoundError(path)
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{entry['path']}"
        with urlopen(url, timeout=30) as response:
            payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("Unexpectedly large source file")
        verify(payload, entry["sha256"])
        path.write_bytes(payload)


def main() -> None:
    """Download or check cached source bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    fetch(args.data_dir, offline=args.offline)


if __name__ == "__main__":
    main()
