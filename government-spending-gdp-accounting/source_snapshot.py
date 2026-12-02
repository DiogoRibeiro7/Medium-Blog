"""Retrieve the canonical Eurostat snapshot without changing or refreshing its vintage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

SLUG = "eurostat-government-spending-gdp-2026-11-28"
REGISTRY_COMMIT = "09351da319637ac0c5dc40793d707919949fbaf7"
MANIFEST_SHA = "464eabbea0850dfa7d0114901286181fb64f94631cc6bb526b74725915979842"
CONTRACT = Path(__file__).resolve().parents[1] / "data_sources" / (SLUG + ".json")
EXPECTED = {
    "fiscal.json": (110701, "79b09a14b89cf193b4d228e7d598a81389e041e3f8b3ff85a3efe56e3e16addb"),
    "growth.json": (12642, "86872573b552ba3cdb4ea4b61b3032fdd31bc3ac78a7b6ded8edbeccb8b3c463"),
    "nominal_gdp.json": (16643, "2b6fe8c0aa069974f13cf582c34755d4227397638123b4cc7fe8d597b3be9a16"),
    "manifest.json": (2497, "464eabbea0850dfa7d0114901286181fb64f94631cc6bb526b74725915979842"),
}


def verify(name: str, data: bytes) -> None:
    """Reject altered source bytes before writing or reuse."""
    size, sha = EXPECTED[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Canonical source size or SHA-256 mismatch: {name}")


def load_contract() -> list[dict[str, Any]]:
    """Validate the repository contract against independently reviewed constants."""
    record = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if (record["repository"], record["commit"], record["dataset"], record["layer"]) != (
        "DiogoRibeiro7/data", REGISTRY_COMMIT, SLUG, "canonical"
    ):
        raise ValueError("Unexpected registry identity")
    files = record["files"]
    if len(files) != len(EXPECTED) or {e["path"] for e in files} != {"raw/" + n for n in EXPECTED}:
        raise ValueError("Unexpected or duplicate canonical paths")
    for entry in files:
        name = Path(entry["path"]).name
        expected_url = (
            f"https://raw.githubusercontent.com/DiogoRibeiro7/data/{REGISTRY_COMMIT}"
            f"/datasets/{SLUG}/raw/{name}"
        )
        if (entry["bytes"], entry["sha256"]) != EXPECTED[name] or entry["url"] != expected_url:
            raise ValueError(f"Contract mismatch: {name}")
    return files


def fetch(output: Path) -> None:
    """Download only missing pinned files; reject any existing invalid cache."""
    files = load_contract()
    output.mkdir(parents=True, exist_ok=True)
    for entry in files:
        name = Path(entry["path"]).name
        dest = output / name
        if dest.exists():
            verify(name, dest.read_bytes())
            continue
        request = Request(entry["url"], headers={"User-Agent": "government-spending-research/1.0"})
        with urlopen(request, timeout=60) as response:
            data = response.read(EXPECTED[name][0] + 1)
        verify(name, data)
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(dest)


def main() -> None:
    """Acquire the pinned files into a specified directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    fetch(parser.parse_args().output)


if __name__ == "__main__":
    main()
