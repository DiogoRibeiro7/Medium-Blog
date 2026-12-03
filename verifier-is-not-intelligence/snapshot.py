"""Capture the reviewed synthetic evidence and verify committed outputs.

The capture is deliberately restricted to the original reviewed GitHub Actions
artifact. Verification needs no network and never modifies committed files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent
ARTIFACT_SHA256 = "a0b3ca7bc353dd0f1cee279e2b5f98bbdd53a956214eae95671241b9f5344ad1"
REVIEWED_COMMIT = "2e65907c1d68dce9c5f436b25e555c713e190e2d"
FIGURES = {"verifier_selection": (1800, 827), "serial_reliability": (1440, 827), "review_cost": (1440, 827)}
COUNTS = {"verifier_selection": 40, "serial_reliability": 300, "review_cost": 101}
FILES = tuple(
    name
    for stem in FIGURES
    for name in (f"figures/{stem}.png", f"results/{stem}.csv")
)


def digest(data: bytes) -> str:
    """Return a SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    """Raise an explicit error when a provenance or evidence check fails."""
    if not condition:
        raise ValueError(message)


def table(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read the exact CSV column order and rows."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        return next(reader), list(reader)


def compare_csv(expected: Path, observed: Path, count: int) -> None:
    """Check all rows, with tolerance only for floating-point roundoff."""
    eh, er = table(expected)
    oh, rows = table(observed)
    require(eh == oh and len(er) == len(rows) == count, f"CSV schema/count mismatch: {expected}")
    for i, (a, b) in enumerate(zip(er, rows), start=1):
        require(len(a) == len(b) == len(eh), f"Invalid row width: {expected}:{i}")
        for x, y in zip(a, b):
            try:
                first, second = float(x), float(y)
            except ValueError:
                require(x == y, f"Label mismatch: {expected}:{i}")
            else:
                require(math.isfinite(first) and math.isfinite(second)
                        and math.isclose(first, second, rel_tol=1e-12, abs_tol=1e-12),
                        f"Numeric mismatch: {expected}:{i}")


def check_images(directory: Path, *, print_media: bool = False) -> None:
    """Decode every expected PNG and check the intended media dimensions."""
    for name, dimensions in FIGURES.items():
        with Image.open(directory / f"{name}.png") as image:
            require(image.format == "PNG", f"Not a PNG: {name}")
            if print_media:
                require(image.width in (829, 828) and image.height > 0,
                        f"Unexpected 117 mm print canvas: {name} {image.size}")
            else:
                require(image.size == dimensions, f"Wrong Medium dimensions: {name} {image.size}")
            image.verify()


def capture(archive: Path) -> None:
    """Store the six exact reviewed files and their immutable provenance."""
    require(digest(archive.read_bytes()) == ARTIFACT_SHA256, "Reviewed archive digest mismatch")
    with ZipFile(archive) as source:
        expected = sorted(Path(name).name for name in FILES)
        require(sorted(source.namelist()) == expected, "Unexpected archive entries")
        require(source.testzip() is None, "Archive CRC failure")
        for name in FILES:
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.read(Path(name).name))
    manifest = {
        "kind": "synthetic analytic counterexamples; no external data dependencies",
        "reviewed_research_commit": REVIEWED_COMMIT,
        "reviewed_workflow_run": 46306158953,
        "reviewed_artifact_id": 15328206018,
        "reviewed_archive_sha256": ARTIFACT_SHA256,
        "rows": COUNTS,
        "files_sha256": {name: digest((ROOT / name).read_bytes()) for name in FILES},
    }
    (ROOT / "results" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def reproduce(directory: Path, *, print_media: bool) -> None:
    """Draw in a temporary directory, without overwriting tracked evidence."""
    env = dict(os.environ)
    env["BOOKFIG_MEDIA"] = "print" if print_media else "medium"
    subprocess.run(
        [sys.executable, str(ROOT / "analysis.py"), "--output-dir", str(directory)],
        check=True, env=env,
    )
    check_images(directory, print_media=print_media)
    for name, count in COUNTS.items():
        compare_csv(ROOT / "results" / f"{name}.csv", directory / f"{name}.csv", count)


def verify() -> None:
    """Verify provenance, original images and numerical reproduction in both media."""
    manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["reviewed_research_commit"] == REVIEWED_COMMIT, "Unexpected source revision")
    require(manifest["reviewed_archive_sha256"] == ARTIFACT_SHA256, "Unexpected archive digest")
    require(manifest["rows"] == COUNTS, "Unexpected table counts")
    require(set(manifest["files_sha256"]) == set(FILES), "Unexpected manifest file set")
    for name, expected in manifest["files_sha256"].items():
        require(digest((ROOT / name).read_bytes()) == expected, f"Committed evidence changed: {name}")
    check_images(ROOT / "figures")
    with tempfile.TemporaryDirectory() as temp:
        reproduce(Path(temp) / "medium", print_media=False)
        reproduce(Path(temp) / "print", print_media=True)
    print("Verified 3 reviewed PNGs, 441 analytic rows, all hashes and both rendering modes.")


def main() -> None:
    """Capture only when explicitly requested; otherwise verify the snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, metavar="REVIEWED_ZIP")
    args = parser.parse_args()
    if args.capture is not None:
        capture(args.capture)
    verify()


if __name__ == "__main__":
    main()
