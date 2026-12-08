"""Build and validate a publication package from the three offline analyses."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MANIFEST = "figure-manifest.json"
RENDERERS: dict[str, tuple[str, ...]] = {
    "published_benchmarks.py": (
        "published_pricing", "published_direct_owners", "published_amortization",
    ),
    "denial_decomposition.py": ("denial_decomposition", "cross_study_pricing"),
    "credit_cost_frontier.py": ("equal_npv_frontier", "npv_sensitivity"),
}
INPUTS = (
    "publication.py", "requirements.txt", *RENDERERS,
    "published-benchmarks/source.json", "published-benchmarks/results.json",
    "denial-decomposition/source.json", "denial-decomposition/results.json",
    "credit-cost-frontier/assumptions.json", "credit-cost-frontier/results.json",
)
FORMATS = {"medium": "png", "print": "pdf"}
EXPECTED = frozenset(
    f"{media}/{stem}.{suffix}"
    for media, suffix in FORMATS.items()
    for stems in RENDERERS.values()
    for stem in stems
)


def digest(path: Path) -> str:
    """Return a SHA-256 digest of the actual file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes() -> dict[str, str]:
    """Bind the rendered assets to the evidence, code and dependency spec."""
    return {name: digest(ROOT / name) for name in sorted(INPUTS)}


def inventory(directory: Path) -> set[str]:
    """List regular files without accepting symbolic links."""
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"Not a regular package directory: {directory}")
    files: set[str] = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        if path.is_file():
            files.add(path.relative_to(directory).as_posix())
        elif not path.is_dir():
            raise ValueError(f"Unexpected non-regular file: {path}")
    return files


def figure_records(directory: Path) -> list[dict[str, Any]]:
    """Check media signatures and return a stable, ordered file manifest."""
    records: list[dict[str, Any]] = []
    for name in sorted(EXPECTED):
        path = directory / name
        signature = b"\x89PNG\r\n\x1a\n" if path.suffix == ".png" else b"%PDF-"
        with path.open("rb") as stream:
            if stream.read(len(signature)) != signature:
                raise ValueError(f"Invalid media signature: {name}")
        records.append({
            "path": name,
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        })
    return records


def verify(directory: Path, source_commit: str | None = None) -> None:
    """Fail closed on missing, unexpected, stale or modified package contents."""
    if inventory(directory) != EXPECTED | {MANIFEST}:
        raise ValueError("Publication inventory differs from the 14 expected assets")
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported publication manifest schema")
    commit = manifest.get("source_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Missing or invalid source commit")
    if source_commit is not None and commit != source_commit:
        raise ValueError("Publication package comes from a different commit")
    if manifest.get("input_sha256") != input_hashes():
        raise ValueError("Publication inputs changed; regenerate and review assets")
    if manifest.get("files") != figure_records(directory):
        raise ValueError("Publication figure hashes or byte counts differ")


def build(directory: Path, source_commit: str) -> None:
    """Reproduce all committed results and render both publication layouts."""
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("A full Git commit SHA is required")
    # Refuse to mix a new render with an existing package.
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    for media in FORMATS:
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["BOOKFIG_MEDIA"] = media
        # --check ensures rendering only follows numerical reproduction.
        for script in RENDERERS:
            subprocess.run(
                [sys.executable, script, "--check", "--figures", str(directory / media)],
                cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL,
            )
    if inventory(directory) != EXPECTED:
        raise ValueError("Unexpected output from the offline renderers")
    import matplotlib

    manifest = {
        "schema_version": 1,
        "source_commit": source_commit,
        "python_version": platform.python_version(),
        "matplotlib_version": matplotlib.__version__,
        "input_sha256": input_hashes(),
        "files": figure_records(directory),
    }
    (directory / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    verify(directory, source_commit)


def main() -> None:
    """Run a new build or validate an existing publication package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output, args.source_commit)
    else:
        if args.source_commit is None:
            parser.error("--source-commit is required when building")
        build(args.output, args.source_commit)
    print(f"Verified {len(EXPECTED)} publication assets in {args.output}")


if __name__ == "__main__":
    main()
