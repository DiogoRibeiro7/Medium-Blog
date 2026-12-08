"""Freeze and verify the exact reviewed CI evidence without acquiring new data.

The archive and every selected member are pinned to PR #926's successful run.
Only allowlisted derived outputs and figures are copied. No raw inputs, cache,
code, unreviewed archive members, or transient paths are promoted.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "474ab3119e4ab78f2590624aea15411138d59ebb87dac2dd6b8225fff9211729"
MANIFEST = HERE / "publication_evidence.sha256"
RUN_ID = 47875385916
ARTIFACT_ID = 16085071618


def digest(raw: bytes) -> str:
    """Return a SHA-256 digest of exact bytes."""
    return hashlib.sha256(raw).hexdigest()


def destination(name: str) -> Path:
    """Map one reviewed member to its permanent relative publication path."""
    path = PurePosixPath(name)
    if path.as_posix() != name or path.is_absolute() or len(path.parts) != 2 or ".." in path.parts:
        raise ValueError(f"Unexpected member path: {name}")
    folder, filename = path.parts
    if folder == "pilot_results" and path.suffix in {".csv", ".txt", ".json"}:
        folder = "results"
    elif folder == "publication_figures" and re.fullmatch(r"fig\d+_[a-z0-9_]+\.png", filename):
        pass
    elif folder == "print_figures" and re.fullmatch(r"fig\d+_[a-z0-9_]+\.pdf", filename):
        pass
    else:
        raise ValueError(f"Unexpected publication member: {name}")
    return Path(folder) / filename


def load_manifest(path: Path = MANIFEST) -> dict[str, str]:
    """Read reviewed member names and digests, rejecting duplicates and bad paths."""
    result = {}
    mapped = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        sha, sep, name = line.partition("  ")
        if not sep or re.fullmatch(r"[a-f0-9]{64}", sha) is None or name in result:
            raise ValueError(f"Invalid manifest entry: {line}")
        target = destination(name)
        if target in mapped:
            raise ValueError(f"Duplicate publication destination: {target}")
        mapped.add(target)
        result[name] = sha
    if not result:
        raise ValueError("Empty manifest")
    return result


def reviewed_members(archive: Path, pins: dict[str, str],
                     archive_sha: str = ARCHIVE_SHA256) -> dict[Path, bytes]:
    """Validate every selected member before writing any file."""
    if digest(archive.read_bytes()) != archive_sha:
        raise ValueError("Reviewed archive SHA-256 mismatch")
    output = {}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entry")
        for name, sha in pins.items():
            raw = z.read(name)
            if digest(raw) != sha:
                raise ValueError(f"Reviewed member SHA-256 mismatch: {name}")
            output[destination(name)] = raw
    return output


def promote(archive: Path, root: Path = HERE) -> None:
    """Copy the exact verified outputs, rejecting conflicting pre-existing bytes."""
    members = reviewed_members(archive, load_manifest())
    for name, raw in members.items():
        path = root / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite different evidence: {path}")
    for name, raw in members.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def verify(root: Path = HERE) -> None:
    """Validate the permanent snapshot; no network or renderer is involved."""
    for name, sha in load_manifest().items():
        target = root / destination(name)
        if not target.is_file() or digest(target.read_bytes()) != sha:
            raise ValueError(f"Publication evidence missing or changed: {target}")


def main() -> None:
    """Promote explicitly or verify the committed publication snapshot."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.archive is not None and not args.verify:
        promote(args.archive)
    elif not args.verify or args.archive is not None:
        parser.error("Choose --archive or --verify, exclusively")
    verify()
    print(f"Verified {len(load_manifest())} publication files from run {RUN_ID}, artifact {ARTIFACT_ID}.")


if __name__ == "__main__":
    main()
