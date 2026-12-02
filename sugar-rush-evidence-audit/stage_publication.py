"""Stage the exact reviewed CI evidence; never regenerate publication assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import TypedDict
from zipfile import ZipFile


class FileRecord(TypedDict):
    """Expected archive member and its flattened publication filename."""

    member: str
    path: str
    size_bytes: int
    sha256: str


class SourceRecord(TypedDict):
    """Immutable archive identity and analysis provenance."""

    repository: str
    workflow_run_id: int
    artifact_id: int
    artifact_name: str
    artifact_size_bytes: int
    artifact_sha256: str
    workflow_head_sha: str
    merged_analysis_commit: str
    data_registry_commit: str


class Manifest(TypedDict):
    """Reviewed evidence contract."""

    schema_version: int
    source: SourceRecord
    files: list[FileRecord]


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "publication_contract.json"
DIGEST = re.compile(r"[0-9a-f]{64}")
FILENAME = re.compile(r"[a-z0-9_]+\.(?:png|csv|json)")


def sha256(data: bytes) -> str:
    """Return a lowercase SHA-256 digest."""

    return hashlib.sha256(data).hexdigest()


def validate_manifest(manifest: Manifest) -> None:
    """Reject duplicate names, unsafe paths and invalid file identities."""

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported manifest schema")
    source = manifest["source"]
    if (
        type(source["artifact_size_bytes"]) is not int
        or source["artifact_size_bytes"] <= 0
        or not DIGEST.fullmatch(source["artifact_sha256"])
    ):
        raise ValueError("Invalid archive identity")
    files = manifest["files"]
    if not files:
        raise ValueError("Empty file inventory")
    names: set[str] = set()
    members: set[str] = set()
    for entry in files:
        name = entry["path"]
        member = entry["member"]
        directory = "figures" if name.endswith(".png") else "results"
        if (
            not FILENAME.fullmatch(name)
            or name == "provenance.json"
            or member != f"{directory}/{name}"
            or name in names
            or member in members
            or type(entry["size_bytes"]) is not int
            or entry["size_bytes"] <= 0
            or not DIGEST.fullmatch(entry["sha256"])
        ):
            raise ValueError(f"Invalid or duplicate file identity: {member!r}")
        names.add(name)
        members.add(member)


def verified_payloads(archive: Path, manifest: Manifest) -> dict[str, bytes]:
    """Verify archive and every member before returning any publication bytes."""

    validate_manifest(manifest)
    source = manifest["source"]
    if archive.stat().st_size != source["artifact_size_bytes"]:
        raise ValueError("Archive size mismatch")
    if sha256(archive.read_bytes()) != source["artifact_sha256"]:
        raise ValueError("Archive SHA-256 mismatch")

    payloads: dict[str, bytes] = {}
    with ZipFile(archive) as zipped:
        inventory = zipped.infolist()
        expected = {entry["member"] for entry in manifest["files"]}
        actual = [entry.filename for entry in inventory]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("Archive inventory mismatch")
        for entry in manifest["files"]:
            info = zipped.getinfo(entry["member"])
            if info.is_dir() or info.file_size != entry["size_bytes"]:
                raise ValueError(f"Member size mismatch: {entry['member']}")
            data = zipped.read(info)
            if len(data) != entry["size_bytes"] or sha256(data) != entry["sha256"]:
                raise ValueError(f"Member SHA-256 mismatch: {entry['member']}")
            payloads[entry["path"]] = data
    return payloads


def verify_publication(destination: Path, manifest: Manifest) -> None:
    """Check committed files against the reviewed contract without a ZIP."""

    validate_manifest(manifest)
    expected = {entry["path"] for entry in manifest["files"]} | {"provenance.json"}
    if {path.name for path in destination.iterdir()} != expected:
        raise ValueError("Publication inventory mismatch")
    for entry in manifest["files"]:
        path = destination / entry["path"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Not a regular publication file: {path}")
        data = path.read_bytes()
        if len(data) != entry["size_bytes"] or sha256(data) != entry["sha256"]:
            raise ValueError(f"Publication identity mismatch: {path}")
    provenance = destination / "provenance.json"
    if provenance.is_symlink() or not provenance.is_file():
        raise ValueError("Invalid provenance file")
    if json.loads(provenance.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Publication provenance mismatch")


def stage_archive(archive: Path, destination: Path, manifest: Manifest) -> None:
    """Publish verified bytes into a new directory without replacing old output."""

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    payloads = verified_payloads(archive, manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "publication"
        staging.mkdir()
        for name, data in payloads.items():
            (staging / name).write_bytes(data)
        (staging / "provenance.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        verify_publication(staging, manifest)
        staging.rename(destination)


def main() -> None:
    """Command-line entry point for staging and checking frozen evidence."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--destination", type=Path, default=ROOT / "publication")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify == (args.archive is not None):
        parser.error("Choose exactly one of --archive or --verify")
    manifest: Manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.verify:
        verify_publication(args.destination, manifest)
    else:
        stage_archive(args.archive, args.destination, manifest)
    print(f"Verified {len(manifest['files'])} publication assets")


if __name__ == "__main__":
    main()
