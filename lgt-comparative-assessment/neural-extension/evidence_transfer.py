"""Move an aggregated evidence directory through a hosted job log, byte for byte.

emit:    python evidence_transfer.py emit EVIDENCE_DIR
         Prints, for every file, its path, SHA-256 and size, then gzip+base64 chunks.
restore: python evidence_transfer.py restore JOB_LOG OUTPUT_DIR
         Rebuilds every file from a downloaded job log and checks size and SHA-256,
         then checks the manifest written by aggregate.py. Refuses to overwrite.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

CHUNK = 76


def emit(root: Path) -> None:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for path in files:
        data = path.read_bytes()
        rel = path.relative_to(root).as_posix()
        print(f"EVIDENCE-FILE {rel} {hashlib.sha256(data).hexdigest()} {len(data)}")
        blob = base64.b64encode(gzip.compress(data, mtime=0)).decode()
        for i in range(0, len(blob), CHUNK):
            print(f"EVIDENCE-B64 {rel} {blob[i:i+CHUNK]}")
    print(f"EVIDENCE-END {len(files)}")


def restore(log: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty {out}")
    meta: dict[str, tuple[str, int]] = {}
    chunks: dict[str, list[str]] = {}
    count = None
    pattern = re.compile(r"(?:^|\s)(EVIDENCE-(?:FILE|B64|END)) (.*)$")
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line.rstrip("\r"))
        if not m:
            continue
        tag, rest = m.groups()
        if tag == "EVIDENCE-FILE":
            rel, sha, size = rest.split(" ")
            meta[rel] = (sha, int(size))
            chunks[rel] = []
        elif tag == "EVIDENCE-B64":
            rel, piece = rest.split(" ")
            chunks[rel].append(piece)
        else:
            count = int(rest)
    if count is None or count != len(meta):
        raise SystemExit("Log is incomplete: missing EVIDENCE-END or file records")
    for rel, (sha, size) in meta.items():
        data = gzip.decompress(base64.b64decode("".join(chunks[rel])))
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"Digest mismatch for {rel}")
        target = out/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    for rel, sha in manifest["files"].items():
        if hashlib.sha256((out/rel).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Manifest mismatch for {rel}")
    print(f"Restored {len(meta)} files; sizes, digests and manifest verified.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["emit"] and len(sys.argv) == 3:
        emit(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["restore"] and len(sys.argv) == 4:
        restore(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
