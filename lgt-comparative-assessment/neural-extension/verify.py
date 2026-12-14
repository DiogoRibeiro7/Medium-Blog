"""Offline check of the committed Phase C evidence (no training, no network).

Recomputes the summaries, contrasts and archive check from the committed raw
rows and compares them byte for byte with the committed tables, then checks
every file against manifest.json and evidence-lock.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aggregate import archive_check, contrasts, read, summarise, validate  # noqa: E402
from neural_run import write_tsv  # noqa: E402

EVIDENCE = HERE/"evidence"


def main() -> None:
    results, cands, resources = (read(EVIDENCE/f"{n}.tsv") for n in ("results", "candidates", "resources"))
    env = json.loads((EVIDENCE/"environment.json").read_text(encoding="utf-8"))
    validate(results, cands, resources, env)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        write_tsv(out/"summary.tsv", summarise(results, resources))
        write_tsv(out/"paired.tsv", contrasts(results))
        write_tsv(out/"archive-check.tsv", archive_check(results, HERE.parent/"evidence"))
        for name in ("summary.tsv", "paired.tsv", "archive-check.tsv"):
            if (out/name).read_bytes() != (EVIDENCE/name).read_bytes():
                raise SystemExit(f"Recomputed {name} differs from the committed table")
    manifest = json.loads((EVIDENCE/"manifest.json").read_text(encoding="utf-8"))
    if manifest["design_sha256"] != hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest():
        raise SystemExit("Design changed after the run")
    for rel, sha in manifest["files"].items():
        if hashlib.sha256((EVIDENCE/rel).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Manifest mismatch: {rel}")
    lock = json.loads((HERE/"evidence-lock.json").read_text(encoding="utf-8"))
    if lock["manifest_sha256"] != hashlib.sha256((EVIDENCE/"manifest.json").read_bytes()).hexdigest():
        raise SystemExit("Manifest differs from evidence-lock.json")
    if [str(lock["workflow_run_id"])] != manifest["run_ids"]:
        raise SystemExit("Run identifier differs from evidence-lock.json")
    print(f"Verified {len(results)} results, {len(cands)} candidates and {len(manifest['files'])} files "
          f"from run {lock['workflow_run_id']}.")


if __name__ == "__main__":
    main()
