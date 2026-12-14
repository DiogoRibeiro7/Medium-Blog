"""Offline check of the committed real-data evidence (no training, no network)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aggregate_real import contrasts, read, summarise, validate  # noqa: E402
from real_run import write_tsv  # noqa: E402

EV = HERE/"evidence"


def main() -> None:
    results, cands, resources = (read(EV/f"{n}.tsv") for n in ("results", "candidates", "resources"))
    env = json.loads((EV/"environment.json").read_text(encoding="utf-8"))
    validate(results, cands, resources, env)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        write_tsv(out/"summary.tsv", summarise(results, resources))
        write_tsv(out/"paired.tsv", contrasts(results))
        for name in ("summary.tsv", "paired.tsv"):
            if (out/name).read_bytes() != (EV/name).read_bytes():
                raise SystemExit(f"Recomputed {name} differs from the committed table")
    manifest = json.loads((EV/"manifest.json").read_text(encoding="utf-8"))
    if manifest["design_sha256"] != hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest():
        raise SystemExit("Design changed after the run")
    for rel, sha in manifest["files"].items():
        if hashlib.sha256((EV/rel).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Manifest mismatch: {rel}")
    lock = json.loads((HERE/"evidence-lock.json").read_text(encoding="utf-8"))
    if lock["manifest_sha256"] != hashlib.sha256((EV/"manifest.json").read_bytes()).hexdigest():
        raise SystemExit("Manifest differs from evidence-lock.json")
    if [str(lock["workflow_run_id"])] != manifest["run_ids"]:
        raise SystemExit("Run identifier differs from evidence-lock.json")
    print(f"Verified {len(results)} results, {len(cands)} candidates and {len(manifest['files'])} files "
          f"from run {lock['workflow_run_id']}.")


if __name__ == "__main__":
    main()
