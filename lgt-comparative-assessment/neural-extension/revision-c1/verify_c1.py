"""Offline check of the committed revision C.1 evidence (no training, no network)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from aggregate_c1 import PHASE_C, contrasts, validate  # noqa: E402
from aggregate import indexed, read, summarise  # noqa: E402
from neural_run import write_tsv  # noqa: E402

EV = HERE/"evidence"


def main() -> None:
    results, cands, resources = (read(EV/f"{n}.tsv") for n in ("results", "candidates", "resources"))
    env = json.loads((EV/"environment.json").read_text(encoding="utf-8"))
    phase_c = indexed(read(PHASE_C/"results.tsv"))
    validate(results, cands, resources, env, phase_c)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        write_tsv(out/"summary.tsv", summarise(results, resources))
        write_tsv(out/"paired.tsv", contrasts(results, phase_c))
        for name in ("summary.tsv", "paired.tsv"):
            if (out/name).read_bytes() != (EV/name).read_bytes():
                raise SystemExit(f"Recomputed {name} differs from the committed table")
    manifest = json.loads((EV/"manifest.json").read_text(encoding="utf-8"))
    if manifest["design_sha256"] != hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest():
        raise SystemExit("Revision design changed after the run")
    if manifest["phase_c_results_sha256"] != hashlib.sha256((PHASE_C/"results.tsv").read_bytes()).hexdigest():
        raise SystemExit("Phase C results changed after the revision run")
    for rel, sha in manifest["files"].items():
        if hashlib.sha256((EV/rel).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Manifest mismatch: {rel}")
    lock = json.loads((HERE/"evidence-lock.json").read_text(encoding="utf-8"))
    if lock["manifest_sha256"] != hashlib.sha256((EV/"manifest.json").read_bytes()).hexdigest():
        raise SystemExit("Manifest differs from evidence-lock.json")
    if [str(lock["workflow_run_id"])] != manifest["run_ids"]:
        raise SystemExit("Run identifier differs from evidence-lock.json")
    print(f"Verified {len(results)} revision results and {len(manifest['files'])} files from run {lock['workflow_run_id']}.")


if __name__ == "__main__":
    main()
