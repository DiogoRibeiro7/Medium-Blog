"""Write the structural-break benchmark: the first 100 replications of each main scenario.

    python generate_data.py            # writes data/ and prints sizes and SHA-256
    python generate_data.py --check    # regenerates and compares with the registry contract

The files are the canonical dataset ``structural-break-ar1-benchmark-2026`` of the data registry
(DiogoRibeiro7/data). They are not committed here: data/ is ignored, and the contract in
../data_sources/structural-break-ar1-benchmark-2026.json pins the registry commit, the byte
counts and the SHA-256 of each file. ``--check`` proves that this code, at these package
versions, still produces exactly the registered bytes.

Replication r of scenario s is row r of the panel that breaks_numbers.py simulates for that
scenario (the innovations are drawn row by row, see breaks_core.simulate), rounded to 8
decimals. Each row also carries the scenario's ground truth, so the file can be used to test
forecasting methods and break detectors against a known answer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import breaks_core as B

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
CONTRACT = HERE.parent / "data_sources" / "structural-break-ar1-benchmark-2026.json"
N_BENCH = 100
DECIMALS = 8
SERIES = "structural_break_benchmark_series.csv"
SCENARIOS = "structural_break_benchmark_scenarios.csv"


def scenario_rows(design: B.Design) -> list[dict[str, object]]:
    """One row per scenario: its ground truth and how to regenerate it."""
    rows = []
    for i, sc in enumerate(B.main_scenarios()):
        rows.append(
            {
                "scenario": sc.key,
                "label": sc.label,
                "break_kind": sc.kind,
                "break_index": "" if sc.tau is None else sc.tau,
                "level_shift": f"{sc.delta:g}" if sc.kind == "mean" else "",
                "sigma_after": f"{sc.sigma_after:g}" if sc.kind == "variance" else "",
                "phi_before": f"{sc.phi:g}",
                "phi_after": f"{sc.phi_after:g}" if sc.kind == "persistence" else "",
                "innovations": sc.innovations,
                "n_obs": design.n_obs,
                "burn_in": design.burn_in,
                "replications": N_BENCH,
                "seed_entropy": B.MASTER_SEED,
                "seed_spawn_key": f"0;{i}",
            }
        )
    return rows


def series_text(design: B.Design) -> str:
    """Wide CSV: scenario, replication, y_000 ... y_300."""
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["scenario", "replication", *[f"y_{t:03d}" for t in range(design.n_obs)]])
    for i, sc in enumerate(B.main_scenarios()):
        y = B.simulate(sc, design, N_BENCH, B.seed_for(0, i)).y
        for r in range(N_BENCH):
            w.writerow([sc.key, r, *[f"{v:.{DECIMALS}f}" for v in y[r]]])
    return buf.getvalue()


def scenarios_text(design: B.Design) -> str:
    rows = scenario_rows(design)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def build() -> dict[str, bytes]:
    design = B.Design()
    return {SERIES: series_text(design).encode("utf-8"), SCENARIOS: scenarios_text(design).encode("utf-8")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the registry contract instead of writing")
    args = parser.parse_args()
    files = build()
    if args.check:
        contract = json.loads(CONTRACT.read_text())
        ok = True
        for entry in contract["files"]:
            name = Path(entry["path"]).name
            data = files[name]
            digest = hashlib.sha256(data).hexdigest()
            same = digest == entry["sha256"] and len(data) == entry["bytes"]
            ok &= same
            print(f"{name}: {len(data):,} bytes, sha256 {digest} {'matches' if same else 'DIFFERS from'} the contract")
        return 0 if ok else 1
    OUT.mkdir(exist_ok=True)
    for name, data in files.items():
        (OUT / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
