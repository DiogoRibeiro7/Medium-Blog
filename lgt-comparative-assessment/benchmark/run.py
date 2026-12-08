"""Isolated worker runner: fixed design, failure inventory, separate timings."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterable

# Set before numerical imports in both the driver and each worker.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from data import Case, DESIGN, check_sample, evaluate, prepare
from models import CandidateFailure, Generator, Work, fit_candidate, release_key, validation_score

Row = dict[str, Any]


def peak_rss_bytes() -> int | None:
    """Lifetime peak RSS of one isolated worker; Linux and macOS units differ."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss*1024)


def environment() -> Row:
    """Hardware/software provenance for this worker's measured resources."""
    cpu = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        path = Path("/proc/cpuinfo")
        if path.exists():
            cpu = next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                        if line.startswith("model name")), cpu)
    return dict(platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
                python=platform.python_version(), threads=1,
                git_commit=os.environ.get("GITHUB_SHA", ""),
                run_id=os.environ.get("GITHUB_RUN_ID", ""),
                run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", ""),
                design_sha256=hashlib.sha256((Path(__file__).parent/"design.json").read_bytes()).hexdigest(),
                packages={name: importlib.metadata.version(name)
                          for name in ("numpy", "scipy", "scikit-learn", "torch", "matplotlib")})


def worker(case: Case, tier: str, family: str) -> dict[str, Any]:
    """Fit all planned candidates; expose test data only after final selection."""
    if tier not in DESIGN["tiers"] or family not in DESIGN["families"]:
        raise ValueError("Outside frozen family/tier design")
    split = prepare(case)
    common = dict(**case.fields(), tier=tier, family=family, split_sha256=split.fingerprint)
    logs: list[Row] = []
    eligible: list[tuple[float, int, Generator]] = []
    timing_start, cpu_start = time.perf_counter(), time.process_time()
    for index, candidate in enumerate(DESIGN["candidates"][family]):
        work = Work()
        score, error = None, ""
        try:
            generator = fit_candidate(case, split.train, split.mu, split.sd, family, candidate, tier, work)
            score = validation_score(case, split.val, family, generator)
            eligible.append((score, index, generator))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            # Expected numerical/fit failures remain visible; programming errors
            # outside these types fail the worker and therefore the CI job.
            error = f"{type(exc).__name__}: {exc}"[:300]
        logs.append(dict(**common, index=index, candidate=candidate,
                         status="ok" if score is not None else "failed",
                         error=error, validation_energy=score, selected=False, **asdict(work)))
    best = min(eligible, key=lambda item: (item[0], item[1])) if eligible else None
    fit_wall, fit_cpu = time.perf_counter()-timing_start, time.process_time()-cpu_start
    result = dict(**common, status="no_valid_candidate", error="", selected_index=None,
                  selected_candidate="", validation_energy=None, planned_candidates=len(logs),
                  valid_candidates=len(eligible), state_bytes=None, parameters=None,
                  **{m: None for m in DESIGN["primary_metrics"]+DESIGN["secondary_metrics"]+DESIGN["context_metrics"]})
    resource = dict(**common, fit_wall_s=fit_wall, fit_cpu_s=fit_cpu,
                    release_wall_s=None, release_cpu_s=None, large_release_wall_s=None,
                    large_release_cpu_s=None, release_n=DESIGN["release_n"],
                    large_release_n=DESIGN["timing_release_n"], peak_rss_bytes=None)
    if best is not None:
        score, index, generator = best
        logs[index]["selected"] = True
        result.update(status="ok", selected_index=index, selected_candidate=logs[index]["candidate"],
                      validation_energy=score, state_bytes=generator.state_bytes,
                      parameters=generator.parameters)
        try:
            # Separate release seeds, not used to fit or choose the checkpoint.
            for phase, n, prefix in [(2, DESIGN["release_n"], "release"),
                                     (3, DESIGN["timing_release_n"], "large_release")]:
                start, cpu = time.perf_counter(), time.process_time()
                sample = check_sample(generator.sample(case.rng(release_key(family, phase)), n), n, case.d)
                resource[prefix+"_wall_s"] = time.perf_counter()-start
                resource[prefix+"_cpu_s"] = time.process_time()-cpu
                if phase == 2:
                    result.update(evaluate(case, split, sample))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            result.update(status="release_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            for metric in DESIGN["primary_metrics"]+DESIGN["secondary_metrics"]+DESIGN["context_metrics"]:
                result[metric] = None
    resource["peak_rss_bytes"] = peak_rss_bytes()
    return dict(result=result, candidates=logs, resources=resource, environment=environment())


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write all records with fixed headers and no silent schema changes."""
    if not rows:
        raise ValueError(f"Empty output: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_cell(law: str, n: int, d: int, output: Path, smoke: bool = False) -> None:
    """Run a complete cell; every family/tier has a dedicated worker process."""
    output.mkdir(parents=True, exist_ok=True)
    records: dict[str, list[Row]] = {"results": [], "candidates": [], "resources": []}
    environments: list[Row] = []
    seeds: Iterable[int] = DESIGN["seeds"][:1] if smoke else DESIGN["seeds"]
    tiers: Iterable[str] = ["small"] if smoke else DESIGN["tiers"]
    for seed in seeds:
        for tier in tiers:
            for family in DESIGN["families"]:
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--law", law,
                           "--n", str(n), "--d", str(d), "--seed", str(seed),
                           "--tier", tier, "--family", family]
                # Unexpected process crashes fail the cell; never fabricate a result.
                proc = subprocess.run(command, check=False, capture_output=True, text=True)
                if proc.returncode:
                    raise RuntimeError(f"Worker failed: {command}; exit={proc.returncode}\n{proc.stderr}\n{proc.stdout}")
                payload = json.loads(proc.stdout)
                records["results"].append(payload["result"])
                records["candidates"].extend(payload["candidates"])
                records["resources"].append(payload["resources"])
                environments.append(dict(**Case(law, n, d, seed).fields(), tier=tier,
                                         family=family, **payload["environment"]))
                print(f"{law} n={n} d={d} seed={seed} {tier} {family}: "
                      f"{payload['result']['status']}", flush=True)
    for name, rows in records.items():
        write_csv(output / (name+".csv"), rows)
    (output / "environment.json").write_text(json.dumps(environments, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", required=True, choices=DESIGN["laws"])
    parser.add_argument("--n", type=int, required=True, choices=DESIGN["training_sizes"])
    parser.add_argument("--d", type=int, required=True, choices=DESIGN["dimensions"])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tier", choices=DESIGN["tiers"])
    parser.add_argument("--family", choices=DESIGN["families"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if args.seed is None or args.tier is None or args.family is None:
            parser.error("--worker requires --seed, --tier and --family")
        print(json.dumps(worker(Case(args.law, args.n, args.d, args.seed), args.tier, args.family),
                         allow_nan=False))
    else:
        if args.output is None:
            parser.error("cell run requires --output")
        run_cell(args.law, args.n, args.d, args.output, args.smoke)


if __name__ == "__main__":
    main()
