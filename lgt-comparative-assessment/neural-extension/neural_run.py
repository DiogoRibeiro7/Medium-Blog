"""Phase C runner: the eight Phase B families plus a spline flow and a DDPM.

Each family/tier runs in an isolated worker process. Parent families are fitted
with the unchanged Phase B code (imported from ../benchmark); the two new
families with neural.py. Validation energy selects the candidate; test data are
used only after selection. Output is tab-separated.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterable

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"benchmark"))

import numpy as np
from data import Case, DESIGN as PARENT, check_sample, evaluate, prepare
from flow import energy
from models import CandidateFailure, Generator, Work, fit_candidate, release_key

PHASE: dict[str, Any] = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
FAMILIES: list[str] = PHASE["parent_families"]+PHASE["new_families"]
METRICS: list[str] = PARENT["primary_metrics"]+PARENT["secondary_metrics"]+PARENT["context_metrics"]
Row = dict[str, Any]


@dataclass
class StepWork:
    """Gradient steps and training examples of a neural candidate (zero for parent families).

    Kept here, not imported from neural.py, so parent-family workers never load PyTorch
    unless their own estimator needs it, as in Phase B.
    """
    steps: int = 0
    examples: int = 0


def candidates(family: str) -> list[str]:
    return PHASE["candidates"][family] if family in PHASE["new_families"] else PARENT["candidates"][family]


def stream(case: Case, family: str, phase: int) -> np.random.Generator:
    """Phase B keys for parent families, new keys for the new ones."""
    if family in PHASE["new_families"]:
        key = PHASE["streams"][family][("probe_key", "release_key", "timing_release_key")[phase-1]]
        return case.rng(key)
    return case.rng(release_key(family, phase))


def torch_seed(case: Case, key: int) -> int:
    return int(case.rng(key).integers(0, 2**31-1))


def fit(case: Case, split: Any, family: str, candidate: str, tier: str, work: Work, nwork: Any) -> Generator:
    """Fit on training rows only. Work counters are updated in place, also on failure."""
    if family in PHASE["parent_families"]:
        return fit_candidate(case, split.train, split.mu, split.sd, family, candidate, tier, work)
    from neural import train_diffusion, train_flow
    steps = PHASE["tiers"][tier]["neural_steps"]
    cfg = PHASE["optimisation"] | {"bins": PHASE["flow"]["bins"], "tail_bound": PHASE["flow"]["tail_bound"]}
    keys = PHASE["streams"][family]
    try:
        if family == "Flow":
            sample, size, params = train_flow(split.train, candidate, cfg, steps, torch_seed(case, keys["torch_seed_key"]),
                                              case.rng(keys["permutation_key"]), nwork)
        else:
            sample, size, params = train_diffusion(split.train, candidate, cfg, steps,
                                                   torch_seed(case, keys["torch_seed_key"]), nwork)
    except FloatingPointError as exc:
        raise CandidateFailure(str(exc)) from exc
    return Generator(sample, size, params)


def environment() -> Row:
    cpu = platform.processor() or platform.machine()
    path = Path("/proc/cpuinfo")
    if path.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in path.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    torch_build = capability = ""
    if "torch" in sys.modules:
        import torch
        torch_build, capability = torch.__version__, torch.backends.cpu.get_cpu_capability()
    return dict(platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
                python=platform.python_version(), threads=1,
                git_commit=os.environ.get("GITHUB_SHA", ""), run_id=os.environ.get("GITHUB_RUN_ID", ""),
                run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", ""),
                design_sha256=hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest(),
                parent_design_sha256=hashlib.sha256((HERE.parent/"benchmark"/"design.json").read_bytes()).hexdigest(),
                torch_build=torch_build, torch_cpu_capability=capability,
                packages={name: importlib.metadata.version(name)
                          for name in ("numpy", "scipy", "scikit-learn", "torch", "matplotlib")})


def peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss*1024)


def worker(case: Case, tier: str, family: str) -> dict[str, Any]:
    if tier not in PARENT["tiers"] or family not in FAMILIES:
        raise ValueError("Outside frozen family/tier design")
    split = prepare(case)
    common = dict(**case.fields(), tier=tier, family=family, split_sha256=split.fingerprint)
    logs: list[Row] = []
    eligible: list[tuple[float, int, Generator]] = []
    t0, c0 = time.perf_counter(), time.process_time()
    for index, candidate in enumerate(candidates(family)):
        score, error, work, nwork = None, "", Work(), StepWork()
        try:
            generator = fit(case, split, family, candidate, tier, work, nwork)
            n = PARENT["probe_n"]
            probe = check_sample(generator.sample(stream(case, family, 1), n), n, case.d)
            score = energy(probe, split.val)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation energy")
            eligible.append((score, index, generator))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            error, score = f"{type(exc).__name__}: {exc}"[:300], None
        logs.append(dict(**common, index=index, candidate=candidate,
                         status="ok" if score is not None else "failed",
                         error=error, validation_energy=score, selected=False, **asdict(work), **asdict(nwork)))
    best = min(eligible, key=lambda item: (item[0], item[1])) if eligible else None
    fit_wall, fit_cpu = time.perf_counter()-t0, time.process_time()-c0
    result = dict(**common, status="no_valid_candidate", error="", selected_index=None,
                  selected_candidate="", validation_energy=None, planned_candidates=len(logs),
                  valid_candidates=len(eligible), state_bytes=None, parameters=None,
                  **{m: None for m in METRICS})
    resource = dict(**common, fit_wall_s=fit_wall, fit_cpu_s=fit_cpu, release_wall_s=None,
                    release_cpu_s=None, large_release_wall_s=None, large_release_cpu_s=None,
                    release_n=PARENT["release_n"], large_release_n=PARENT["timing_release_n"],
                    peak_rss_bytes=None)
    if best is not None:
        score, index, generator = best
        logs[index]["selected"] = True
        result.update(status="ok", selected_index=index, selected_candidate=logs[index]["candidate"],
                      validation_energy=score, state_bytes=generator.state_bytes,
                      parameters=generator.parameters)
        try:
            for phase, n, prefix in [(2, PARENT["release_n"], "release"),
                                     (3, PARENT["timing_release_n"], "large_release")]:
                start, cpu = time.perf_counter(), time.process_time()
                sample = check_sample(generator.sample(stream(case, family, phase), n), n, case.d)
                resource[prefix+"_wall_s"] = time.perf_counter()-start
                resource[prefix+"_cpu_s"] = time.process_time()-cpu
                if phase == 2:
                    result.update(evaluate(case, split, sample))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            result.update(status="release_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            for metric in METRICS:
                result[metric] = None
    resource["peak_rss_bytes"] = peak_rss_bytes()
    return dict(result=result, candidates=logs, resources=resource, environment=environment())


def write_tsv(path: Path, rows: list[Row]) -> None:
    if not rows:
        raise ValueError(f"Empty output: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_cell(law: str, n: int, d: int, output: Path, smoke: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    records: dict[str, list[Row]] = {"results": [], "candidates": [], "resources": []}
    environments: list[Row] = []
    seeds: Iterable[int] = PARENT["seeds"][:1] if smoke else PARENT["seeds"]
    tiers: Iterable[str] = ["small"] if smoke else PARENT["tiers"]
    for seed in seeds:
        for tier in tiers:
            for family in FAMILIES:
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--law", law,
                           "--n", str(n), "--d", str(d), "--seed", str(seed), "--tier", tier,
                           "--family", family]
                proc = subprocess.run(command, check=False, capture_output=True, text=True)
                if proc.returncode:
                    raise RuntimeError(f"Worker failed: {command}; exit={proc.returncode}\n{proc.stderr}\n{proc.stdout}")
                payload = json.loads(proc.stdout)
                records["results"].append(payload["result"])
                records["candidates"].extend(payload["candidates"])
                records["resources"].append(payload["resources"])
                environments.append(dict(**Case(law, n, d, seed).fields(), tier=tier, family=family,
                                         **payload["environment"]))
                print(f"{law} n={n} d={d} seed={seed} {tier} {family}: {payload['result']['status']}", flush=True)
    for name, rows in records.items():
        write_tsv(output/(name+".tsv"), rows)
    (output/"environment.json").write_text(json.dumps(environments, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", required=True, choices=PARENT["laws"])
    parser.add_argument("--n", type=int, required=True, choices=PARENT["training_sizes"])
    parser.add_argument("--d", type=int, required=True, choices=PARENT["dimensions"])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tier", choices=PARENT["tiers"])
    parser.add_argument("--family", choices=FAMILIES)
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
