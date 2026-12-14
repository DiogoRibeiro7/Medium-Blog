"""Revision C.1 runner: the Diffusion-clip family on the Phase B/C splits, one worker per tier."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import neural_run as base  # noqa: E402  (sets thread limits and the benchmark path)
from data import Case, DESIGN as PARENT, check_sample, evaluate, prepare  # noqa: E402
from flow import energy  # noqa: E402
from models import CandidateFailure, Work  # noqa: E402
import numpy as np  # noqa: E402

REVISION: dict[str, Any] = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
FAMILY = REVISION["family"]


def worker(case: Case, tier: str) -> dict[str, Any]:
    from ddpm_clip import train_diffusion_clip
    split = prepare(case)
    common = dict(**case.fields(), tier=tier, family=FAMILY, split_sha256=split.fingerprint)
    cfg = base.PHASE["optimisation"]
    keys = REVISION["streams"]
    logs, eligible = [], []
    t0, c0 = time.perf_counter(), time.process_time()
    for index, candidate in enumerate(REVISION["candidates"]):
        score, error, work, nwork = None, "", Work(), base.StepWork()
        try:
            try:
                sample, size, params = train_diffusion_clip(
                    split.train, candidate, cfg, REVISION["tiers"][tier]["neural_steps"],
                    base.torch_seed(case, keys["torch_seed_key"]), REVISION["clip_bound"], nwork)
            except FloatingPointError as exc:
                raise CandidateFailure(str(exc)) from exc
            n = PARENT["probe_n"]
            probe = check_sample(sample(case.rng(keys["probe_key"]), n), n, case.d)
            score = energy(probe, split.val)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation energy")
            eligible.append((score, index, sample, size, params))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            error, score = f"{type(exc).__name__}: {exc}"[:300], None
        logs.append(dict(**common, index=index, candidate=candidate, status="ok" if score is not None else "failed",
                         error=error, validation_energy=score, selected=False, **asdict(work), **asdict(nwork)))
    best = min(eligible, key=lambda e: (e[0], e[1])) if eligible else None
    fit_wall, fit_cpu = time.perf_counter()-t0, time.process_time()-c0
    result = dict(**common, status="no_valid_candidate", error="", selected_index=None, selected_candidate="",
                  validation_energy=None, planned_candidates=len(logs), valid_candidates=len(eligible),
                  state_bytes=None, parameters=None, **{m: None for m in base.METRICS})
    resource = dict(**common, fit_wall_s=fit_wall, fit_cpu_s=fit_cpu, release_wall_s=None, release_cpu_s=None,
                    large_release_wall_s=None, large_release_cpu_s=None, release_n=PARENT["release_n"],
                    large_release_n=PARENT["timing_release_n"], peak_rss_bytes=None)
    if best is not None:
        score, index, sample, size, params = best
        logs[index]["selected"] = True
        result.update(status="ok", selected_index=index, selected_candidate=logs[index]["candidate"],
                      validation_energy=score, state_bytes=size, parameters=params)
        try:
            for phase, n, prefix in [(keys["release_key"], PARENT["release_n"], "release"),
                                     (keys["timing_release_key"], PARENT["timing_release_n"], "large_release")]:
                start, cpu = time.perf_counter(), time.process_time()
                x = check_sample(sample(case.rng(phase), n), n, case.d)
                resource[prefix+"_wall_s"] = time.perf_counter()-start
                resource[prefix+"_cpu_s"] = time.process_time()-cpu
                if prefix == "release":
                    result.update(evaluate(case, split, x))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            result.update(status="release_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            for m in base.METRICS:
                result[m] = None
    resource["peak_rss_bytes"] = base.peak_rss_bytes()
    env = base.environment()
    env["design_sha256"] = hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()
    return dict(result=result, candidates=logs, resources=resource, environment=env)


def run_cell(law: str, n: int, d: int, output: Path, smoke: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    records: dict[str, list] = {"results": [], "candidates": [], "resources": []}
    envs = []
    for seed in (PARENT["seeds"][:1] if smoke else PARENT["seeds"]):
        for tier in (["small"] if smoke else PARENT["tiers"]):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--law", law, "--n", str(n),
                   "--d", str(d), "--seed", str(seed), "--tier", tier]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"Worker failed: {cmd}\n{proc.stderr}\n{proc.stdout}")
            payload = json.loads(proc.stdout)
            records["results"].append(payload["result"])
            records["candidates"].extend(payload["candidates"])
            records["resources"].append(payload["resources"])
            envs.append(dict(**Case(law, n, d, seed).fields(), tier=tier, family=FAMILY, **payload["environment"]))
            print(f"{law} n={n} d={d} seed={seed} {tier} {FAMILY}: {payload['result']['status']}", flush=True)
    for name, rows in records.items():
        base.write_tsv(output/(name+".tsv"), rows)
    (output/"environment.json").write_text(json.dumps(envs, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--law", required=True, choices=PARENT["laws"])
    p.add_argument("--n", type=int, required=True, choices=PARENT["training_sizes"])
    p.add_argument("--d", type=int, required=True, choices=PARENT["dimensions"])
    p.add_argument("--worker", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--tier", choices=PARENT["tiers"])
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(Case(a.law, a.n, a.d, a.seed), a.tier), allow_nan=False))
    else:
        run_cell(a.law, a.n, a.d, a.output, a.smoke)


if __name__ == "__main__":
    main()
