"""Ten-family Part 12 benchmark on the three real populations of design.json.

A cell (population, n, d) builds its population table once, then runs every
seed, setting and family in an isolated worker process that reads the saved
table. Parent families use the unchanged Phase B code, Flow the Phase C code,
and Diffusion the Phase C training with the revision C.1 sampler. Validation
energy selects; test rows are used only after selection. Output is TSV.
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
from typing import Any

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"benchmark"))
sys.path.append(str(HERE.parent/"neural-extension"))
sys.path.append(str(HERE.parent/"neural-extension"/"revision-c1"))

import numpy as np  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402
from data import DESIGN as PARENT, check_sample, es95, membership_auc  # noqa: E402
from flow import energy  # noqa: E402
from models import CandidateFailure, Generator, Work, fit_candidate, release_key  # noqa: E402

DESIGN: dict[str, Any] = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
PHASE_C: dict[str, Any] = json.loads((HERE.parent/"neural-extension"/"design.json").read_text(encoding="utf-8"))
C1: dict[str, Any] = json.loads((HERE.parent/"neural-extension"/"revision-c1"/"design.json").read_text(encoding="utf-8"))
POPULATIONS: list[str] = list(DESIGN["populations"])
FAMILIES: list[str] = DESIGN["families"]
PARENT_FAMILIES = ["Gaussian", "Bootstrap", "GMM", "KDE", "Mean-only", "LGT", "VAE"]
METRICS: list[str] = DESIGN["metrics"]["primary"]+DESIGN["metrics"]["secondary"]+DESIGN["metrics"]["context"]
Row = dict[str, Any]


@dataclass(frozen=True)
class RealCase:
    """One group; duck-types the Phase B Case for the reused estimators."""
    population: str
    n: int
    d: int
    seed: int

    def __post_init__(self) -> None:
        if (self.population not in POPULATIONS or self.n not in DESIGN["training_sizes"]
                or str(self.d) not in DESIGN["dimensions"] or self.seed not in DESIGN["seeds"]):
            raise ValueError(f"Outside frozen design: {self}")

    @property
    def law(self) -> str:
        return self.population

    def rng(self, key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([
            *DESIGN["namespace"], POPULATIONS.index(self.population), self.n, self.d, self.seed, key]))

    def fields(self) -> dict[str, str | int]:
        return dict(population=self.population, n=self.n, d=self.d, seed=self.seed)


@dataclass
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    oracle: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    fingerprint: str


@dataclass
class StepWork:
    steps: int = 0
    examples: int = 0


def prepare(case: RealCase, table: np.ndarray) -> Splits:
    """Disjoint train/validation/test/oracle rows from one permutation, standardised by training moments."""
    sizes = [case.n, DESIGN["validation_n"], DESIGN["test_n"], DESIGN["oracle_n"]]
    if len(table) < sum(sizes):
        raise ValueError("Population too small for the frozen split")
    order = case.rng(1).permutation(len(table))[:sum(sizes)]
    cuts = np.cumsum([0]+sizes)
    parts = [table[order[a:b], :case.d] for a, b in zip(cuts[:-1], cuts[1:])]
    mu, sd = parts[0].mean(axis=0), parts[0].std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("Degenerate training scale")
    train, val, test, oracle = ((x-mu)/sd for x in parts)
    h = hashlib.sha256()
    for x in (train, val, test, oracle):
        h.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    return Splits(train, val, test, oracle, mu, sd, h.hexdigest())


def candidates(family: str) -> list[str]:
    if family == "Flow":
        return PHASE_C["candidates"]["Flow"]
    if family == "Diffusion":
        return C1["candidates"]
    if family == "Oracle":
        return PARENT["candidates"]["Oracle"]
    return PARENT["candidates"][family]


def stream(case: RealCase, family: str, phase: int) -> np.random.Generator:
    if family == "Flow":
        return case.rng(PHASE_C["streams"]["Flow"][("probe_key", "release_key", "timing_release_key")[phase-1]])
    if family == "Diffusion":
        return case.rng(C1["streams"][("probe_key", "release_key", "timing_release_key")[phase-1]])
    return case.rng(release_key(family, phase))


def torch_seed(case: RealCase, key: int) -> int:
    return int(case.rng(key).integers(0, 2**31-1))


def fit(case: RealCase, split: Splits, family: str, candidate: str, tier: str, work: Work, nwork: StepWork) -> Generator:
    if family in PARENT_FAMILIES:
        return fit_candidate(case, split.train, split.mu, split.sd, family, candidate, tier, work)
    if family == "Oracle":
        pool = split.oracle

        def sample(rng: np.random.Generator, n: int) -> np.ndarray:
            index = rng.choice(len(pool), n, replace=False) if n <= len(pool) else rng.integers(0, len(pool), n)
            return pool[index].copy()
        return Generator(sample, pool.nbytes, 0)
    steps = PHASE_C["tiers"][tier]["neural_steps"]
    cfg = PHASE_C["optimisation"] | {"bins": PHASE_C["flow"]["bins"], "tail_bound": PHASE_C["flow"]["tail_bound"]}
    try:
        if family == "Flow":
            from neural import train_flow
            keys = PHASE_C["streams"]["Flow"]
            sample, size, params = train_flow(split.train, candidate, cfg, steps, torch_seed(case, keys["torch_seed_key"]),
                                              case.rng(keys["permutation_key"]), nwork)
        else:
            from ddpm_clip import train_diffusion_clip
            sample, size, params = train_diffusion_clip(split.train, candidate, cfg, steps,
                                                        torch_seed(case, C1["streams"]["torch_seed_key"]),
                                                        C1["clip_bound"], nwork)
    except FloatingPointError as exc:
        raise CandidateFailure(str(exc)) from exc
    return Generator(sample, size, params)


def evaluate(split: Splits, release: np.ndarray) -> dict[str, float]:
    train, val, test = split.train, split.val, split.test
    med = np.median(train[:, :2], axis=0)
    top = np.quantile(train[:, :2], .9, axis=0)

    def quadrant(x: np.ndarray) -> float:
        return float(np.mean(np.all(x[:, :2] > med, axis=1)))

    def joint_tail(x: np.ndarray) -> float:
        return float(np.mean(np.all(x[:, :2] > top, axis=1)))
    nn = cdist(release, train).min(axis=1)
    return dict(
        energy=energy(release, test), structured_energy=energy(release[:, :2], test[:, :2]),
        marginal_w1=float(np.mean([wasserstein_distance(release[:, j], test[:, j]) for j in range(train.shape[1])])),
        quadrant_mass_error=abs(quadrant(release)-quadrant(test)),
        joint_tail_error=abs(joint_tail(release)-joint_tail(test)),
        es95_error=abs(es95(release)-es95(test)),
        close=float(np.mean(nn < np.quantile(cdist(val, train).min(axis=1), .05))),
        exact=float(np.mean(nn <= 1e-10)),
        mia_auc=membership_auc(release, train, test),
    )


def environment() -> Row:
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((l.split(":", 1)[1].strip() for l in info.read_text().splitlines() if l.startswith("model name")), cpu)
    torch_build = capability = ""
    if "torch" in sys.modules:
        import torch
        torch_build, capability = torch.__version__, torch.backends.cpu.get_cpu_capability()
    return dict(platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(), python=platform.python_version(),
                threads=1, git_commit=os.environ.get("GITHUB_SHA", ""), run_id=os.environ.get("GITHUB_RUN_ID", ""),
                run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", ""),
                design_sha256=hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest(),
                torch_build=torch_build, torch_cpu_capability=capability,
                packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "torch", "matplotlib")})


def peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss*1024)


def worker(case: RealCase, tier: str, family: str, table_path: Path, table_sha: str) -> dict[str, Any]:
    if tier not in PARENT["tiers"] or family not in FAMILIES:
        raise ValueError("Outside frozen family/tier design")
    table = np.load(table_path, allow_pickle=False)
    if hashlib.sha256(np.ascontiguousarray(table, dtype="<f8").tobytes()).hexdigest() != table_sha:
        raise ValueError("Population table changed")
    split = prepare(case, table)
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
        logs.append(dict(**common, index=index, candidate=candidate, status="ok" if score is not None else "failed",
                         error=error, validation_energy=score, selected=False, **asdict(work), **asdict(nwork)))
    best = min(eligible, key=lambda e: (e[0], e[1])) if eligible else None
    fit_wall, fit_cpu = time.perf_counter()-t0, time.process_time()-c0
    result = dict(**common, status="no_valid_candidate", error="", selected_index=None, selected_candidate="",
                  validation_energy=None, planned_candidates=len(logs), valid_candidates=len(eligible),
                  state_bytes=None, parameters=None, **{m: None for m in METRICS})
    resource = dict(**common, fit_wall_s=fit_wall, fit_cpu_s=fit_cpu, release_wall_s=None, release_cpu_s=None,
                    large_release_wall_s=None, large_release_cpu_s=None, release_n=PARENT["release_n"],
                    large_release_n=PARENT["timing_release_n"], peak_rss_bytes=None)
    if best is not None:
        score, index, generator = best
        logs[index]["selected"] = True
        result.update(status="ok", selected_index=index, selected_candidate=logs[index]["candidate"],
                      validation_energy=score, state_bytes=generator.state_bytes, parameters=generator.parameters)
        try:
            for phase, n, prefix in [(2, PARENT["release_n"], "release"), (3, PARENT["timing_release_n"], "large_release")]:
                start, cpu = time.perf_counter(), time.process_time()
                sample = check_sample(generator.sample(stream(case, family, phase), n), n, case.d)
                resource[prefix+"_wall_s"] = time.perf_counter()-start
                resource[prefix+"_cpu_s"] = time.process_time()-cpu
                if phase == 2:
                    result.update(evaluate(split, sample))
        except (CandidateFailure, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            result.update(status="release_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            for m in METRICS:
                result[m] = None
    resource["peak_rss_bytes"] = peak_rss_bytes()
    return dict(result=result, candidates=logs, resources=resource, environment=environment())


def write_tsv(path: Path, rows: list[Row]) -> None:
    if not rows:
        raise ValueError(f"Empty output: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_cell(population: str, n: int, d: int, output: Path, smoke: bool) -> None:
    from populations import save
    output.mkdir(parents=True, exist_ok=True)
    table_path = output/"population.npy"
    table_sha = save(population, table_path)
    records: dict[str, list[Row]] = {"results": [], "candidates": [], "resources": []}
    envs: list[Row] = []
    for seed in (DESIGN["seeds"][:1] if smoke else DESIGN["seeds"]):
        for tier in (["small"] if smoke else PARENT["tiers"]):
            for family in FAMILIES:
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--population", population,
                       "--n", str(n), "--d", str(d), "--seed", str(seed), "--tier", tier, "--family", family,
                       "--table", str(table_path), "--table-sha", table_sha]
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode:
                    raise RuntimeError(f"Worker failed: {cmd}\n{proc.stderr}\n{proc.stdout}")
                payload = json.loads(proc.stdout)
                records["results"].append(payload["result"])
                records["candidates"].extend(payload["candidates"])
                records["resources"].append(payload["resources"])
                envs.append(dict(**RealCase(population, n, d, seed).fields(), tier=tier, family=family,
                                 table_sha256=table_sha, table_rows=int(np.load(table_path).shape[0]),
                                 **payload["environment"]))
                print(f"{population} n={n} d={d} seed={seed} {tier} {family}: {payload['result']['status']}", flush=True)
    table_path.unlink()
    for name, rows in records.items():
        write_tsv(output/(name+".tsv"), rows)
    (output/"environment.json").write_text(json.dumps(envs, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--population", required=True, choices=POPULATIONS)
    p.add_argument("--n", type=int, required=True, choices=DESIGN["training_sizes"])
    p.add_argument("--d", type=int, required=True, choices=[int(k) for k in DESIGN["dimensions"]])
    p.add_argument("--worker", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--tier", choices=PARENT["tiers"])
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--table", type=Path)
    p.add_argument("--table-sha")
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(RealCase(a.population, a.n, a.d, a.seed), a.tier, a.family, a.table, a.table_sha),
                         allow_nan=False))
    else:
        if a.output is None:
            p.error("cell run requires --output")
        run_cell(a.population, a.n, a.d, a.output, a.smoke)


if __name__ == "__main__":
    main()
