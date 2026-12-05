"""Simulated annealing for feature selection, measured on data it never saw.

Companion to the rewritten Medium story "Simulated Annealing for Feature Selection"
(first published in 2023 as "Optimizing Machine Learning Models using Simulated Annealing").

The study compares seven ways of choosing the inputs of one linear classifier:

* all features (no selection), with the ridge penalty fixed and with it tuned on the validation set;
* the lasso, with its penalty chosen on the validation set;
* forward stepwise selection, scored on the validation set;
* simulated annealing over feature subsets, scored on the validation set, at three budgets,
  started from a random half of the features, and once more started from a sparse random subset;
* random search over subsets with the largest annealing budget;
* simulated annealing scored by 5-fold cross-validation inside the training set.

Every method sees the same training and validation rows and none of them sees the test rows.
For each choice the script records the score that guided the search, the test AUC of the same
model, and their difference, which is how much the search criterion flatters the subset.

Four public datasets (SECOM, Sonar, Spambase, Ionosphere) are downloaded from pinned sources and
checked against SHA-256 digests. A simulation with ten known informative features measures how
many of them each method finds. Every number quoted in the article is printed by this script.

Usage:
    python analysis.py            # full study, 30 splits per dataset, writes results/
    python analysis.py --quick    # 2 splits and small budgets, writes results/quick/
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from sklearn.linear_model import lasso_path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"

SEED = 20261205
RIDGE_LAMBDA = 1.0
RIDGE_GRID = tuple(float(v) for v in np.logspace(-2, 4, 25))
SA_BUDGETS = (250, 1000, 4000)
SA_CALIBRATION_MOVES = 50
SA_FINAL_TEMPERATURE_RATIO = 0.01
SA_START_DENSITY = 0.5
SA_SPARSE_START_DENSITY = 0.1
RANDOM_BUDGET = 4000 + SA_CALIBRATION_MOVES
CV_BUDGET = 1000
CV_FOLDS = 5
FORWARD_MAX = 30
MAX_MISSING_SHARE = 0.5

PMLB_COMMIT = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
PMLB_MEDIA = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/{PMLB_COMMIT}/datasets"

SOURCES: dict[str, dict[str, object]] = {
    "secom.data": {
        "sha256": "4503bdb42e63687d1c7586bdc1796df9a7cb5ae9cc9c0443d84957a446de3aaf",
        "urls": [
            "https://raw.githubusercontent.com/Aylin1/SECOM_Project/"
            "c6e3cc0a06b60155aafb6c06bb7cb39b7cf96d14/data/secom.data",
            "https://raw.githubusercontent.com/halinh1512/Predictive-Model-Semiconductor-SECOM/"
            "a4aff0133c2e2dce5311721fdb3874f7c3b956ba/Data/secom.data",
        ],
    },
    "secom_labels.data": {
        "sha256": "2fb2e8b5dfe77ba96ecf0960ff00f2ba9311795383a8342d4588a7cb37c816ef",
        "urls": [
            "https://raw.githubusercontent.com/Aylin1/SECOM_Project/"
            "c6e3cc0a06b60155aafb6c06bb7cb39b7cf96d14/data/secom_labels.data",
            "https://raw.githubusercontent.com/halinh1512/Predictive-Model-Semiconductor-SECOM/"
            "a4aff0133c2e2dce5311721fdb3874f7c3b956ba/Data/secom_labels.data",
        ],
    },
    "sonar.tsv.gz": {
        "sha256": "64378cabaecdb50e2e1e644c1d6bc359f0627ebe313870ad09e1e41ed972529b",
        "urls": [f"{PMLB_MEDIA}/sonar/sonar.tsv.gz"],
    },
    "spambase.tsv.gz": {
        "sha256": "735e8d43f7ee78ac54ca17404510e95f4c8b364a721e4d9532a1b3221ed70961",
        "urls": [f"{PMLB_MEDIA}/spambase/spambase.tsv.gz"],
    },
    "ionosphere.tsv.gz": {
        "sha256": "adb6fc877404f2b55f6d59fc7322265c733f5cf0ae6d7c2e52c3468733630023",
        "urls": [f"{PMLB_MEDIA}/ionosphere/ionosphere.tsv.gz"],
    },
}

DATASETS = ("secom", "sonar", "spambase", "ionosphere", "simulation")

# Simulation design: 20 blocks of 10 correlated features, one informative feature per block in
# the first ten blocks, so every informative feature has nine correlated look-alikes.
SIM_N = 600
SIM_BLOCKS = 20
SIM_BLOCK_SIZE = 10
SIM_RHO = 0.6
SIM_INFORMATIVE = tuple(range(0, 10 * SIM_BLOCK_SIZE, SIM_BLOCK_SIZE))
SIM_BETA = 0.45


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache: Path = CACHE) -> bytes:
    """Return the bytes of a pinned source file, downloading it once into ``cache``.

    The file is accepted only if its SHA-256 digest matches the pinned value; mirrors are tried
    in order. Raises ``RuntimeError`` if no mirror returns the expected bytes.
    """
    spec = SOURCES[name]
    path = cache / name
    if path.exists() and sha256_bytes(path.read_bytes()) == spec["sha256"]:
        return path.read_bytes()
    cache.mkdir(parents=True, exist_ok=True)
    for url in spec["urls"]:  # type: ignore[union-attr]
        try:
            body = urllib.request.urlopen(str(url), timeout=120).read()
        except Exception as exc:  # network errors are reported, then the next mirror is tried
            print(f"# download failed from {url}: {exc}", file=sys.stderr)
            continue
        if sha256_bytes(body) == spec["sha256"]:
            path.write_bytes(body)
            return body
        print(f"# hash mismatch for {url}", file=sys.stderr)
    raise RuntimeError(f"no pinned copy of {name} could be verified")


def load_secom() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """SECOM: 1,567 production runs, 590 sensor readings, label 1 for a failed run."""
    X = np.loadtxt(io.BytesIO(fetch("secom.data")))
    labels = [line.split()[0] for line in fetch("secom_labels.data").decode().splitlines() if line.strip()]
    y = (np.array(labels, dtype=int) == 1).astype(int)
    return X, y, [f"sensor_{j + 1}" for j in range(X.shape[1])]


def load_pmlb(name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """A PMLB copy of a UCI dataset: tab-separated, target column ``target`` coded 0/1."""
    text = gzip.decompress(fetch(f"{name}.tsv.gz")).decode()
    lines = text.strip().splitlines()
    header = lines[0].split("\t")
    data = np.array([[float(v) for v in line.split("\t")] for line in lines[1:]])
    t = header.index("target")
    X = np.delete(data, t, axis=1)
    y = data[:, t].astype(int)
    return X, y, [h for i, h in enumerate(header) if i != t]


def simulate(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Gaussian features in correlated blocks and a logistic outcome driven by ten of them."""
    p = SIM_BLOCKS * SIM_BLOCK_SIZE
    shared = rng.standard_normal((SIM_N, SIM_BLOCKS))
    own = rng.standard_normal((SIM_N, p))
    X = math.sqrt(SIM_RHO) * np.repeat(shared, SIM_BLOCK_SIZE, axis=1) + math.sqrt(1 - SIM_RHO) * own
    beta = np.zeros(p)
    beta[list(SIM_INFORMATIVE)] = SIM_BETA
    prob = 1.0 / (1.0 + np.exp(-(X @ beta)))
    y = (rng.random(SIM_N) < prob).astype(int)
    return X, y, [f"x{j}" for j in range(p)]


def load(name: str, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one study dataset; the simulation draws a fresh sample from ``rng``."""
    if name == "secom":
        return load_secom()
    if name == "simulation":
        assert rng is not None
        return simulate(rng)
    return load_pmlb(name)


# --------------------------------------------------------------------------------------------
# Splits and preprocessing
# --------------------------------------------------------------------------------------------


def stratified_split(
    y: np.ndarray, rng: np.random.Generator, shares: tuple[float, float] = (0.5, 0.25)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split row indices into train, validation and test, keeping the class shares in each."""
    parts: list[list[int]] = [[], [], []]
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n_tr = int(round(shares[0] * len(idx)))
        n_va = int(round(shares[1] * len(idx)))
        parts[0] += idx[:n_tr].tolist()
        parts[1] += idx[n_tr : n_tr + n_va].tolist()
        parts[2] += idx[n_tr + n_va :].tolist()
    return tuple(np.sort(np.array(p, dtype=int)) for p in parts)  # type: ignore[return-value]


@dataclass
class Prepared:
    """Standardized design matrices for one split, and the original indices of kept columns."""

    Xtr: np.ndarray
    Xva: np.ndarray
    Xte: np.ndarray
    ytr: np.ndarray
    yva: np.ndarray
    yte: np.ndarray
    kept: np.ndarray


def prepare(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> Prepared:
    """Drop, impute and standardize using the training rows only."""
    Xtr = X[tr]
    keep = np.isnan(Xtr).mean(axis=0) <= MAX_MISSING_SHARE
    med = np.nanmedian(Xtr[:, keep], axis=0)

    def impute(A: np.ndarray) -> np.ndarray:
        A = A[:, keep].copy()
        rows, cols = np.nonzero(np.isnan(A))
        A[rows, cols] = med[cols]
        return A

    A_tr, A_va, A_te = impute(Xtr), impute(X[va]), impute(X[te])
    sd = A_tr.std(axis=0)
    ok = sd > 1e-9
    mu = A_tr.mean(axis=0)
    kept = np.flatnonzero(keep)[ok]

    def scale(A: np.ndarray) -> np.ndarray:
        return (A[:, ok] - mu[ok]) / sd[ok]

    return Prepared(scale(A_tr), scale(A_va), scale(A_te), y[tr], y[va], y[te], kept)


# --------------------------------------------------------------------------------------------
# Model and scores
# --------------------------------------------------------------------------------------------


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form, ties counted as one half)."""
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hanley_mcneil_se(a: float, n1: int, n0: int) -> float:
    """Standard error of an AUC ``a`` estimated from ``n1`` positives and ``n0`` negatives.

    Hanley and McNeil (1982), with the exponential approximations Q1 = a / (2 - a) and
    Q2 = 2a^2 / (1 + a).
    """
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return math.sqrt(var)


class RidgeClassifier:
    """Ridge regression on labels coded -1/+1, solved for any feature subset from one Gram matrix.

    With centred features and centred labels this is the least-squares (Fisher) linear
    discriminant with a ridge penalty ``lam``. Precomputing ``X'X`` and ``X'y`` makes each subset
    cost one small Cholesky solve, which is what lets the searches run thousands of evaluations.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, lam: float = RIDGE_LAMBDA) -> None:
        t = np.where(y == 1, 1.0, -1.0)
        mean = X.mean(axis=0)
        n = X.shape[0]
        self.G = X.T @ X - n * np.outer(mean, mean)
        self.b = X.T @ (t - t.mean())
        self.lam = lam

    def coef(self, subset: np.ndarray) -> np.ndarray:
        """Coefficients of the model restricted to the column indices in ``subset``."""
        A = self.G[np.ix_(subset, subset)] + self.lam * np.eye(len(subset))
        return cho_solve(cho_factor(A), self.b[subset])

    def score(self, subset: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Linear scores of rows ``X`` for the model fitted on ``subset``."""
        return X[:, subset] @ self.coef(subset)


class HoldoutObjective:
    """AUC on the validation rows of a model fitted on the training rows."""

    def __init__(self, P: Prepared) -> None:
        self.model = RidgeClassifier(P.Xtr, P.ytr)
        self.Xva, self.yva = P.Xva, P.yva
        self.evaluations = 0

    def __call__(self, mask: np.ndarray) -> float:
        self.evaluations += 1
        S = np.flatnonzero(mask)
        return auc(self.yva, self.model.score(S, self.Xva))


class CVObjective:
    """Mean AUC over ``folds`` stratified folds of the training rows."""

    def __init__(self, P: Prepared, rng: np.random.Generator, folds: int = CV_FOLDS) -> None:
        assign = np.empty(len(P.ytr), dtype=int)
        for cls in (0, 1):
            idx = rng.permutation(np.flatnonzero(P.ytr == cls))
            assign[idx] = np.arange(len(idx)) % folds
        self.parts = []
        for f in range(folds):
            fit, out = assign != f, assign == f
            self.parts.append((RidgeClassifier(P.Xtr[fit], P.ytr[fit]), P.Xtr[out], P.ytr[out]))
        self.evaluations = 0

    def __call__(self, mask: np.ndarray) -> float:
        self.evaluations += 1
        S = np.flatnonzero(mask)
        return float(np.mean([auc(y, m.score(S, X)) for m, X, y in self.parts]))


# --------------------------------------------------------------------------------------------
# Search methods
# --------------------------------------------------------------------------------------------


@dataclass
class Choice:
    """A selected subset (column indices into the prepared matrices) and its search score."""

    subset: np.ndarray
    criterion: float
    trace: list[tuple[int, float, list[int]]] = field(default_factory=list)
    start_size: int | None = None


def acceptance_probability(delta: float, temperature: float) -> float:
    """Metropolis rule for a maximisation: always accept gains, accept a loss ``delta`` < 0
    with probability exp(delta / temperature)."""
    if delta >= 0:
        return 1.0
    if temperature <= 0:
        return 0.0
    return math.exp(delta / temperature)


def simulated_annealing(
    p: int,
    objective: Callable[[np.ndarray], float],
    budget: int,
    rng: np.random.Generator,
    keep_trace: bool = False,
    start_density: float = SA_START_DENSITY,
) -> Choice:
    """Anneal over feature subsets with single-feature flips and geometric cooling.

    The start is a random subset (each feature in with probability ``start_density``). The
    starting temperature makes the median loss seen in ``SA_CALIBRATION_MOVES`` random flips
    acceptable with probability one half; the final temperature is ``SA_FINAL_TEMPERATURE_RATIO``
    times it. The best subset visited is returned.
    """
    mask = rng.random(p) < start_density
    if not mask.any():
        mask[rng.integers(p)] = True
    start_size = int(mask.sum())
    current = objective(mask)
    losses = []
    for _ in range(SA_CALIBRATION_MOVES):
        cand = mask.copy()
        cand[rng.integers(p)] ^= True
        if cand.any():
            d = objective(cand) - current
            if d < 0:
                losses.append(-d)
    t0 = (float(np.median(losses)) if losses else 1e-3) / math.log(2.0)
    t_end = t0 * SA_FINAL_TEMPERATURE_RATIO
    best, best_value = mask.copy(), current
    trace = [(0, current, np.flatnonzero(mask).tolist())] if keep_trace else []
    for k in range(budget):
        temperature = t0 * (t_end / t0) ** (k / max(budget - 1, 1))
        cand = mask.copy()
        cand[rng.integers(p)] ^= True
        if not cand.any():
            continue
        value = objective(cand)
        if rng.random() < acceptance_probability(value - current, temperature):
            mask, current = cand, value
        if value > best_value:
            best, best_value = cand.copy(), value
            if keep_trace:
                trace.append((k + 1, value, np.flatnonzero(best).tolist()))
    return Choice(np.flatnonzero(best), best_value, trace, start_size)


def random_search(p: int, objective: Callable[[np.ndarray], float], budget: int, rng: np.random.Generator) -> Choice:
    """Best of ``budget`` random subsets, each feature in with probability one half."""
    best, best_value = None, -np.inf
    for _ in range(budget):
        mask = rng.random(p) < 0.5
        if not mask.any():
            continue
        value = objective(mask)
        if value > best_value:
            best, best_value = mask, value
    assert best is not None
    return Choice(np.flatnonzero(best), best_value)


def forward_stepwise(p: int, objective: Callable[[np.ndarray], float], max_size: int = FORWARD_MAX) -> Choice:
    """Greedy forward selection; returns the step with the best criterion along the path."""
    mask = np.zeros(p, dtype=bool)
    path: list[tuple[float, np.ndarray]] = []
    for _ in range(min(max_size, p)):
        best_j, best_value = -1, -np.inf
        for j in np.flatnonzero(~mask):
            mask[j] = True
            value = objective(mask)
            mask[j] = False
            if value > best_value:
                best_j, best_value = j, value
        mask[best_j] = True
        path.append((best_value, np.flatnonzero(mask)))
    k = int(np.argmax([v for v, _ in path]))
    return Choice(path[k][1], path[k][0])


def lasso_choice(P: Prepared, n_alphas: int = 40) -> tuple[Choice, np.ndarray]:
    """Lasso path on the labels; the penalty with the best validation AUC is kept."""
    t = np.where(P.ytr == 1, 1.0, -1.0)
    tc = t - t.mean()
    alpha_max = float(np.max(np.abs(P.Xtr.T @ tc))) / len(tc)
    alphas = alpha_max * np.logspace(0, -2, n_alphas)
    _, coefs, _ = lasso_path(P.Xtr, tc, alphas=alphas, max_iter=50000)
    best_value, best_k = -np.inf, None
    for k in range(coefs.shape[1]):
        if not np.any(coefs[:, k]):
            continue
        value = auc(P.yva, P.Xva @ coefs[:, k])
        if value > best_value:
            best_value, best_k = value, k
    assert best_k is not None
    w = coefs[:, best_k]
    return Choice(np.flatnonzero(w), best_value), w


# --------------------------------------------------------------------------------------------
# One split
# --------------------------------------------------------------------------------------------


def seed_for(dataset: str, rep: int) -> np.random.SeedSequence:
    """Independent, reproducible stream for one dataset and one split."""
    return np.random.SeedSequence([SEED, DATASETS.index(dataset), rep])


def run_split(task: tuple[str, int, dict]) -> dict:
    """Run every method on one split of one dataset and return a record of the results."""
    dataset, rep, cfg = task
    rng = np.random.default_rng(seed_for(dataset, rep))
    X, y, names = load(dataset, rng)
    tr, va, te = stratified_split(y, rng)
    P = prepare(X, y, tr, va, te)
    p = P.Xtr.shape[1]
    final = RidgeClassifier(P.Xtr, P.ytr)
    truth = set(SIM_INFORMATIVE) if dataset == "simulation" else None
    out: dict = {
        "dataset": dataset,
        "rep": rep,
        "p": int(p),
        "n_train": int(len(tr)),
        "n_validation": int(len(va)),
        "n_test": int(len(te)),
        "positives_test": int(P.yte.sum()),
        "rows": int(len(y)),
        "columns_raw": int(X.shape[1]),
        "positives_all": int(y.sum()),
        "positives_train": int(P.ytr.sum()),
        "positives_validation": int(P.yva.sum()),
        "methods": {},
    }

    def record(
        name: str,
        choice: Choice,
        test_score: np.ndarray | None = None,
        fresh: float | None = None,
        evaluations: int | None = None,
    ) -> None:
        S = choice.subset
        if test_score is None:
            test_score = final.score(S, P.Xte)
        test = auc(P.yte, test_score)
        rec = {
            "k": int(len(S)),
            "criterion": float(choice.criterion),
            "test": float(test),
            "optimism": float(choice.criterion - test),
            "selected": [int(P.kept[j]) for j in S],
        }
        if fresh is not None:
            rec["fresh_validation"] = float(fresh)
        if evaluations is not None:
            rec["evaluations"] = int(evaluations)
        if choice.start_size is not None:
            rec["start_k"] = choice.start_size
        if truth is not None:
            tp = len(truth & set(int(P.kept[j]) for j in S))
            rec["true_found"] = tp
        out["methods"][name] = rec

    timings = {}
    t = time.perf_counter()
    every = np.ones(p, dtype=bool)
    hold = HoldoutObjective(P)
    record("all", Choice(np.arange(p), hold(every)))
    timings["all"] = time.perf_counter() - t

    t = time.perf_counter()
    best = (-np.inf, RIDGE_LAMBDA)
    for lam in RIDGE_GRID:
        value = auc(P.yva, RidgeClassifier(P.Xtr, P.ytr, lam).score(np.arange(p), P.Xva))
        if value > best[0]:
            best = (value, lam)
    tuned = RidgeClassifier(P.Xtr, P.ytr, best[1])
    record("ridge", Choice(np.arange(p), best[0]), test_score=tuned.score(np.arange(p), P.Xte))
    out["ridge_lambda"] = float(best[1])
    timings["ridge"] = time.perf_counter() - t

    t = time.perf_counter()
    lasso, w = lasso_choice(P)
    record("lasso", lasso, test_score=P.Xte @ w)
    timings["lasso"] = time.perf_counter() - t

    t = time.perf_counter()
    hold = HoldoutObjective(P)
    record("forward", forward_stepwise(p, hold, cfg["forward_max"]), evaluations=hold.evaluations)
    timings["forward"] = time.perf_counter() - t

    for budget in cfg["sa_budgets"]:
        t = time.perf_counter()
        hold = HoldoutObjective(P)
        keep_trace = rep == 0 and budget == max(cfg["sa_budgets"])
        choice = simulated_annealing(p, hold, budget, rng, keep_trace=keep_trace)
        record(f"sa_{budget}", choice, evaluations=hold.evaluations)
        if keep_trace:
            out["trace"] = [
                {
                    "iteration": it,
                    "criterion": float(v),
                    "test": float(auc(P.yte, final.score(np.array(S), P.Xte))),
                    "k": len(S),
                }
                for it, v, S in choice.trace
            ]
        timings[f"sa_{budget}"] = time.perf_counter() - t

    t = time.perf_counter()
    hold = HoldoutObjective(P)
    record("random", random_search(p, hold, cfg["random_budget"], rng), evaluations=hold.evaluations)
    timings["random"] = time.perf_counter() - t

    t = time.perf_counter()
    cv = CVObjective(P, rng)
    choice = simulated_annealing(p, cv, cfg["cv_budget"], rng)
    fresh = auc(P.yva, final.score(choice.subset, P.Xva))
    record(f"sa_cv_{cfg['cv_budget']}", choice, fresh=fresh, evaluations=cv.evaluations)
    timings["sa_cv"] = time.perf_counter() - t

    t = time.perf_counter()
    hold = HoldoutObjective(P)
    budget = max(cfg["sa_budgets"])
    choice = simulated_annealing(p, hold, budget, rng, start_density=SA_SPARSE_START_DENSITY)
    record(f"sa_sparse_{budget}", choice, evaluations=hold.evaluations)
    timings["sa_sparse"] = time.perf_counter() - t

    out["seconds"] = {k: round(v, 3) for k, v in timings.items()}
    return out


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    """Mean and a 95% normal-approximation interval across splits."""
    a = np.asarray(values, dtype=float)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    half = 1.96 * float(a.std(ddof=1)) / math.sqrt(len(a))
    return m, m - half, m + half


def jaccard_stability(sets: list[list[int]]) -> float:
    """Mean pairwise Jaccard similarity of the selected sets across splits."""
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = set(sets[i]), set(sets[j])
            if a | b:
                vals.append(len(a & b) / len(a | b))
    return float(np.mean(vals)) if vals else float("nan")


def summarise(records: list[dict]) -> dict:
    """Per dataset and method: means across splits, paired differences and stability."""
    summary: dict = {}
    for dataset in DATASETS:
        recs = [r for r in records if r["dataset"] == dataset]
        if not recs:
            continue
        methods = list(recs[0]["methods"])
        ds = {
            "splits": len(recs),
            "p": recs[0]["p"],
            "n_train": recs[0]["n_train"],
            "n_validation": recs[0]["n_validation"],
            "n_test": recs[0]["n_test"],
            "positives_test": recs[0]["positives_test"],
            "positives_train": recs[0]["positives_train"],
            "positives_validation": recs[0]["positives_validation"],
            "rows": recs[0]["rows"],
            "columns_raw": recs[0]["columns_raw"],
            "positives_all": recs[0]["positives_all"],
            "p_min": min(r["p"] for r in recs),
            "p_max": max(r["p"] for r in recs),
            "ridge_lambda_median": float(np.median([r["ridge_lambda"] for r in recs])),
            "methods": {},
        }
        budgets = sorted(
            int(m.split("_")[1])
            for m in recs[0]["methods"]
            if m.split("_")[-1].isdigit() and m.startswith("sa_") and m.count("_") == 1
        )
        ds["budget_steps"] = []
        for small, large in zip(budgets, budgets[1:], strict=False):
            diffs = [r["methods"][f"sa_{large}"]["test"] - r["methods"][f"sa_{small}"]["test"] for r in recs]
            mean, lo, hi = mean_ci(diffs)
            ds["budget_steps"].append({"from": small, "to": large, "mean": mean, "lo": lo, "hi": hi})
        for m in methods:
            rows = [r["methods"][m] for r in recs]
            entry = {}
            for key in ("k", "criterion", "test", "optimism"):
                mean, lo, hi = mean_ci([row[key] for row in rows])
                entry[key] = {"mean": mean, "lo": lo, "hi": hi}
            for ref in ("all", "lasso"):
                diffs = [r["methods"][m]["test"] - r["methods"][ref]["test"] for r in recs]
                mean, lo, hi = mean_ci(diffs)
                entry[f"test_minus_{ref}"] = {
                    "mean": mean,
                    "lo": lo,
                    "hi": hi,
                    "wins": int(sum(d > 0 for d in diffs)),
                    "ties": int(sum(d == 0 for d in diffs)),
                }
            entry["stability"] = jaccard_stability([row["selected"] for row in rows])
            if "fresh_validation" in rows[0]:
                mean, lo, hi = mean_ci([row["criterion"] - row["fresh_validation"] for row in rows])
                entry["criterion_minus_fresh"] = {"mean": mean, "lo": lo, "hi": hi}
                mean, lo, hi = mean_ci([row["fresh_validation"] - row["test"] for row in rows])
                entry["fresh_minus_test"] = {"mean": mean, "lo": lo, "hi": hi}
            if "evaluations" in rows[0]:
                entry["evaluations"] = float(np.mean([row["evaluations"] for row in rows]))
            if "start_k" in rows[0]:
                entry["start_k"] = float(np.mean([row["start_k"] for row in rows]))
            if "true_found" in rows[0]:
                tp = np.array([row["true_found"] for row in rows], dtype=float)
                k = np.array([row["k"] for row in rows], dtype=float)
                entry["true_found_mean"] = float(tp.mean())
                entry["recall_mean"] = float((tp / len(SIM_INFORMATIVE)).mean())
                entry["precision_mean"] = float(np.mean(tp / np.maximum(k, 1)))
                counts = np.zeros(SIM_BLOCKS * SIM_BLOCK_SIZE)
                for row in rows:
                    counts[row["selected"]] += 1
                entry["selection_frequency"] = (counts / len(rows)).tolist()
            ds["methods"][m] = entry
        summary[dataset] = ds
    return summary


def interval(d: dict) -> str:
    """Format a mean and its 95% interval with signs, e.g. ``+0.012 [+0.009,+0.014]``."""
    return f"{d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]"


def print_report(summary: dict, records: list[dict], cfg: dict) -> None:
    """Print every figure quoted in the article."""
    print(f"seed {SEED}, splits per dataset {cfg['reps']}, ridge lambda {RIDGE_LAMBDA}")
    print(
        f"SA budgets {cfg['sa_budgets']} (+{SA_CALIBRATION_MOVES} calibration moves), random search "
        f"{cfg['random_budget']}, SA with {CV_FOLDS}-fold CV {cfg['cv_budget']}, forward max {cfg['forward_max']}"
    )
    for dataset, ds in summary.items():
        print()
        print(
            f"== {dataset}: p={ds['p']} after cleaning, train {ds['n_train']}, validation {ds['n_validation']}, "
            f"test {ds['n_test']} ({ds['positives_test']} positives in test), splits {ds['splits']}"
        )
        print(
            f"rows {ds['rows']}, of which {ds['positives_all']} in class 1; columns before cleaning {ds['columns_raw']}"
        )
        print(
            f"features kept after cleaning {ds['p_min']} to {ds['p_max']} across splits; positives in train "
            f"{ds['positives_train']}, validation {ds['positives_validation']}; median tuned ridge lambda "
            f"{ds['ridge_lambda_median']:.3g}"
        )
        lasso_val = ds["methods"]["lasso"]["criterion"]["mean"]
        n1 = ds["positives_validation"]
        se = hanley_mcneil_se(lasso_val, n1, ds["n_validation"] - n1)
        print(f"Hanley-McNeil standard error of a validation AUC of {lasso_val:.3f} on these rows: {se:.3f}")
        for step in ds["budget_steps"]:
            print(f"test AUC, SA {step['to']} minus SA {step['from']} on the same split: {interval(step)}")
        print(
            f"{'method':15} {'k':>6} {'criterion':>9} {'test':>7} {'optimism':>23} {'test - all':>23} "
            f"{'test - lasso':>23} {'w/l vs lasso':>12} {'stab':>5}"
        )
        for m, e in ds["methods"].items():
            vs = e["test_minus_lasso"]
            losses = ds["splits"] - vs["wins"] - vs["ties"]
            print(
                f"{m:15} {e['k']['mean']:6.1f} {e['criterion']['mean']:9.3f} {e['test']['mean']:7.3f} "
                f"{interval(e['optimism'])} {interval(e['test_minus_all'])} {interval(vs)} "
                f"{vs['wins']:5d}/{losses:<6d} {e['stability']:5.2f}"
            )
            pad = " " * 15
            if "criterion_minus_fresh" in e:
                print(
                    f"{pad} CV score minus fresh validation {interval(e['criterion_minus_fresh'])}, "
                    f"fresh validation minus test {interval(e['fresh_minus_test'])}"
                )
            if "evaluations" in e:
                print(f"{pad} subsets scored per split {e['evaluations']:.0f}")
            if "start_k" in e:
                print(
                    f"{pad} mean size of the starting subset {e['start_k']:.1f}, "
                    f"of the returned subset {e['k']['mean']:.1f}"
                )
            if "recall_mean" in e:
                print(
                    f"{pad} true features found {e['true_found_mean']:.2f} of {len(SIM_INFORMATIVE)}, "
                    f"precision {e['precision_mean']:.3f}"
                )
                f = np.asarray(e["selection_frequency"])
                n_lead = len(SIM_INFORMATIVE) * SIM_BLOCK_SIZE
                truth = np.zeros(len(f), dtype=bool)
                truth[list(SIM_INFORMATIVE)] = True
                lookalike = np.arange(len(f)) < n_lead
                lookalike &= ~truth
                print(
                    f"{pad} selection rate: informative {f[truth].mean():.3f}, their correlated look-alikes "
                    f"{f[lookalike].mean():.3f}, pure noise blocks {f[n_lead:].mean():.3f}"
                )
    traces = [r for r in records if "trace" in r]
    for r in traces:
        tr = r["trace"]
        print()
        print(
            f"trace {r['dataset']} split 0, SA {max(cfg['sa_budgets'])}: {len(tr)} improvements; "
            f"start criterion {tr[0]['criterion']:.3f} test {tr[0]['test']:.3f} k {tr[0]['k']}; "
            f"end criterion {tr[-1]['criterion']:.3f} test {tr[-1]['test']:.3f} k {tr[-1]['k']}; "
            f"best test along the path {max(x['test'] for x in tr):.3f}"
        )
    secs = {}
    for r in records:
        for k, v in r["seconds"].items():
            secs[k] = secs.get(k, 0.0) + v
    # Timings vary by machine, so they go to stderr and stay out of output.txt.
    print("CPU seconds by method:", {k: round(v, 1) for k, v in secs.items()}, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="2 splits and small budgets")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.quick:
        cfg = {"reps": 2, "sa_budgets": (60, 120), "random_budget": 120, "cv_budget": 60, "forward_max": 5}
        outdir = HERE / "results" / "quick"
    else:
        cfg = {
            "reps": 30,
            "sa_budgets": SA_BUDGETS,
            "random_budget": RANDOM_BUDGET,
            "cv_budget": CV_BUDGET,
            "forward_max": FORWARD_MAX,
        }
        outdir = HERE / "results"
    for name in SOURCES:  # download once, before the workers start
        fetch(name)
    tasks = [(d, rep, cfg) for d in DATASETS for rep in range(cfg["reps"])]
    with Pool(args.workers) as pool:
        records = pool.map(run_split, tasks, chunksize=1)
    summary = summarise(records)
    outdir.mkdir(parents=True, exist_ok=True)
    slim = [
        {**r, "methods": {m: {k: v for k, v in e.items() if k != "selected"} for m, e in r["methods"].items()}}
        for r in records
    ]
    (outdir / "splits.json").write_text(json.dumps(slim, indent=1))
    (outdir / "summary.json").write_text(
        json.dumps(
            {"config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "summary": summary},
            indent=1,
        )
    )
    (outdir / "trace.json").write_text(
        json.dumps([{"dataset": r["dataset"], "trace": r["trace"]} for r in records if "trace" in r], indent=1)
    )
    print_report(summary, records, cfg)


if __name__ == "__main__":
    main()
