"""Penalty selection for cost-based change-point detection, on the Turing Change Point Dataset.

Companion to the Medium article on how much the penalty, rather than the search algorithm, decides what an
offline change-point detector finds. Cost-based detectors choose the segmentation that minimises the sum of
segment costs plus a penalty for every change point. This script runs two searches (optimal partitioning, which
returns the same exact optimum as PELT, and binary segmentation) with three Gaussian costs (change in mean with
the noise scale taken from the whole series, change in mean with a robust noise scale, change in mean and
variance) on the 27 real-world series of the Turing Change Point Dataset that its repository distributes, scores
them against the five human annotations of each series (F1 with a margin of 5 points, and segmentation covering,
as in van den Burg and Williams 2020), and compares:

* the classical penalties AIC, Hannan-Quinn, BIC and MBIC, as the R package changepoint defines them;
* a whole range of penalties, beta = c log n, with c from 0.1 to 316;
* no change point at all, the best penalty for each series (an oracle), and a penalty learned from the other
  series (leave one series out);
* the agreement of each annotator with the other four.

A simulation with known change points then shows how the classical penalties behave when the noise is
independent Gaussian, autocorrelated or heavy-tailed.

Usage:
    python analysis.py                 # full study, writes results/ and prints every number in the article
    python analysis.py --quick         # coarse grid and few simulations, writes results/quick/
    python analysis.py --from-results  # reprint the report from results/ without recomputing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "turing-change-point-dataset.json"

SEED = 20261206
MARGIN = 5
GRID = np.logspace(-1, 2.5, 71)  # beta = c log n
VARIANTS = ("mean-global", "mean-robust", "mean-longrun", "meanvar")
PHI_CAP = 0.95  # largest autocorrelation the long-run scale will assume
SEARCHES = ("exact", "binseg")
RULES = ("AIC", "HQ", "BIC", "MBIC")
N_BOOT = 10_000
N_SIM = 200
SIM_N = 500
SIM_CHANGES = 5
SIM_NOISES = ("iid", "ar1", "t3")
SIM_PHI = 0.5
EXAMPLES = ("nile", "jfk_passengers", "well_log")


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path = CACHE, contract: Path = CONTRACT) -> dict[str, bytes]:
    """Bytes of every file pinned in the contract, downloaded once into ``cache`` and checked.

    Keys are the paths in the TCPD repository (``annotations.json``, ``datasets/nile/nile.json``). Any
    difference in size or SHA-256 raises ``RuntimeError``.
    """
    out = {}
    for spec in json.loads(contract.read_text())["files"]:
        path = cache / spec["path"].replace("/", "__")
        body = path.read_bytes() if path.exists() else b""
        if len(body) != spec["bytes"] or sha256_bytes(body) != spec["sha256"]:
            try:
                body = urllib.request.urlopen(spec["url"], timeout=120).read()
            except Exception as exc:
                raise RuntimeError(f"download of {spec['url']} failed: {exc}") from exc
            if len(body) != spec["bytes"] or sha256_bytes(body) != spec["sha256"]:
                raise RuntimeError(f"{spec['url']}: got {len(body)} bytes, sha256 {sha256_bytes(body)}")
            cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        out[spec["path"]] = body
    return out


@dataclass
class Series:
    """One TCPD series, standardised column by column, with its annotations."""

    name: str
    x: np.ndarray  # (n, d)
    annotations: list[list[int]]  # one list of 0-based change points per annotator
    imputed: int  # values filled by linear interpolation

    @property
    def n(self) -> int:
        return self.x.shape[0]


def parse_series(name: str, body: bytes, annotations: dict) -> Series:
    """A TCPD JSON file as an (n, d) array; missing values are interpolated linearly and counted."""
    js = json.loads(body)
    x = np.array([[np.nan if v is None else float(v) for v in s["raw"]] for s in js["series"]]).T
    imputed = 0
    for j in range(x.shape[1]):
        miss = np.isnan(x[:, j])
        if miss.any():
            imputed += int(miss.sum())
            x[miss, j] = np.interp(np.flatnonzero(miss), np.flatnonzero(~miss), x[~miss, j])
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    return Series(name, x, [sorted(v) for v in annotations[name].values()], imputed)


def load_all(files: dict[str, bytes]) -> list[Series]:
    """The 27 series, in alphabetical order."""
    annotations = json.loads(files["annotations.json"])
    names = sorted(p.split("/")[1] for p in files if p.startswith("datasets/"))
    return [parse_series(n, files[f"datasets/{n}/{n}.json"], annotations) for n in names]


# --------------------------------------------------------------------------------------------
# Metrics (van den Burg and Williams 2020; reimplementation of TCPDBench's metrics.py)
# --------------------------------------------------------------------------------------------


def true_positives(truth: set[int], pred: set[int], margin: int = MARGIN) -> set[int]:
    """Truth points matched to a distinct prediction within ``margin``, nearest first, no double counting."""
    left = set(pred)
    hits = set()
    for tau in sorted(truth):
        close = sorted((abs(tau - x), x) for x in left if abs(tau - x) <= margin)
        if close:
            hits.add(tau)
            left.remove(close[0][1])
    return hits


def f1_score(annotations: list[list[int]], pred: list[int], margin: int = MARGIN) -> float:
    """F1 against several annotators: precision against their union, recall averaged over annotators.

    The first index, 0, is added to every set, as in the benchmark, so that no prediction at all still
    scores above zero.
    """
    sets = [set(a) | {0} for a in annotations]
    x = set(pred) | {0}
    union = set().union(*sets)
    precision = len(true_positives(union, x, margin)) / len(x)
    recall = float(np.mean([len(true_positives(s, x, margin)) / len(s) for s in sets]))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _bounds(cps: list[int], n: int) -> list[int]:
    return [0, *sorted({c for c in cps if 0 < c < n}), n]


def covering(annotations: list[list[int]], pred: list[int], n: int) -> float:
    """Segmentation covering of each annotator's segmentation by the prediction, averaged over annotators."""
    p = _bounds(pred, n)
    ps, pe = np.array(p[:-1]), np.array(p[1:])
    out = []
    for a in annotations:
        b = _bounds(a, n)
        total = 0.0
        for s, e in zip(b[:-1], b[1:], strict=True):
            inter = np.clip(np.minimum(e, pe) - np.maximum(s, ps), 0, None)
            union = np.maximum(e, pe) - np.minimum(s, ps)
            total += (e - s) * float(np.max(np.where(inter > 0, inter / union, 0.0)))
        out.append(total / n)
    return float(np.mean(out))


# --------------------------------------------------------------------------------------------
# Costs and searches
# --------------------------------------------------------------------------------------------


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Noise SD per column from the median absolute deviation of first differences (unaffected by a few jumps)."""
    d = np.diff(x, axis=0)
    s = np.median(np.abs(d - np.median(d, axis=0)), axis=0) * 1.4826 / math.sqrt(2)
    return np.where(s > 0, s, 1e-3)


def _mad(v: np.ndarray) -> float:
    return float(np.median(np.abs(v - np.median(v))) * 1.4826)


def longrun_scale(x: np.ndarray, cap: float = PHI_CAP) -> np.ndarray:
    """Long-run noise SD per column, assuming AR(1) noise, from robust spreads of lag-1 and lag-2 differences.

    For AR(1) noise with marginal variance v and autocorrelation phi, Var(x_t - x_t-1) = 2 v (1 - phi) and
    Var(x_t - x_t-2) = 2 v (1 - phi^2), so their ratio is 1 + phi. A few mean shifts move only a few
    differences, which the MAD ignores. phi is clipped to [0, cap]; the long-run variance is v (1 + phi) / (1 - phi).
    """
    out = []
    for j in range(x.shape[1]):
        v1 = _mad(x[1:, j] - x[:-1, j]) ** 2
        v2 = _mad(x[2:, j] - x[:-2, j]) ** 2
        phi = min(max(v2 / v1 - 1.0, 0.0), cap) if v1 > 0 else 0.0
        marginal = v1 / (2 * (1 - phi))
        out.append(math.sqrt(max(marginal * (1 + phi) / (1 - phi), 1e-6)))
    return np.array(out)


class GaussianCost:
    """Twice the negative Gaussian log-likelihood of a segment, summed over columns, from cumulative sums.

    ``mean``: change in mean with known noise SD ``sigma`` (residual sum of squares over sigma squared).
    ``meanvar``: change in mean and variance (m (log 2 pi + log v + 1), v floored at 1e-11 as in changepoint).
    ``mbic`` adds log(segment length), the segment term of the modified BIC.
    """

    def __init__(self, x: np.ndarray, kind: str, sigma: np.ndarray | None = None, mbic: bool = False):
        self.n, self.d = x.shape
        self.kind, self.mbic = kind, mbic
        self.s1 = np.vstack([np.zeros(self.d), np.cumsum(x, axis=0)])
        self.s2 = np.vstack([np.zeros(self.d), np.cumsum(x * x, axis=0)])
        self.var = np.ones(self.d) if sigma is None else sigma**2
        self.minseg = 1 if kind == "mean" else 2
        self.params = (1 if kind == "mean" else 2) * self.d  # parameters per segment

    def __call__(self, a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
        a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
        m = (b - a).astype(float)[..., None]
        s1 = self.s1[b] - self.s1[a]
        rss = (self.s2[b] - self.s2[a]) - s1 * s1 / m
        if self.kind == "mean":
            c = (rss / self.var).sum(axis=-1)
        else:
            v = np.maximum(rss / m, 1e-11)
            c = (m * (math.log(2 * math.pi) + np.log(v) + 1)).sum(axis=-1)
        if self.mbic:
            c = c + np.log(m[..., 0])
        return c


def exact_search(cost: GaussianCost, beta: float) -> list[int]:
    """Optimal partitioning: the segmentation minimising total cost plus beta per change (what PELT returns)."""
    n, ms = cost.n, cost.minseg
    f = np.full(n + 1, np.inf)
    f[0] = -beta
    last = np.zeros(n + 1, dtype=int)
    for t in range(ms, n + 1):
        a = np.arange(0, t - ms + 1)
        a = a[np.isfinite(f[a])]
        v = f[a] + cost(a, t) + beta
        i = int(np.argmin(v))
        f[t], last[t] = v[i], a[i]
    cps, t = [], n
    while t > 0:
        t = int(last[t])
        if t > 0:
            cps.append(t)
    return sorted(cps)


def binseg_path(cost: GaussianCost) -> tuple[list[int], list[float]]:
    """Binary segmentation to the end: the order in which changes are added and the cost each one removes."""
    ms = cost.minseg

    def best(a: int, b: int) -> tuple[float, int]:
        if b - a < 2 * ms:
            return -np.inf, -1
        t = np.arange(a + ms, b - ms + 1)
        gain = cost(a, b) - cost(a, t) - cost(t, b)
        i = int(np.argmax(gain))
        return float(gain[i]), int(t[i])

    cand = {(0, cost.n): best(0, cost.n)}
    order, gains = [], []
    while cand:
        seg = max(cand, key=lambda k: cand[k][0])
        g, t = cand.pop(seg)
        if t < 0 or not np.isfinite(g):
            break
        order.append(t)
        gains.append(g)
        cand[(seg[0], t)] = best(seg[0], t)
        cand[(t, seg[1])] = best(t, seg[1])
    return order, gains


def binseg_at(path: tuple[list[int], list[float]], beta: float) -> list[int]:
    """Changes accepted in order while each removes at least beta (changepoint's stopping rule)."""
    order, gains = path
    k = 0
    while k < len(gains) and gains[k] >= beta:
        k += 1
    return sorted(order[:k])


def rule_penalty(rule: str, params: int, n: int) -> float:
    """Penalty per change point as the R package changepoint defines it (the change location counts once)."""
    return {
        "AIC": 2 * (params + 1),
        "HQ": 2 * (params + 1) * math.log(math.log(n)),
        "BIC": (params + 1) * math.log(n),
        "MBIC": (params + 2) * math.log(n),
    }[rule]


def make_cost(s: Series, variant: str, mbic: bool = False) -> GaussianCost:
    if variant == "mean-global":
        return GaussianCost(s.x, "mean", None, mbic)
    if variant == "mean-robust":
        return GaussianCost(s.x, "mean", robust_scale(s.x), mbic)
    if variant == "mean-longrun":
        return GaussianCost(s.x, "mean", longrun_scale(s.x), mbic)
    return GaussianCost(s.x, "meanvar", None, mbic)


# --------------------------------------------------------------------------------------------
# Real series
# --------------------------------------------------------------------------------------------


def score(s: Series, cps: list[int]) -> tuple[float, float, int]:
    return f1_score(s.annotations, cps), covering(s.annotations, cps, s.n), len(cps)


def run_series(task: tuple[Series, tuple[float, ...]]) -> dict:
    """Every variant, search and penalty for one series."""
    s, grid = task
    out: dict = {"name": s.name, "n": s.n, "d": s.x.shape[1], "imputed": s.imputed}
    out["zero"] = score(s, [])
    out["annotators"] = [len(a) for a in s.annotations]
    others = []
    for k, a in enumerate(s.annotations):
        rest = s.annotations[:k] + s.annotations[k + 1 :]
        others.append((f1_score(rest, a), covering(rest, a, s.n)))
    out["human"] = np.mean(others, axis=0).tolist()
    for v in VARIANTS:
        cost, cost_m = make_cost(s, v), make_cost(s, v, mbic=True)
        paths = {"binseg": binseg_path(cost)}
        path_m = binseg_path(cost_m)
        for search in SEARCHES:

            def seg(
                beta: float, search: str = search, cost: GaussianCost = cost, path: tuple = paths["binseg"]
            ) -> list[int]:
                return exact_search(cost, beta) if search == "exact" else binseg_at(path, beta)

            res = {"grid": [score(s, seg(c * math.log(s.n))) for c in grid]}
            for rule in RULES:
                beta = rule_penalty(rule, cost.params, s.n)
                if rule == "MBIC":
                    cps = exact_search(cost_m, beta) if search == "exact" else binseg_at(path_m, beta)
                else:
                    cps = seg(beta)
                res[rule] = [*score(s, cps), cps, beta / math.log(s.n)]
            out[(v, search)] = res
    # how far the global scale is from the noise scale, and how autocorrelated the noise is around the
    # annotators' own segmentations
    out["longrun_cap"] = {}
    for cap in (0.9, 0.99):
        c = GaussianCost(s.x, "mean", longrun_scale(s.x, cap))
        out["longrun_cap"][str(cap)] = score(s, exact_search(c, rule_penalty("BIC", c.params, s.n)))
    out["variance_ratio"] = float(np.mean(1.0 / robust_scale(s.x) ** 2))
    rho = []
    for a in s.annotations:
        b = _bounds(a, s.n)
        r = np.concatenate([s.x[i:j] - s.x[i:j].mean(axis=0) for i, j in zip(b[:-1], b[1:], strict=True)])
        r = r[:, 0]
        rho.append(float(np.corrcoef(r[:-1], r[1:])[0, 1]) if np.std(r) > 0 else 0.0)
    out["residual_rho"] = float(np.mean(rho))
    return out


def tidy(results: list[dict]) -> list[dict]:
    """JSON-friendly keys ("variant|search")."""
    return [{(f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k): v for k, v in r.items()} for r in results]


# --------------------------------------------------------------------------------------------
# Simulation with known change points
# --------------------------------------------------------------------------------------------


def simulate(
    rng: np.random.Generator, noise: str, n: int = SIM_N, k: int = SIM_CHANGES
) -> tuple[np.ndarray, list[int]]:
    """A piecewise-constant mean with k changes (at least 40 apart, 20 from the ends) and unit-variance noise."""
    while True:
        cps = np.sort(rng.choice(np.arange(20, n - 20), size=k, replace=False))
        if np.all(np.diff(np.r_[0, cps, n]) >= 40):
            break
    jumps = rng.uniform(1.0, 2.0, size=k) * rng.choice([-1.0, 1.0], size=k)
    mean = np.zeros(n)
    for c, j in zip(cps, jumps, strict=True):
        mean[c:] += j
    if noise == "iid":
        e = rng.standard_normal(n)
    elif noise == "ar1":
        z = rng.standard_normal(n) * math.sqrt(1 - SIM_PHI**2)
        e = np.empty(n)
        e[0] = rng.standard_normal()
        for t in range(1, n):
            e[t] = SIM_PHI * e[t - 1] + z[t]
    else:
        e = rng.standard_t(3, size=n) / math.sqrt(3)
    return (mean + e)[:, None], cps.tolist()


def run_simulation(task: tuple[str, int, tuple[float, ...]]) -> dict:
    """One simulated series: the mean cost with the robust noise scale, exact search, rules and grid."""
    noise, rep, grid = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED, SIM_NOISES.index(noise), rep]))
    x, truth = simulate(rng, noise)
    n = x.shape[0]
    sigma = robust_scale(x)
    cost = GaussianCost(x, "mean", sigma)
    cost_m = GaussianCost(x, "mean", sigma, mbic=True)
    out = {"noise": noise, "sigma": float(sigma[0])}
    for rule in RULES:
        beta = rule_penalty(rule, cost.params, n)
        cps = exact_search(cost_m if rule == "MBIC" else cost, beta)
        out[rule] = (len(cps), f1_score([truth], cps))
    grid_res = []
    for c in grid:
        cps = exact_search(cost, c * math.log(n))
        grid_res.append((len(cps), f1_score([truth], cps)))
    out["grid"] = grid_res
    if noise == "ar1":
        # BIC with the noise variance replaced by the long-run variance of an AR(1) with the true phi
        lr = GaussianCost(x, "mean", sigma * math.sqrt((1 + SIM_PHI) / (1 - SIM_PHI) / (1 - SIM_PHI)))
        cps = exact_search(lr, rule_penalty("BIC", 1, n))
        out["BIC long-run, true phi"] = (len(cps), f1_score([truth], cps))
    est = GaussianCost(x, "mean", longrun_scale(x))
    cps = exact_search(est, rule_penalty("BIC", 1, n))
    out["BIC long-run, estimated"] = (len(cps), f1_score([truth], cps))
    return out


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def boot_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile interval of the mean over series, resampling series."""
    idx = rng.integers(0, diff.size, size=(N_BOOT, diff.size))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def arrays(res: list[dict], key: str) -> dict:
    """Per-series arrays for one variant|search: grid (series, grid, 3) and each rule (series, 3)."""
    g = np.array([r[key]["grid"] for r in res], dtype=float)
    rules = {rule: np.array([r[key][rule][:3] for r in res], dtype=float) for rule in RULES}
    return {"grid": g, **rules}


def loso(g: np.ndarray, metric: int) -> tuple[np.ndarray, np.ndarray]:
    """Leave one series out: the grid penalty that is best on average over the others, applied to the one left."""
    out, chosen = np.empty(g.shape[0]), np.empty(g.shape[0], dtype=int)
    for i in range(g.shape[0]):
        j = int(np.argmax(np.delete(g[:, :, metric], i, axis=0).mean(axis=0)))
        out[i], chosen[i] = g[i, j, metric], j
    return out, chosen


def oracle_c(g: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """For each series, the middle (on the log scale) of the grid penalties with the best F1."""
    out = np.empty(g.shape[0])
    for i in range(g.shape[0]):
        best = np.flatnonzero(g[i, :, 0] >= g[i, :, 0].max() - 1e-12)
        out[i] = float(np.exp(np.median(np.log(grid[best]))))
    return out


def print_report(res: list[dict], sims: list[dict], cfg: dict) -> None:
    grid = np.array(cfg["grid"])
    rng = np.random.default_rng(SEED)
    names = [r["name"] for r in res]
    print("Penalty selection for cost-based change-point detection on the Turing Change Point Dataset")
    print(
        f"seed {SEED}; {len(grid)} penalties c log n, c from {grid[0]:.1f} to {grid[-1]:.0f}; margin {MARGIN}; "
        f"{cfg['n_sim']} simulations per noise"
    )
    print()
    n = np.array([r["n"] for r in res])
    ann = np.array([r["annotators"] for r in res])
    print(
        f"== Data: {len(res)} series, length {n.min()} to {n.max()} (median {np.median(n):.0f}), "
        f"{sum(r['d'] > 1 for r in res)} with more than one column, {sum(r['imputed'] for r in res)} values "
        f"interpolated in {sum(r['imputed'] > 0 for r in res)} series"
    )
    print(
        f"   annotated changes per annotator and series: median {np.median(ann):.0f}, mean {ann.mean():.2f}, "
        f"maximum {ann.max()}; series where some annotator marked none {int((ann == 0).any(axis=1).sum())}, "
        f"where all did {int((ann == 0).all(axis=1).sum())}"
    )
    zero = np.array([r["zero"][:2] for r in res])
    human = np.array([r["human"] for r in res])
    print(f"   no change point at all: F1 {zero[:, 0].mean():.3f}, covering {zero[:, 1].mean():.3f}")
    print(f"   each annotator against the other four: F1 {human[:, 0].mean():.3f}, covering {human[:, 1].mean():.3f}")
    print()
    print("== Mean over series by cost, search and penalty (F1, covering, median number of changes)")
    summary = {}
    for v in VARIANTS:
        for search in SEARCHES:
            a = arrays(res, f"{v}|{search}")
            g = a["grid"]
            mf = g[:, :, 0].mean(axis=0)
            mc = g[:, :, 1].mean(axis=0)
            jf, jc = int(np.argmax(mf)), int(np.argmax(mc))
            lf, lchoice = loso(g, 0)
            lc, _ = loso(g, 1)
            summary[(v, search)] = {"loso": lf, "lchoice": lchoice}
            print(f"   {v} / {search}:")
            for rule in RULES:
                x = a[rule]
                c_rule = np.array([r[f"{v}|{search}"][rule][4] for r in res])
                print(
                    f"   {'':4}{rule:5} F1 {x[:, 0].mean():.3f}  covering {x[:, 1].mean():.3f}  changes "
                    f"{np.median(x[:, 2]):.0f}  (c {np.median(c_rule):.2f})"
                )
            print(
                f"   {'':4}best single penalty for F1: c {grid[jf]:.2f}, F1 {mf[jf]:.3f} (covering {mc[jf]:.3f}, "
                f"changes {np.median(g[:, jf, 2]):.0f}); for covering: c {grid[jc]:.2f}, covering {mc[jc]:.3f}"
            )
            print(
                f"   {'':4}penalty learned on the other 26 series: F1 {lf.mean():.3f}, covering {lc.mean():.3f}; "
                f"chosen c from {grid[lchoice.min()]:.2f} to {grid[lchoice.max()]:.2f}"
            )
            print(
                f"   {'':4}best penalty for each series (oracle): F1 {g[:, :, 0].max(axis=1).mean():.3f}, covering "
                f"{g[:, :, 1].max(axis=1).mean():.3f}"
            )
            print(
                f"   {'':4}F1 over the grid: lowest {mf.min():.3f} (c {grid[int(np.argmin(mf))]:.2f}), highest "
                f"{mf.max():.3f}; series below the no-change baseline at BIC "
                f"{int((a['BIC'][:, 0] < zero[:, 0] - 1e-12).sum())}"
            )
    print()
    print("== Search against penalty: mean change in F1 over series, 95% bootstrap interval")
    for v in VARIANTS:
        ex, bs = arrays(res, f"{v}|exact"), arrays(res, f"{v}|binseg")
        rows = [
            ("binary segmentation instead of exact, at BIC", bs["BIC"][:, 0] - ex["BIC"][:, 0]),
            ("binary segmentation instead of exact, at MBIC", bs["MBIC"][:, 0] - ex["MBIC"][:, 0]),
            ("MBIC instead of BIC, exact search", ex["MBIC"][:, 0] - ex["BIC"][:, 0]),
            ("AIC instead of BIC, exact search", ex["AIC"][:, 0] - ex["BIC"][:, 0]),
        ]
        jbest = int(np.argmax(ex["grid"][:, :, 0].mean(axis=0)))
        rows.append(("best single penalty instead of BIC, exact search", ex["grid"][:, jbest, 0] - ex["BIC"][:, 0]))
        print(f"   {v}:")
        for label, diff in rows:
            lo, hi = boot_ci(diff, rng)
            print(
                f"   {'':4}{label:50} {diff.mean():+.3f} ({lo:+.3f} to {hi:+.3f}), mean absolute "
                f"{np.abs(diff).mean():.3f}"
            )
        sd = np.abs(bs["grid"][:, :, 0] - ex["grid"][:, :, 0]).mean()
        spread = (ex["grid"][:, :, 0].max(axis=1) - ex["grid"][:, :, 0].min(axis=1)).mean()
        print(
            f"   {'':4}over the whole grid: mean absolute difference between the searches at the same penalty "
            f"{sd:.3f}; mean range of F1 across penalties for one series {spread:.3f}"
        )
    print()
    print("== Why the theory's penalties are too small for these series")
    caps = {c: np.array([r["longrun_cap"][c] for r in res]) for c in ("0.9", "0.99")}
    print(
        f"   long-run scale, BIC, exact search, with phi capped at 0.9 / {PHI_CAP} / 0.99: F1 "
        f"{caps['0.9'][:, 0].mean():.3f} / {arrays(res, 'mean-longrun|exact')['BIC'][:, 0].mean():.3f} / "
        f"{caps['0.99'][:, 0].mean():.3f}"
    )
    vr = np.array([r["variance_ratio"] for r in res])
    rho = np.array([r["residual_rho"] for r in res])
    print(
        f"   whole-series variance over robust noise variance: median {np.median(vr):.1f}, from {vr.min():.1f} to "
        f"{vr.max():.0f}"
    )
    print(
        f"   lag-1 autocorrelation of the residuals around the annotators' segmentations: median {np.median(rho):.2f}, "
        f"from {rho.min():.2f} to {rho.max():.2f}, above 0.5 in {int((rho > 0.5).sum())} series"
    )
    for v in ("mean-robust", "meanvar"):
        oc = oracle_c(arrays(res, f"{v}|exact")["grid"], grid)
        r_s = stats.spearmanr(oc, rho)
        print(
            f"   {v}, exact: best c per series median {np.median(oc):.1f} (from {oc.min():.2f} to {oc.max():.0f}); "
            f"Spearman correlation with the residual autocorrelation {r_s.statistic:.2f} (p {r_s.pvalue:.3f})"
        )
    oc = oracle_c(arrays(res, "mean-global|exact")["grid"], grid)
    r_s = stats.spearmanr(oc * vr, rho)
    print(
        f"   mean-global, exact: best c times the variance ratio (the penalty in noise units) median "
        f"{np.median(oc * vr):.1f}; Spearman correlation with the residual autocorrelation {r_s.statistic:.2f} "
        f"(p {r_s.pvalue:.3f})"
    )
    print()
    print(
        "== Series by series (meanvar, exact): annotated changes (median), changes at BIC, at the best single "
        "penalty, F1 at BIC, best, zero"
    )
    ex = arrays(res, "meanvar|exact")
    jbest = int(np.argmax(ex["grid"][:, :, 0].mean(axis=0)))
    for i, nm in enumerate(names):
        print(
            f"   {nm:20} n {res[i]['n']:4}  annotated {np.median(ann[i]):3.0f}  BIC {ex['BIC'][i, 2]:4.0f}  best c "
            f"{ex['grid'][i, jbest, 2]:3.0f}  F1 {ex['BIC'][i, 0]:.3f} {ex['grid'][i, jbest, 0]:.3f} {zero[i, 0]:.3f}  "
            f"rho {rho[i]:+.2f}  ratio {vr[i]:7.1f}"
        )
    print()
    print("== Penalty paths of the example series (meanvar, exact): changes and F1 at c log n")
    picks = [int(np.argmin(np.abs(np.log(grid) - math.log(c)))) for c in (1.0, 3.0, 10.0, 31.6, 100.0)]
    for nm in EXAMPLES:
        g = ex["grid"][names.index(nm)]
        cells = ", ".join(f"c {grid[j]:.1f}: {g[j, 2]:.0f} changes F1 {g[j, 0]:.3f}" for j in picks)
        print(f"   {nm:16} {cells}")
        spans = []
        for k in sorted({int(x) for x in g[:, 2] if x <= 12}):
            idx = np.flatnonzero(g[:, 2] == k)
            spans.append(f"{k} at c {grid[idx.min()]:.2f} to {grid[idx.max()]:.2f}")
        print(f"   {'':16} grid range of each count up to 12: {'; '.join(spans)}")
    if sims:
        print()
        print(
            f"== Simulation: {SIM_N} points, {SIM_CHANGES} changes of 1 to 2 noise SDs, mean cost with the robust "
            "noise scale, exact search"
        )
        for noise in SIM_NOISES:
            rs = [x for x in sims if x["noise"] == noise]
            sig = np.array([x["sigma"] for x in rs])
            line = f"   {noise:5} robust noise SD median {np.median(sig):.2f}:"
            extra = ["BIC long-run, true phi"] if noise == "ar1" else []
            for rule in [*RULES, *extra, "BIC long-run, estimated"]:
                k = np.array([x[rule][0] for x in rs])
                f = np.array([x[rule][1] for x in rs])
                line += f" {rule} changes {np.median(k):.0f} F1 {f.mean():.3f};"
            print(line.rstrip(";"))
            g = np.array([x["grid"] for x in rs], dtype=float)
            mf = g[:, :, 1].mean(axis=0)
            j = int(np.argmax(mf))
            exact5 = (g[:, :, 0] == SIM_CHANGES).mean(axis=0)
            print(
                f"   {'':6}best c {grid_sim(cfg)[j]:.2f}: F1 {mf[j]:.3f}, median changes {np.median(g[:, j, 0]):.0f}; "
                f"exactly {SIM_CHANGES} changes most often at c {grid_sim(cfg)[int(np.argmax(exact5))]:.2f} "
                f"({exact5.max():.3f})"
            )


def grid_sim(cfg: dict) -> np.ndarray:
    return np.array(cfg["grid_sim"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--from-results", action="store_true")
    args = parser.parse_args()
    outdir = HERE / "results"
    grid, grid_sim_, n_sim = GRID, GRID[::5], N_SIM
    if args.quick:
        grid, grid_sim_, n_sim, outdir = GRID[::10], GRID[::20], 4, outdir / "quick"
    cfg = {"grid": grid.tolist(), "grid_sim": grid_sim_.tolist(), "n_sim": n_sim}
    if args.from_results:
        r = json.loads((outdir / "results.json").read_text())
        print_report(r["series"], r["sims"], r["cfg"])
        return
    t0 = time.perf_counter()
    series = load_all(fetch())
    with Pool(args.workers) as pool:
        res = tidy(pool.map(run_series, [(s, tuple(grid)) for s in series], chunksize=1))
        print(f"# series {time.perf_counter() - t0:.1f} s", file=sys.stderr)
        tasks = [(noise, rep, tuple(grid_sim_)) for noise in SIM_NOISES for rep in range(n_sim)]
        sims = pool.map(run_simulation, tasks, chunksize=4)
        print(f"# simulation {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "results.json").write_text(json.dumps({"series": res, "sims": sims, "cfg": cfg}))
    print_report(res, sims, cfg)


if __name__ == "__main__":
    main()
