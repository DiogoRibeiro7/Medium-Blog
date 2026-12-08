"""Mixed-integer programming against heuristics on OR-Library benchmarks: when does exact optimisation pay?

Companion to the Medium article. Three classic problems from J. E. Beasley's OR-Library, each solved three ways:

* set covering (scp4, scp5, A, B, C and the larger NRE, NRF, NRG, NRH sets, 55 instances);
* uncapacitated facility location (cap71 to cap134 and capa, capb, capc, 15 instances);
* generalised assignment, minimisation (types A, B, C and D, 24 instances).

For each instance: a constructive greedy heuristic, the same greedy followed by local search (and, for set covering,
Beasley's Lagrangian heuristic), the linear-programming relaxation, and the HiGHS mixed-integer solver run on one thread
with a node limit. Every improving solution the solver finds is recorded with the number of branch-and-bound nodes
explored so far, and the bounds are recorded at fixed node counts. All gaps are measured against the optimal or best
known value published for the instance.

The solver's effort is counted in branch-and-bound nodes and simplex iterations, which do not depend on the machine.
Wall-clock times are written to timings.txt and are not part of output.txt, because they do.

Usage:
    python analysis.py                 # everything: results/ and the report on stdout
    python analysis.py --quick         # the smallest instance of each set, results/quick/
    python analysis.py --from-results  # reprint the report from results/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import highspy
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "mip-vs-heuristics-orlib.json"

NODE_LIMIT = 2_000
TIME_GUARD = 900.0  # seconds; a safety net, every run is meant to stop on the node limit or on optimality
CHECKPOINTS = (1, 10, 100, 1_000, NODE_LIMIT)
LAGRANGE_ITERATIONS = 1_000

SCP_SETS = {
    "4": [f"scp4{i}" for i in range(1, 11)],
    "5": [f"scp5{i}" for i in range(1, 11)],
    "A": [f"scpa{i}" for i in range(1, 6)],
    "B": [f"scpb{i}" for i in range(1, 6)],
    "C": [f"scpc{i}" for i in range(1, 6)],
    "NRE": [f"scpnre{i}" for i in range(1, 6)],
    "NRF": [f"scpnrf{i}" for i in range(1, 6)],
    "NRG": [f"scpnrg{i}" for i in range(1, 6)],
    "NRH": [f"scpnrh{i}" for i in range(1, 6)],
}
UFL_SETS = {
    "VII": [f"cap7{i}" for i in range(1, 5)],
    "X": [f"cap10{i}" for i in range(1, 5)],
    "XIII": [f"cap13{i}" for i in range(1, 5)],
    "ABC": ["capa", "capb", "capc"],
}
GAP_SETS = {t.upper(): [f"{t}{m:02d}{n}" for m in (5, 10, 20) for n in (100, 200)] for t in "abcd"}
FAMILIES = {"scp": SCP_SETS, "ufl": UFL_SETS, "gap": GAP_SETS}
FAMILY_NAME = {
    "scp": "set covering",
    "ufl": "facility location",
    "gap": "generalised assignment",
}


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache: Path = CACHE, contract: Path = CONTRACT) -> bytes:
    """One pinned file, from the cache or from its URL or mirrors, checked against size and SHA-256."""
    spec = next(f for f in json.loads(contract.read_text())["files"] if f["path"] == name)
    path = cache / name
    if path.exists():
        body = path.read_bytes()
        if len(body) == spec["bytes"] and sha256_bytes(body) == spec["sha256"]:
            return body
    errors = []
    for url in [spec["url"], *spec.get("mirrors", [])]:
        try:
            body = urllib.request.urlopen(url, timeout=300).read()
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue
        if len(body) == spec["bytes"] and sha256_bytes(body) == spec["sha256"]:
            cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return body
        errors.append(f"{url}: {len(body)} bytes, sha256 {sha256_bytes(body)}")
    raise RuntimeError(f"{name}: no source matched the contract: {errors}")


@dataclass
class SetCover:
    """min c'x subject to A x >= 1, x binary. A is rows x columns, 0/1."""

    name: str
    cost: np.ndarray
    a: sp.csc_matrix
    best: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.a.shape


@dataclass
class Facility:
    """Uncapacitated facility location: min sum f_i y_i + sum c_ij x_ij, sum_i x_ij = 1, x_ij <= y_i."""

    name: str
    fixed: np.ndarray  # facilities
    cost: np.ndarray  # facilities x customers
    best: float


@dataclass
class Assignment:
    """Generalised assignment, minimisation: every job to one agent, agent loads within capacity."""

    name: str
    cost: np.ndarray  # agents x jobs
    weight: np.ndarray  # agents x jobs
    capacity: np.ndarray  # agents
    best: float
    lower: float


def parse_scp(text: str) -> tuple[np.ndarray, sp.csc_matrix]:
    """OR-Library set covering format: m n, n costs, then for each row the number of columns and their indices."""
    t = np.array(text.split(), dtype=np.int64)
    m, n = int(t[0]), int(t[1])
    cost = t[2 : 2 + n].astype(float)
    i = 2 + n
    rows, cols = [], []
    for r in range(m):
        k = int(t[i])
        idx = t[i + 1 : i + 1 + k] - 1
        rows.append(np.full(k, r))
        cols.append(idx)
        i += 1 + k
    if i != len(t):
        raise ValueError("set covering file not fully read")
    r, c = np.concatenate(rows), np.concatenate(cols)
    a = sp.csc_matrix((np.ones(len(r)), (r, c)), shape=(m, n))
    a.sum_duplicates()
    a.data[:] = 1.0
    return cost, a


def parse_ufl(text: str) -> tuple[np.ndarray, np.ndarray]:
    """OR-Library warehouse location format: m n, m lines of capacity and fixed cost, then per customer the demand
    and the m costs of serving all its demand from each facility. Capacities are ignored (uncapacitated)."""
    t = text.split()
    m, n = int(t[0]), int(t[1])
    i = 2
    fixed = np.empty(m)
    for k in range(m):
        fixed[k] = float(t[i + 1])
        i += 2
    cost = np.empty((m, n))
    for j in range(n):
        i += 1  # demand
        cost[:, j] = np.array(t[i : i + m], dtype=float)
        i += m
    if i != len(t):
        raise ValueError("facility location file not fully read")
    return fixed, cost


def parse_gap(text: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """OR-Library generalised assignment format: the number of problems, then for each: m n, costs, weights, caps."""
    t = np.array(text.split(), dtype=np.int64)
    out, i = [], 1
    for _ in range(int(t[0])):
        m, n = int(t[i]), int(t[i + 1])
        i += 2
        c = t[i : i + m * n].reshape(m, n).astype(float)
        i += m * n
        a = t[i : i + m * n].reshape(m, n).astype(float)
        i += m * n
        b = t[i : i + m].astype(float)
        i += m
        out.append((c, a, b))
    if i != len(t):
        raise ValueError("generalised assignment file not fully read")
    return out


def ufl_value(fixed: np.ndarray, cost: np.ndarray, assign: np.ndarray) -> float:
    """Cost of a facility location solution given as the facility serving each customer."""
    return float(fixed[np.unique(assign)].sum() + cost[assign, np.arange(cost.shape[1])].sum())


def scp_best_values() -> dict[str, float]:
    out = {}
    for line in fetch("scp_best.txt").decode().splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = float(parts[1])
    return out


def gap_bounds() -> dict[str, tuple[float, float]]:
    out = {}
    for line in fetch("gap_bounds.txt").decode().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].endswith("_Min"):
            out[parts[0][:-4]] = (float(parts[1]), float(parts[2]))
    return out


def load_instance(family: str, name: str):
    """Read one instance and attach its optimal or best known value."""
    if family == "scp":
        cost, a = parse_scp(fetch(f"{name}.txt").decode())
        return SetCover(name, cost, a, scp_best_values()[name])
    if family == "ufl":
        fixed, cost = parse_ufl(fetch(f"{name}.txt").decode())
        opt = fetch(f"{name}.txt.opt").decode().split()
        assign, value = np.array(opt[:-1], dtype=int), float(opt[-1])
        if abs(ufl_value(fixed, cost, assign) - value) > 1e-6 * max(1.0, value):
            raise ValueError(f"{name}: the published optimal assignment does not reproduce its value")
        return Facility(name, fixed, cost, value)
    if family == "gap":
        kind, m, n = name[0], int(name[1:3]), int(name[3:])
        problems = parse_gap(fetch(f"gap{kind}.txt").decode())
        c, a, b = next(p for p in problems if p[0].shape == (m, n))
        lower, best = gap_bounds()[name]
        return Assignment(name, c, a, b, best, lower)
    raise ValueError(family)


# --------------------------------------------------------------------------------------------
# Set covering heuristics
# --------------------------------------------------------------------------------------------


def scp_remove_redundant(inst: SetCover, chosen: np.ndarray) -> np.ndarray:
    """Drop columns, most expensive first, while every row stays covered."""
    a = inst.a
    sel = np.flatnonzero(chosen)
    cover = np.asarray(a[:, sel].sum(axis=1)).ravel()
    keep = chosen.copy()
    for j in sel[np.argsort(-inst.cost[sel], kind="stable")]:
        rows = a.indices[a.indptr[j] : a.indptr[j + 1]]
        if np.all(cover[rows] >= 2):
            keep[j] = False
            cover[rows] -= 1
    return keep


def scp_greedy(inst: SetCover, cost: np.ndarray | None = None, start: np.ndarray | None = None) -> np.ndarray:
    """Chvatal's greedy: repeatedly take the column with the lowest cost per newly covered row, then drop redundancy.

    ``cost`` replaces the true costs in the ratio (the Lagrangian heuristic passes adjusted costs), ``start`` is a set
    of columns taken first.
    """
    a = inst.a
    ar = a.tocsr()
    n = a.shape[1]
    ratio_cost = inst.cost if cost is None else np.maximum(cost, 1e-9)
    chosen = np.zeros(n, dtype=bool) if start is None else start.copy()
    covered = np.asarray(a[:, chosen].sum(axis=1)).ravel() > 0
    count = np.asarray(ar[~covered].sum(axis=0)).ravel()
    while not covered.all():
        with np.errstate(divide="ignore"):
            score = np.where(count > 0, ratio_cost / np.maximum(count, 1), np.inf)
        j = int(np.argmin(score))
        chosen[j] = True
        rows = a.indices[a.indptr[j] : a.indptr[j + 1]]
        new = rows[~covered[rows]]
        covered[new] = True
        count -= np.asarray(ar[new].sum(axis=0)).ravel().astype(count.dtype)
    return scp_remove_redundant(inst, chosen)


def scp_lagrangian(inst: SetCover, iterations: int = LAGRANGE_ITERATIONS) -> tuple[np.ndarray, float, list[float]]:
    """Beasley's (1990) Lagrangian heuristic: subgradient optimisation of the relaxation of the covering rows.

    Each iteration solves the relaxation (take every column with negative Lagrangian cost), and every fifth one turns
    that solution into a cover with the greedy, using the Lagrangian costs. The step size starts at 2 and halves after
    30 iterations without a better bound, and the search stops when it falls below 0.005, when the bound proves the
    best cover optimal, or after ``iterations``. Returns the best cover, the best lower bound and the best cover value
    after each iteration.
    """
    a = inst.a
    m = a.shape[0]
    c = inst.cost
    ar = a.tocsr()
    # start: u_i = the lowest cost per covered row among the columns covering row i
    per_row = c / np.asarray(a.sum(axis=0)).ravel()
    u = np.array(
        [per_row[ar.indices[ar.indptr[i] : ar.indptr[i + 1]]].min() for i in range(m)],
        dtype=float,
    )
    best_x = scp_greedy(inst)
    ub = float(c[best_x].sum())
    lb = -np.inf
    f, stall = 2.0, 0
    trace = []
    for it in range(iterations):
        red = c - a.T @ u
        x = red < 0
        value = float(red[x].sum() + u.sum())
        if value > lb + 1e-9:
            lb, stall = value, 0
        else:
            stall += 1
            if stall >= 30:
                f, stall = f / 2, 0
        if it % 5 == 0:
            cand = scp_greedy(inst, cost=np.maximum(red, 0) + 1e-6 * c, start=x)
            val = float(c[cand].sum())
            if val < ub - 1e-9:
                ub, best_x = val, cand
        trace.append(ub)
        g = 1.0 - np.asarray(a[:, x].sum(axis=1)).ravel()
        g[(u <= 0) & (g < 0)] = 0.0
        norm = float(g @ g)
        if norm == 0 or ub - lb < 1 - 1e-9 or f < 0.005:
            trace.extend([ub] * (iterations - it - 1))
            break
        u = np.maximum(0.0, u + f * (1.05 * ub - value) / norm * g)
    return best_x, lb, trace


# --------------------------------------------------------------------------------------------
# Facility location heuristics
# --------------------------------------------------------------------------------------------


def ufl_cost(inst: Facility, open_: np.ndarray) -> float:
    return float(inst.fixed[open_].sum() + inst.cost[open_].min(axis=0).sum())


def ufl_add(inst: Facility) -> np.ndarray:
    """Greedy ADD (Kuehn and Hamburger 1963): open the facility that lowers the total cost most, until none does."""
    m = inst.cost.shape[0]
    open_ = np.zeros(m, dtype=bool)
    first = int(np.argmin(inst.fixed + inst.cost.sum(axis=1)))
    open_[first] = True
    current = inst.cost[first].copy()
    fixed_open = inst.fixed[first]
    total = fixed_open + current.sum()
    while True:
        cand = fixed_open + inst.fixed + np.minimum(inst.cost, current).sum(axis=1)
        cand[open_] = np.inf
        k = int(np.argmin(cand))
        if cand[k] >= total - 1e-9:
            return open_
        open_[k] = True
        current = np.minimum(current, inst.cost[k])
        fixed_open += inst.fixed[k]
        total = cand[k]


def ufl_local_search(inst: Facility, open_: np.ndarray) -> tuple[np.ndarray, int]:
    """Best-improvement local search with three moves: open one facility, close one, or swap an open for a closed
    one (Teitz and Bart 1968). Returns the local optimum and the number of moves made."""
    open_ = open_.copy()
    total = ufl_cost(inst, open_)
    moves = 0
    m = len(open_)
    while True:
        best_val, best_move = total, None
        opened = np.flatnonzero(open_)
        closed = np.flatnonzero(~open_)
        cur = inst.cost[opened]
        order = np.argsort(cur, axis=0)
        first = cur[order[0], np.arange(cur.shape[1])]
        second = cur[order[1], np.arange(cur.shape[1])] if len(opened) > 1 else np.full(cur.shape[1], np.inf)
        first_idx = opened[order[0]]
        fixed_open = inst.fixed[opened].sum()
        # open k
        if len(closed):
            vals = fixed_open + inst.fixed[closed] + np.minimum(inst.cost[closed], first).sum(axis=1)
            k = int(np.argmin(vals))
            if vals[k] < best_val - 1e-9:
                best_val, best_move = vals[k], ("open", closed[k], None)
        for i in opened:
            served_by_i = first_idx == i
            after_close = np.where(served_by_i, second, first)
            if len(opened) > 1:
                val = fixed_open - inst.fixed[i] + after_close.sum()
                if val < best_val - 1e-9:
                    best_val, best_move = val, ("close", i, None)
            if len(closed):
                vals = (
                    fixed_open
                    - inst.fixed[i]
                    + inst.fixed[closed]
                    + np.minimum(inst.cost[closed], after_close).sum(axis=1)
                )
                k = int(np.argmin(vals))
                if vals[k] < best_val - 1e-9:
                    best_val, best_move = vals[k], ("swap", i, closed[k])
        if best_move is None or m == 0:
            return open_, moves
        kind, i, k = best_move
        if kind == "open":
            open_[i] = True
        elif kind == "close":
            open_[i] = False
        else:
            open_[i], open_[k] = False, True
        total = best_val
        moves += 1


# --------------------------------------------------------------------------------------------
# Generalised assignment heuristics
# --------------------------------------------------------------------------------------------


def gap_value(inst: Assignment, assign: np.ndarray) -> float:
    return float(inst.cost[assign, np.arange(len(assign))].sum())


def gap_feasible(inst: Assignment, assign: np.ndarray) -> bool:
    load = np.bincount(
        assign,
        weights=inst.weight[assign, np.arange(len(assign))],
        minlength=len(inst.capacity),
    )
    return bool(np.all(load <= inst.capacity + 1e-9))


def gap_mthg(inst: Assignment, desirability: np.ndarray) -> np.ndarray | None:
    """Martello and Toth's (1981) regret heuristic: repeatedly assign the job whose best feasible agent beats its
    second best by the most (lower desirability is better), then move single jobs to cheaper feasible agents."""
    m, n = inst.cost.shape
    residual = inst.capacity.copy()
    assign = np.full(n, -1)
    left = np.ones(n, dtype=bool)
    for _ in range(n):
        fits = (inst.weight <= residual[:, None]) & left[None, :]
        d = np.where(fits, desirability, np.inf)
        idx = np.argsort(d, axis=0)[:2]
        jobs = np.arange(n)
        best = d[idx[0], jobs]
        second = d[idx[1], jobs] if m > 1 else np.full(n, np.inf)
        with np.errstate(invalid="ignore"):
            regret = np.where(np.isinf(second) & np.isfinite(best), np.inf, second - best)
        regret[~left] = -np.inf
        if np.any(left & np.isinf(best)):
            return None
        j = int(np.argmax(regret))
        i = int(idx[0, j])
        assign[j] = i
        residual[i] -= inst.weight[i, j]
        left[j] = False
    # improvement: move each job to its cheapest feasible agent
    for j in range(n):
        i = assign[j]
        ok = inst.weight[:, j] <= residual
        ok[i] = False
        cand = np.where(ok, inst.cost[:, j], np.inf)
        k = int(np.argmin(cand))
        if cand[k] < inst.cost[i, j]:
            residual[i] += inst.weight[i, j]
            residual[k] -= inst.weight[k, j]
            assign[j] = k
    return assign


def gap_greedy(inst: Assignment) -> np.ndarray | None:
    """MTHG with four desirability measures (cost, weight, weight relative to the capacity, cost times weight),
    keeping the best feasible result, as Martello and Toth recommend trying several."""
    c, a, b = inst.cost, inst.weight, inst.capacity
    best, best_val = None, np.inf
    for d in (c, a, a / b[:, None], c * a):
        sol = gap_mthg(inst, d)
        if sol is not None and gap_feasible(inst, sol):
            val = gap_value(inst, sol)
            if val < best_val:
                best, best_val = sol, val
    return best


def gap_local_search(inst: Assignment, assign: np.ndarray) -> tuple[np.ndarray, int]:
    """Best-improvement local search over shift moves (one job to another agent) and swap moves (two jobs on
    different agents exchange agents), keeping capacities. Returns the local optimum and the number of moves."""
    c, a, b = inst.cost, inst.weight, inst.capacity
    m, n = c.shape
    assign = assign.copy()
    jobs = np.arange(n)
    moves = 0
    while True:
        load = np.bincount(assign, weights=a[assign, jobs], minlength=m)
        residual = b - load
        cur = c[assign, jobs]
        # shift: job j from assign[j] to agent i
        shift_ok = a <= residual[:, None]
        shift_ok[assign, jobs] = False
        shift_gain = np.where(shift_ok, cur[None, :] - c, -np.inf)
        si, sj = np.unravel_index(np.argmax(shift_gain), shift_gain.shape)
        best_gain, best = shift_gain[si, sj], ("shift", sj, si)
        # swap: jobs j and k exchange agents
        aj = assign
        cj_to_k = c[aj[None, :], jobs[:, None]]  # [j, k]: cost of job j on k's agent
        wj_to_k = a[aj[None, :], jobs[:, None]]
        gain = cur[:, None] + cur[None, :] - cj_to_k - cj_to_k.T
        # capacity of k's agent after: residual[aj[k]] + a[aj[k], k] - a[aj[k], j] >= 0, same for j's agent
        own_w = a[aj, jobs]
        fit_k = residual[aj][None, :] + own_w[None, :] - wj_to_k >= -1e-9
        ok = fit_k & fit_k.T & (aj[:, None] != aj[None, :])
        gain = np.where(ok, gain, -np.inf)
        wj, wk = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[wj, wk] > best_gain:
            best_gain, best = gain[wj, wk], ("swap", wj, wk)
        if not best_gain > 1e-9:
            return assign, moves
        if best[0] == "shift":
            assign[best[1]] = best[2]
        else:
            j, k = best[1], best[2]
            assign[j], assign[k] = assign[k], assign[j]
        moves += 1


# --------------------------------------------------------------------------------------------
# The exact solver
# --------------------------------------------------------------------------------------------


@dataclass
class Model:
    """A minimisation MIP in column-wise sparse form."""

    cost: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    row_lower: np.ndarray
    row_upper: np.ndarray
    matrix: sp.csc_matrix
    integer: np.ndarray
    offset: float = 0.0


def scp_model(inst: SetCover) -> Model:
    m, n = inst.shape
    return Model(
        inst.cost,
        np.zeros(n),
        np.ones(n),
        np.ones(m),
        np.full(m, np.inf),
        inst.a.tocsc(),
        np.ones(n, bool),
    )


def ufl_model(inst: Facility) -> Model:
    """The strong formulation: variables y (m) then x (m x n, customer-major), x_ij <= y_i for every pair."""
    m, n = inst.cost.shape
    nx = m * n
    # x index: j * m + i
    j_idx = np.repeat(np.arange(n), m)
    i_idx = np.tile(np.arange(m), n)
    x_cols = m + np.arange(nx)
    # assignment rows 0..n-1: sum_i x_ij = 1
    r1, c1, v1 = j_idx, x_cols, np.ones(nx)
    # linking rows n..n+nx-1: x_ij - y_i <= 0
    link = n + np.arange(nx)
    r2 = np.concatenate([link, link])
    c2 = np.concatenate([x_cols, i_idx])
    v2 = np.concatenate([np.ones(nx), -np.ones(nx)])
    a = sp.csc_matrix(
        (
            np.concatenate([v1, v2]),
            (np.concatenate([r1, r2]), np.concatenate([c1, c2])),
        ),
        shape=(n + nx, m + nx),
    )
    cost = np.concatenate([inst.fixed, inst.cost.T.ravel()])
    integer = np.zeros(m + nx, dtype=bool)
    integer[:m] = True
    row_lower = np.concatenate([np.ones(n), np.full(nx, -np.inf)])
    row_upper = np.concatenate([np.ones(n), np.zeros(nx)])
    return Model(cost, np.zeros(m + nx), np.ones(m + nx), row_lower, row_upper, a, integer)


def gap_model(inst: Assignment) -> Model:
    """Variables x_ij agent-major (i * n + j): one agent per job, loads within capacity."""
    m, n = inst.cost.shape
    nv = m * n
    i_idx = np.repeat(np.arange(m), n)
    j_idx = np.tile(np.arange(n), m)
    cols = np.arange(nv)
    rows = np.concatenate([j_idx, n + i_idx])
    vals = np.concatenate([np.ones(nv), inst.weight.ravel()])
    a = sp.csc_matrix((vals, (rows, np.concatenate([cols, cols]))), shape=(n + m, nv))
    row_lower = np.concatenate([np.ones(n), np.full(m, -np.inf)])
    row_upper = np.concatenate([np.ones(n), inst.capacity])
    return Model(
        inst.cost.ravel(),
        np.zeros(nv),
        np.ones(nv),
        row_lower,
        row_upper,
        a,
        np.ones(nv, bool),
    )


def highs_for(model: Model, relax: bool = False) -> highspy.Highs:
    h = highspy.Highs()
    for k, v in (
        ("output_flag", False),
        ("threads", 1),
        ("random_seed", 0),
        ("mip_rel_gap", 0.0),
        ("mip_abs_gap", 1e-6),
        ("mip_max_nodes", NODE_LIMIT),
        ("time_limit", TIME_GUARD),
    ):
        h.setOptionValue(k, v)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = model.matrix.shape[1], model.matrix.shape[0]
    lp.col_cost_ = model.cost
    lp.col_lower_ = model.lower
    lp.col_upper_ = model.upper
    inf = highspy.kHighsInf
    lp.row_lower_ = np.where(np.isinf(model.row_lower), -inf, model.row_lower)
    lp.row_upper_ = np.where(np.isinf(model.row_upper), inf, model.row_upper)
    mat = model.matrix
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr
    lp.a_matrix_.index_ = mat.indices
    lp.a_matrix_.value_ = mat.data
    if not relax:
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous for b in model.integer
        ]
    h.passModel(lp)
    return h


def solve_lp(model: Model) -> dict:
    h = highs_for(model, relax=True)
    t0 = time.perf_counter()
    h.run()
    info = h.getInfo()
    return {
        "lp_bound": float(info.objective_function_value),
        "lp_iterations": int(info.simplex_iteration_count),
        "lp_seconds": time.perf_counter() - t0,
    }


def solve_mip(model: Model) -> dict:
    """Run HiGHS to optimality or the node limit, recording every improving solution and the bounds at checkpoints."""
    h = highs_for(model)
    improving: list[dict] = []
    checkpoints: dict[int, dict] = {}
    t0 = time.perf_counter()
    pending = list(CHECKPOINTS)

    def on_improving(event) -> None:
        d = event.data_out
        improving.append(
            {
                "nodes": int(d.mip_node_count),
                "value": float(d.objective_function_value),
                "seconds": time.perf_counter() - t0,
            }
        )

    def on_interrupt(event) -> None:
        d = event.data_out
        nodes = int(d.mip_node_count)
        while pending and nodes >= pending[0]:
            checkpoints[pending.pop(0)] = {
                "primal": float(d.mip_primal_bound),
                "dual": float(d.mip_dual_bound),
                "seconds": time.perf_counter() - t0,
            }

    h.cbMipImprovingSolution.subscribe(on_improving)
    h.cbMipInterrupt.subscribe(on_interrupt)
    h.run()
    seconds = time.perf_counter() - t0
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    return {
        "status": status,
        "value": float(info.objective_function_value) if info.primal_solution_status else float("nan"),
        "dual": float(info.mip_dual_bound),
        "nodes": int(info.mip_node_count),
        "iterations": int(info.simplex_iteration_count),
        "seconds": seconds,
        "improving": improving,
        "checkpoints": {str(k): v for k, v in checkpoints.items()},
    }


# --------------------------------------------------------------------------------------------
# One instance
# --------------------------------------------------------------------------------------------


def run_instance(task: tuple[str, str, str]) -> dict:
    family, group, name = task
    inst = load_instance(family, name)
    out: dict = {"family": family, "group": group, "name": name, "best": inst.best}
    timings: dict = {}
    t0 = time.perf_counter()
    if family == "scp":
        m, n = inst.shape
        out["size"] = f"{m} rows x {n} columns"
        out["density"] = float(inst.a.nnz / (m * n))
        g = scp_greedy(inst)
        out["greedy"] = float(inst.cost[g].sum())
        timings["greedy"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        x, lb, trace = scp_lagrangian(inst)
        out["improved"] = float(inst.cost[x].sum())
        out["lagrangian_bound"] = lb
        out["improved_trace"] = trace
        timings["improved"] = time.perf_counter() - t1
        model = scp_model(inst)
    elif family == "ufl":
        m, n = inst.cost.shape
        out["size"] = f"{m} facilities x {n} customers"
        g = ufl_add(inst)
        out["greedy"] = ufl_cost(inst, g)
        out["greedy_open"] = int(g.sum())
        timings["greedy"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        x, moves = ufl_local_search(inst, g)
        out["improved"] = ufl_cost(inst, x)
        out["improved_moves"] = moves
        out["improved_open"] = int(x.sum())
        timings["improved"] = time.perf_counter() - t1
        model = ufl_model(inst)
    else:
        m, n = inst.cost.shape
        out["size"] = f"{m} agents x {n} jobs"
        out["lower"] = inst.lower
        g = gap_greedy(inst)
        out["greedy"] = gap_value(inst, g) if g is not None else float("nan")
        timings["greedy"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        if g is not None:
            x, moves = gap_local_search(inst, g)
            out["improved"] = gap_value(inst, x)
            out["improved_moves"] = moves
        else:
            out["improved"] = float("nan")
        timings["improved"] = time.perf_counter() - t1
        model = gap_model(inst)
    lp = solve_lp(model)
    out["lp_bound"] = lp["lp_bound"]
    out["lp_iterations"] = lp["lp_iterations"]
    timings["lp"] = lp.pop("lp_seconds")
    mip = solve_mip(model)
    timings["mip"] = mip.pop("seconds")
    timings["mip_improving"] = [s.pop("seconds") for s in mip["improving"]]
    timings["mip_checkpoints"] = {k: v.pop("seconds") for k, v in mip["checkpoints"].items()}
    out["mip"] = mip
    return {"result": out, "timings": timings}


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def gap_pct(value: float, best: float) -> float:
    return 100.0 * (value - best) / best


def incumbent_at(mip: dict, nodes: int) -> float:
    """Best solution value the solver had found by the given node count (inf if none)."""
    vals = [s["value"] for s in mip["improving"] if s["nodes"] <= nodes]
    return min(vals) if vals else float("inf")


def nodes_to_reach(mip: dict, target: float) -> int | None:
    """Nodes the solver needed to find a solution at least as good as ``target``."""
    for s in mip["improving"]:
        if s["value"] <= target + 1e-6 * max(1.0, abs(target)):
            return s["nodes"]
    return None


def fmt(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "  n/a"
    return f"{0.0 if abs(x) < 0.5 * 10**-digits else x:.{digits}f}"


def root_value(mip: dict) -> float:
    """Best solution found at the root node (before any branching)."""
    return incumbent_at(mip, 0)


def print_report(res: dict) -> None:
    rows = res["results"]
    print(f"HiGHS {res['highs']}, one thread, node limit {NODE_LIMIT:,}, optimality gap 0")
    print(f"Lagrangian heuristic: {LAGRANGE_ITERATIONS} subgradient iterations, a cover every fifth")
    print("Gaps in % above the optimal or best known value; nodes are branch-and-bound nodes")
    for family in FAMILIES:
        fam = [r for r in rows if r["family"] == family]
        if not fam:
            continue
        print(f"\n{FAMILY_NAME[family].capitalize()} ({len(fam)} instances)")
        print(
            "  instance   size                              best      greedy  improved  LP bound   "
            "MIP@root  MIP@100  MIP@1k  MIP@limit  bound@limit  proved  nodes  nodes-to-best"
        )
        for r in fam:
            mip = r["mip"]
            proved = mip["status"] == "Optimal"
            to_best = nodes_to_reach(mip, r["best"])
            cells = [
                f"{r['name']:9s}",
                f"{r['size']:32s}",
                f"{r['best']:>10.2f}",
                f"{fmt(gap_pct(r['greedy'], r['best'])):>8s}",
                f"{fmt(gap_pct(r['improved'], r['best'])):>8s}",
                f"{fmt(-gap_pct(r['lp_bound'], r['best'])):>8s}",
                f"{fmt(gap_pct(root_value(mip), r['best'])):>9s}",
                f"{fmt(gap_pct(incumbent_at(mip, 100), r['best'])):>8s}",
                f"{fmt(gap_pct(incumbent_at(mip, 1000), r['best'])):>7s}",
                f"{fmt(gap_pct(mip['value'], r['best'])):>9s}",
                f"{fmt(-gap_pct(mip['dual'], r['best'])):>11s}",
                f"{'yes' if proved else 'no':>6s}",
                f"{mip['nodes']:>7d}",
                f"{'-' if to_best is None else to_best:>8}",
            ]
            print("  " + "  ".join(cells))
        print_family_summary(fam)
    print_comparisons(rows)
    print_lagrangian(rows)
    print_structure(rows)


def print_family_summary(fam: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for r in fam:
        groups.setdefault(r["group"], []).append(r)
    print("  by set: mean gap % of greedy, improved, MIP at root, at 1,000 nodes and at the limit,")
    print("  LP bound below best (%), instances proved optimal, median nodes when proved")
    for g, rs in groups.items():

        def mean(f, rs=rs):
            v = np.array([f(r) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            return float(v.mean()) if len(v) else float("nan")

        proved = [r for r in rs if r["mip"]["status"] == "Optimal"]
        med = int(np.median([r["mip"]["nodes"] for r in proved])) if proved else None
        print(
            f"    {g:5s} greedy {fmt(mean(lambda r: gap_pct(r['greedy'], r['best'])))}"
            f"  improved {fmt(mean(lambda r: gap_pct(r['improved'], r['best'])))}"
            f"  MIP root {fmt(mean(lambda r: gap_pct(root_value(r['mip']), r['best'])))}"
            f"  1k {fmt(mean(lambda r: gap_pct(incumbent_at(r['mip'], 1000), r['best'])))}"
            f"  limit {fmt(mean(lambda r: gap_pct(r['mip']['value'], r['best'])))}"
            f"  LP {fmt(mean(lambda r: -gap_pct(r['lp_bound'], r['best'])))}"
            f"  proved {len(proved)}/{len(rs)}  median nodes {'-' if med is None else med}"
        )


def print_comparisons(rows: list[dict]) -> None:
    """How often the solver's root node, and its final solution, are at least as good as each heuristic."""
    print("\nSolver against heuristics, instances where the solver's solution is at least as good")
    for family in FAMILIES:
        fam = [r for r in rows if r["family"] == family]
        if not fam:
            continue

        def count(f, fam=fam):
            return sum(bool(f(r)) for r in fam)

        root_g = count(lambda r: root_value(r["mip"]) <= r["greedy"] + 1e-6)
        root_i = count(lambda r: root_value(r["mip"]) <= r["improved"] + 1e-6)
        root_strict = count(lambda r: root_value(r["mip"]) < r["improved"] - 1e-6)
        final_best = count(lambda r: r["mip"]["value"] <= r["best"] + 1e-6)
        improved_best = count(lambda r: r["improved"] <= r["best"] + 1e-6)
        greedy_best = count(lambda r: r["greedy"] <= r["best"] + 1e-6)
        proved = count(lambda r: r["mip"]["status"] == "Optimal")
        at_root = count(lambda r: r["mip"]["status"] == "Optimal" and r["mip"]["nodes"] <= 1)
        n = len(fam)
        print(
            f"  {FAMILY_NAME[family]:23s} root >= greedy {root_g}/{n}  root >= improved {root_i}/{n}"
            f"  (strictly better {root_strict})  best value found: greedy {greedy_best}, improved {improved_best},"
            f" solver {final_best}  proved {proved}/{n} ({at_root} at the root)"
        )


def print_lagrangian(rows: list[dict]) -> None:
    scp = [r for r in rows if r["family"] == "scp"]
    if not scp:
        return
    print("\nSet covering bounds: Lagrangian against LP relaxation, % below best")
    for r in scp:
        print(
            f"  {r['name']:9s} LP {fmt(-gap_pct(r['lp_bound'], r['best']))}"
            f"  Lagrangian {fmt(-gap_pct(r['lagrangian_bound'], r['best']))}"
        )


def harmonic(d: int) -> float:
    """H(d) = 1 + 1/2 + ... + 1/d, Chvatal's bound on greedy cost over the LP bound when no column covers more
    than d rows."""
    return float(np.sum(1.0 / np.arange(1, d + 1)))


def ufl_open_in(inst: Facility, name: str) -> np.ndarray:
    """Facilities open in UflLib's published optimal assignment."""
    opt = fetch(f"{name}.txt.opt").decode().split()
    open_ = np.zeros(len(inst.fixed), dtype=bool)
    open_[np.array(opt[:-1], dtype=int)] = True
    return open_


def print_structure(rows: list[dict]) -> None:
    """What the instances look like: the features the article uses to explain where each method struggles."""
    print("\nInstance structure")
    scp = [r for r in rows if r["family"] == "scp"]
    if scp:
        print("  Set covering by set: density (% of row-column pairs covered), cost range, largest column")
        print("  (rows covered, d) and Chvatal's factor H(d), largest greedy cost over the LP bound and over best")
        groups: dict[str, list[dict]] = {}
        for r in scp:
            groups.setdefault(r["group"], []).append(r)
        for g, rs in groups.items():
            insts = [load_instance("scp", r["name"]) for r in rs]
            d = [int(np.diff(i.a.indptr).max()) for i in insts]
            h = [harmonic(k) for k in d]
            to_lp = max(r["greedy"] / r["lp_bound"] for r in rs)
            to_best = max(r["greedy"] / r["best"] for r in rs)
            density = np.mean([100.0 * i.a.nnz / (i.shape[0] * i.shape[1]) for i in insts])
            cmin = min(int(i.cost.min()) for i in insts)
            cmax = max(int(i.cost.max()) for i in insts)
            print(
                f"    {g:5s} density {density:5.1f}  costs {cmin}-{cmax}  d {min(d)}-{max(d)}"
                f"  H(d) {min(h):.2f}-{max(h):.2f}  greedy/LP {to_lp:.3f}  greedy/best {to_best:.3f}"
            )
    ufl = [r for r in rows if r["family"] == "ufl"]
    if ufl:
        print("  Facility location: facilities open in the optimum, after greedy ADD and after local search,")
        print("  and fixed costs as % of the optimal total")
        for r in ufl:
            inst = load_instance("ufl", r["name"])
            opt_open = ufl_open_in(inst, r["name"])
            share = 100.0 * inst.fixed[opt_open].sum() / inst.best
            print(
                f"    {r['name']:9s} optimum {int(opt_open.sum()):3d}  greedy {r['greedy_open']:3d}"
                f"  local search {r['improved_open']:3d}  fixed share {share:5.1f}"
            )
    gap = [r for r in rows if r["family"] == "gap"]
    if gap:
        print("  Generalised assignment by type: total capacity over the total load if every job went to its")
        print("  lightest agent and to an average agent, correlation of cost with resource use (mean over")
        print("  instances), and published values proven optimal (lower bound equal to the best known value)")
        groups = {}
        for r in gap:
            groups.setdefault(r["group"], []).append(r)
        for g, rs in groups.items():
            insts = [load_instance("gap", r["name"]) for r in rs]
            lightest = np.mean([i.capacity.sum() / i.weight.min(axis=0).sum() for i in insts])
            average = np.mean([i.capacity.sum() / i.weight.mean(axis=0).sum() for i in insts])
            corr = np.mean([np.corrcoef(i.cost.ravel(), i.weight.ravel())[0, 1] for i in insts])
            exact = sum(abs(i.lower - i.best) < 1e-9 for i in insts)
            print(
                f"    {g:5s} capacity/lightest {lightest:5.2f}  capacity/average {average:5.2f}"
                f"  corr(cost, use) {corr:+.2f}  proven {exact}/{len(rs)}"
            )
        print("  Type D: published lower bound and best known value, the solver's bound and solution at the limit")
        for r in gap:
            if r["group"] != "D":
                continue
            print(
                f"    {r['name']:9s} published {r['lower']:8.0f} to {r['best']:8.0f}"
                f"  solver {r['mip']['dual']:10.1f} to {r['mip']['value']:8.0f}"
            )


def summarise_timings(res: dict) -> str:
    lines = ["Wall-clock seconds on the machine that ran analysis.py, one thread per instance"]
    lines.append("(not compared between machines: a slower or faster processor scales every column)")
    lines.append("  instance   greedy  improved      LP      MIP  first sol.  matched improved  reached best")
    for r, t in zip(res["results"], res["timings"], strict=True):
        imp, secs = r["mip"]["improving"], t["mip_improving"]

        def when(target, imp=imp, secs=secs):
            return next((s for x, s in zip(imp, secs, strict=True) if x["value"] <= target + 1e-6), float("nan"))

        first = secs[0] if secs else float("nan")
        lines.append(
            f"  {r['name']:9s} {t['greedy']:7.2f}  {t['improved']:8.2f}  {t['lp']:6.2f}  {t['mip']:7.1f}  {first:10.2f}"
            f"  {when(r['improved']):16.2f}  {when(r['best']):12.2f}"
        )
    lines.append("\nBy problem: median and largest seconds")
    for family in FAMILIES:
        pairs = [(r, t) for r, t in zip(res["results"], res["timings"], strict=True) if r["family"] == family]
        if not pairs:
            continue

        def stat(values: list[float]) -> str:
            v = np.array([x for x in values if np.isfinite(x)])
            return f"{np.median(v):6.2f} / {v.max():6.2f}" if len(v) else "   n/a"

        def matched(r: dict, t: dict) -> float:
            return next(
                (
                    s
                    for x, s in zip(r["mip"]["improving"], t["mip_improving"], strict=True)
                    if x["value"] <= r["improved"] + 1e-6
                ),
                float("nan"),
            )

        lines.append(
            f"  {FAMILY_NAME[family]:23s} heuristics {stat([t['greedy'] + t['improved'] for _, t in pairs])}"
            f"  solver matched the better heuristic {stat([matched(r, t) for r, t in pairs])}"
            f"  solver total {stat([t['mip'] for _, t in pairs])}"
        )
    return "\n".join(lines) + "\n"


def tasks(quick: bool) -> list[tuple[str, str, str]]:
    out = []
    for family, sets in FAMILIES.items():
        for group, names in sets.items():
            for name in names[:1] if quick else names:
                out.append((family, group, name))
    return out


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating | np.integer):
        return obj.item()
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--from-results", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    out_dir = HERE / "results" / ("quick" if args.quick else "")
    if args.from_results:
        res = json.loads((out_dir / "results.json").read_text())
        (HERE / ("timings_quick.txt" if args.quick else "timings.txt")).write_text(summarise_timings(res))
        print_report(res)
        return 0
    todo = tasks(args.quick)
    # the largest instances first, so that the pool stays busy
    todo.sort(
        key=lambda t: (
            t[0] != "scp" or not t[2].startswith(("scpnrg", "scpnrh")),
            t[0] != "ufl",
        )
    )
    t0 = time.time()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            done = pool.map(run_instance, todo, chunksize=1)
    else:
        done = [run_instance(t) for t in todo]
    order = {t: i for i, t in enumerate(tasks(args.quick))}
    done.sort(key=lambda d: order[(d["result"]["family"], d["result"]["group"], d["result"]["name"])])
    print(f"{len(done)} instances in {time.time() - t0:.0f} s", file=sys.stderr)
    res = to_jsonable(
        {
            "highs": highspy.Highs().version(),
            "results": [d["result"] for d in done],
            "timings": [d["timings"] for d in done],
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res))
    (HERE / ("timings_quick.txt" if args.quick else "timings.txt")).write_text(summarise_timings(res))
    print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
