"""Data, estimators and rerun rules shared by analyse.py, figures.py and the tests.

The data are the 6,428 tau-bench and tau2-bench runs already committed in ../agent-eval-runs/data/runs.csv. Every
model-domain cell is a 0/1 matrix with tasks in rows and repeated runs in columns.
"""

import csv
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "agent-eval-runs" / "data" / "runs.csv"
RUNS_SHA256 = "0693a1a7491abf667793bd41b57724eeaed36da91a4c8fc2bea7528f31e91da2"
NAMES = {
    "claude-3.5-sonnet": "Sonnet 3.5",
    "claude-3.7-sonnet": "Sonnet 3.7",
    "gpt-4o": "GPT-4o",
    "gpt-4.1": "GPT-4.1",
    "gpt-4.1-mini": "GPT-4.1-mini",
    "o4-mini": "o4-mini",
}


def load(path=RUNS):
    """Outcomes and dollar costs per cell, keyed by (benchmark, domain, model); costs are NaN for tau-bench."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != RUNS_SHA256:
        raise ValueError(f"{path} is not the committed table of agent-eval-runs")
    cells = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(raw.decode("utf-8").splitlines()):
        cost = float(row["agent_cost"]) + float(row["user_cost"]) if row["agent_cost"] else np.nan
        key = (row["benchmark"], row["domain"], row["model"])
        cells[key][row["task_id"]][int(row["trial"])] = (int(row["reward"]), cost)
    outcomes, costs = {}, {}
    for key, tasks in cells.items():
        table = np.array([[runs[j] for j in sorted(runs)] for _, runs in sorted(tasks.items())], dtype=float)
        outcomes[key], costs[key] = table[:, :, 0], table[:, :, 1]
    return outcomes, costs


def pairs(cells):
    """The 20 comparisons: two models on the same tasks of the same benchmark."""
    return [(a, b) for a, b in itertools.combinations(cells, 2) if a[:2] == b[:2]]


def label(a, b):
    return f"{a[1]}: {NAMES[a[2]]} - {NAMES[b[2]]}"


# ---------------------------------------------------------------------------------------------- model-free estimators


def moment(y, a, b):
    """Unbiased estimate of p^a (1 - p)^b for each task, from its passes and fails (falling factorials)."""
    runs = y.shape[1]
    if a + b > runs:
        raise ValueError("more factors than runs")
    passes = y.sum(1)
    top = np.ones(len(y))
    for i in range(a):
        top *= passes - i
    for i in range(b):
        top *= runs - passes - i
    return top / np.prod([runs - i for i in range(a + b)])


def settled_facts(y, screen):
    """What the other runs say about tasks that agreed in `screen` runs, averaged over every choice of those runs.

    Returns per-task arrays: weight of agreeing, weight of agreeing and then splitting, and run-to-run variance in the
    other runs while agreeing and while split.
    """
    runs = y.shape[1]
    out = np.zeros((4, len(y)))
    choices = list(itertools.combinations(range(runs), screen))
    for chosen in choices:
        rest = [j for j in range(runs) if j not in chosen]
        passes, other = y[:, chosen].sum(1), y[:, rest]
        agree = (passes == 0) | (passes == screen)
        same = np.where(passes == 0, other.sum(1) == 0, other.sum(1) == len(rest))
        rate = other.mean(1)
        noise = rate * (1 - rate) * len(rest) / (len(rest) - 1)
        out += np.stack([agree, agree & ~same, agree * noise, ~agree * noise])
    return out / len(choices)


def next_run_disagrees(y, screen):
    """Chance that one more run disagrees with `screen` runs that agreed: (expected breaks, expected agreements)."""
    agree = moment(y, screen, 0) + moment(y, 0, screen)
    breaks = moment(y, screen, 1) + moment(y, 1, screen)
    return breaks.sum(), agree.sum()


# --------------------------------------------------------------------------------- task pass rates behind the runs


def beta_prior(y):
    """Beta prior for the true pass rates of a cell, by moments (the same fit as agent-eval-runs)."""
    runs, rate = y.shape[1], y.mean(1)
    within = (rate * (1 - rate)).mean() * runs / (runs - 1)
    between = rate.var(ddof=1) - within / runs
    mean = rate.mean()
    total = max(mean * (1 - mean) / max(between, 1e-3) - 1, 0.05)
    return mean * total, (1 - mean) * total


def draw_rates(y, size, rng):
    """size x tasks draws of the true pass rates given the observed runs."""
    a, b = beta_prior(y)
    passes = y.sum(1)
    return rng.beta(a + passes, b + y.shape[1] - passes, size=(size, len(y)))


# ------------------------------------------------------------------------------------------------------- rerun rules


def expected_noise(passes, runs, prior=(0.5, 0.5)):
    """Posterior mean of p(1 - p): never zero, also for a task that always passed or always failed."""
    a, b = passes + prior[0], runs - passes + prior[1]
    return a * b / ((a + b) * (a + b + 1))


def spread(target, rng):
    """Integers that add up to the same total as each row of target and stay within one of it."""
    edges = np.cumsum(target, axis=1)
    edges[:, -1] = np.round(edges[:, -1])
    cuts = np.ceil(np.concatenate([np.zeros((len(target), 1)), edges], axis=1) - rng.random((len(target), 1)))
    cuts[:, 0], cuts[:, -1] = 0, edges[:, -1]
    return np.diff(cuts, axis=1).astype(int)


def top_up(runs, score, total):
    """Real-valued reruns that bring each task towards runs proportional to score, never taking runs away."""
    low, high = np.zeros(len(runs)), total / score.min(axis=1)
    for _ in range(40):
        mid = (low + high) / 2
        over = np.maximum(runs, mid[:, None] * score).sum(1) > total
        high, low = np.where(over, mid, high), np.where(over, low, mid)
    extra = np.maximum(runs, high[:, None] * score) - runs
    return extra * ((total - runs.sum(1)) / extra.sum(1))[:, None]


def even(p, budgets, rng):
    """The same number of runs for every task. Yields (passes, runs) at each average budget."""
    passes, done = np.zeros(p.shape, dtype=int), 0
    for budget in budgets:
        passes = passes + rng.binomial(budget - done, p)
        done = budget
        yield passes, np.full(p.shape, budget)


def drop_settled(p, budgets, rng, screen):
    """Run every task `screen` times, then spend everything else on the tasks whose outcomes split."""
    passes = rng.binomial(screen, p)
    runs = np.full(p.shape, screen)
    split = (passes > 0) & (passes < screen)
    weight = split / np.maximum(split.sum(1, keepdims=True), 1)
    for budget in budgets:
        left = budget * p.shape[1] - runs.sum(1, keepdims=True)
        extra = spread(weight * left, rng)
        passes, runs = passes + rng.binomial(extra, p), runs + extra
        yield passes, runs


def proportional(p, budgets, rng, screen=2, truth=False):
    """Every task stays eligible: after each round, runs are topped up towards the square root of expected noise.

    A round is one run per task on average. With truth=True the score uses the true pass rates, the ceiling for any rule.
    """
    tasks = p.shape[1]
    passes, runs = rng.binomial(screen, p), np.full(p.shape, screen)
    for budget in range(screen + 1, max(budgets) + 1):
        score = np.sqrt(np.maximum(p * (1 - p), 1e-9)) if truth else np.sqrt(expected_noise(passes, runs))
        extra = spread(top_up(runs, score, budget * tasks), rng)
        passes, runs = passes + rng.binomial(extra, p), runs + extra
        if budget in budgets:
            yield passes, runs


# --------------------------------------------------------------------------------------------- estimates and intervals


def estimate(passes, runs):
    """Mean of the per-task pass rates, with the usual variance and one that never gives a settled task zero noise."""
    tasks, rate = passes.shape[1], passes / runs
    usual = (rate * (1 - rate) / (runs - 1)).sum(1) / tasks**2
    smooth = (expected_noise(passes, runs) / runs).sum(1) / tasks**2
    return rate.mean(1), usual, smooth


def screen_floor(p, screen):
    """Error of 'drop settled tasks' when split tasks are rerun for ever: per-cell variance total and bias total."""
    q = 1 - p
    bias = p**screen * q - q**screen * p
    second = p**screen * q**2 + q**screen * p**2
    return (second - bias**2).sum(1), bias.sum(1)


def obrien_fleming(looks, alpha=0.05, points=2001, width=8.0):
    """Critical z at each of `looks` equally spaced looks, O'Brien-Fleming shape, by numerical integration."""
    from scipy.stats import norm

    grid = np.linspace(-width, width, points) * np.sqrt(looks)
    step = grid[1] - grid[0]

    def crossing(constant):
        density, stopped = None, 0.0
        for _ in range(looks):
            if density is None:
                density = norm.pdf(grid)
            else:
                density = np.convolve(density, norm.pdf(grid) * step, mode="same")
            out = np.abs(grid) >= constant * np.sqrt(looks)  # |S_k| = sqrt(k) |Z_k| against a flat boundary
            stopped += density[out].sum() * step
            density = np.where(out, 0.0, density)
        return stopped

    low, high = 1.5, 3.0
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if crossing(mid) > alpha else (low, mid)
    return high * np.sqrt(looks / np.arange(1, looks + 1))
