"""Two ways to make one counting process: contagion and heterogeneity.

A paper whose citation rate grows with the citations it already has (rate (k + a) / (b + t), a pure
"rich-get-richer" birth process) and a paper with a fixed but unknown rate drawn from a Gamma(a, b)
distribution (a mixed Poisson, "fit-get-richer" with no attachment at all) produce the same probability
law for the whole count path. This is the Polya-Lundberg process. The script simulates both, compares
the distribution of counts at one time and the mean number of later events given the count, against the
closed forms, and prints the numbers quoted in the article.

Usage:
    python polya_lundberg.py > polya_lundberg.txt
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261207
SHAPE, RATE = 1.0, 1.0  # Gamma(shape a, rate b) for the rate; a is the initial attractiveness of the birth process
T1, T2 = 5.0, 10.0
N = 200_000
K_MAX = 12


def mixed_poisson(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Counts at T1 and T2 of Poisson processes whose rates are drawn once from Gamma(SHAPE, RATE)."""
    lam = rng.gamma(SHAPE, 1.0 / RATE, size=n)
    n1 = rng.poisson(lam * T1)
    n2 = n1 + rng.poisson(lam * (T2 - T1))
    return n1, n2


def birth_process(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Counts at T1 and T2 of the pure birth process with rate (k + SHAPE) / (RATE + t), simulated exactly.

    With k events at time t, the integrated rate to time u is (k + a) log((b + u) / (b + t)), so the next
    event comes at (b + t) exp(E / (k + a)) - b with E standard exponential.
    """
    t = np.zeros(n)
    k = np.zeros(n, dtype=np.int64)
    n1 = np.full(n, -1, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    while active.any():
        idx = np.flatnonzero(active)
        e = rng.exponential(size=len(idx))
        nxt = (RATE + t[idx]) * np.exp(e / (k[idx] + SHAPE)) - RATE
        crossed1 = (nxt > T1) & (n1[idx] < 0)
        n1[idx[crossed1]] = k[idx[crossed1]]
        done = nxt > T2
        k[idx[~done]] += 1
        t[idx[~done]] = nxt[~done]
        active[idx[done]] = False
    n2 = k
    return n1, n2


def negbin_pmf(k: int, t: float) -> float:
    """P(N(t) = k) for the Gamma(SHAPE, RATE) mixed Poisson: negative binomial."""
    p = RATE / (RATE + t)
    return math.exp(
        math.lgamma(SHAPE + k) - math.lgamma(SHAPE) - math.lgamma(k + 1) + SHAPE * math.log(p) + k * math.log1p(-p)
    )


def summarise(n1: np.ndarray, n2: np.ndarray) -> dict:
    pmf = [float(np.mean(n1 == k)) for k in range(K_MAX + 1)]
    inc = []
    for k in range(K_MAX + 1):
        sel = n1 == k
        inc.append(float(np.mean(n2[sel] - n1[sel])) if sel.sum() >= 200 else float("nan"))
    return {"pmf": pmf, "increment": inc, "mean_n1": float(n1.mean()), "var_n1": float(n1.var())}


def main() -> None:
    rng = np.random.default_rng(SEED)
    heterogeneity = summarise(*mixed_poisson(N, rng))
    contagion = summarise(*birth_process(N, rng))
    theory_pmf = [negbin_pmf(k, T1) for k in range(K_MAX + 1)]
    theory_inc = [(SHAPE + k) * (T2 - T1) / (RATE + T1) for k in range(K_MAX + 1)]
    out = {
        "shape": SHAPE,
        "rate": RATE,
        "t1": T1,
        "t2": T2,
        "n": N,
        "heterogeneity": heterogeneity,
        "contagion": contagion,
        "theory_pmf": theory_pmf,
        "theory_increment": theory_inc,
    }
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "polya_lundberg.json").write_text(json.dumps(out))
    print(f"seed {SEED}; {N} paths per process; rate Gamma(shape {SHAPE:g}, rate {RATE:g}); T1 {T1:g}, T2 {T2:g}")
    print("heterogeneity: fixed rate per path drawn from the gamma; contagion: rate (k + a) / (b + t)")
    print(
        f"mean and variance of N(T1): heterogeneity {heterogeneity['mean_n1']:.3f}, {heterogeneity['var_n1']:.3f}; "
        f"contagion {contagion['mean_n1']:.3f}, {contagion['var_n1']:.3f}; "
        f"theory {SHAPE * T1 / RATE:.3f}, {SHAPE * T1 / RATE * (1 + T1 / RATE):.3f}"
    )
    print(
        f"{'k':>3} {'P(N(T1)=k) het':>16} {'contagion':>10} {'theory':>8} "
        f"{'E[N(T2)-N(T1) | k] het':>24} {'contagion':>10} {'theory':>8}"
    )
    for k in range(K_MAX + 1):
        print(
            f"{k:3d} {heterogeneity['pmf'][k]:16.4f} {contagion['pmf'][k]:10.4f} {theory_pmf[k]:8.4f} "
            f"{heterogeneity['increment'][k]:24.3f} {contagion['increment'][k]:10.3f} {theory_inc[k]:8.3f}"
        )


if __name__ == "__main__":
    main()
