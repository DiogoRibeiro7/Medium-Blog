"""Inference for a two-way fixed-effects regression on a balanced country-year panel, by five methods.

The model is y_ct = a_c + g_t + b * D_ct + e_ct, with c a country (the cluster) and t a year. On a balanced
panel the fixed effects are removed exactly by two-way demeaning (Frisch-Waugh-Lovell), so every method below
works on the demeaned matrices Y~ and D~ (countries in rows, years in columns) and a single coefficient b.

Methods, each returning a two-sided p-value for H0: b = 0:

* conventional: the homoskedastic OLS standard error, t with N - G - T degrees of freedom;
* cr1: the cluster-robust (CR1) standard error by country, t with G - 1 degrees of freedom;
* wcr: the restricted wild cluster bootstrap (the null imposed), Webb six-point weights, symmetric p-value;
* wcu: the unrestricted wild cluster bootstrap, same weights;
* ri: randomization inference, reassigning the treatment rows to other countries.

References: Cameron, Gelbach and Miller (2008); MacKinnon and Webb (2017, 2018); Webb (2023).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def demean2(z: np.ndarray) -> np.ndarray:
    """Two-way demeaning of a G x T matrix (or a stack B x G x T): remove country and year means."""
    return z - z.mean(axis=-1, keepdims=True) - z.mean(axis=-2, keepdims=True) + z.mean(axis=(-2, -1), keepdims=True)


@dataclass
class Fit:
    b: float
    t_cr1: float
    se_cr1: float
    se_conv: float
    p_conv: float
    p_cr1: float
    G: int
    T: int


def cr1_factor(G: int, T: int) -> float:
    """Small-sample factor of CR1: G/(G-1) times (N-1)/(N-K), counting b and the year effects in K (the country
    effects are nested in the clusters and are not counted, as reghdfe does)."""
    N, K = G * T, 1 + (T - 1)
    return G / (G - 1) * (N - 1) / (N - K)


def fit(Yt: np.ndarray, Dt: np.ndarray) -> Fit:
    """The coefficient and its conventional and CR1 inference, from demeaned matrices."""
    G, T = Yt.shape
    S = float((Dt * Dt).sum())
    b = float((Dt * Yt).sum() / S)
    e = Yt - b * Dt
    scores = (Dt * e).sum(axis=1)
    se_cr1 = math.sqrt(cr1_factor(G, T) * float((scores**2).sum()) / S**2)
    df_conv = G * T - G - T
    se_conv = math.sqrt(float((e * e).sum()) / df_conv / S)
    t_cr1 = b / se_cr1
    return Fit(
        b=b,
        t_cr1=t_cr1,
        se_cr1=se_cr1,
        se_conv=se_conv,
        p_conv=float(2 * stats.t.sf(abs(b / se_conv), df_conv)),
        p_cr1=float(2 * stats.t.sf(abs(t_cr1), G - 1)),
        G=G,
        T=T,
    )


def wild_t(Yt: np.ndarray, Dt: np.ndarray, V: np.ndarray, restricted: bool) -> np.ndarray:
    """Bootstrap t statistics for B rows of cluster weights V (B x G).

    Restricted (WCR): y* = M(Y~ * v), residuals of the null model (here Y~ itself, since the null model is the
    fixed effects alone). Unrestricted (WCU): y* = b D~ + M(e * v) with the unrestricted residuals e, and the
    statistic is centred at b. Everything reduces to G x G cross-products, so no B x G x T array is built.
    """
    G, T = Yt.shape
    S = float((Dt * Dt).sum())
    d = (Dt * Dt).sum(axis=1)
    b = float((Dt * Yt).sum() / S)
    U = Yt if restricted else Yt - b * Dt
    a = (Dt * U).sum(axis=1)  # a_g = sum_t D~_gt U_gt
    C = Dt @ U.T  # C_gh = sum_t D~_gt U_ht, for the year means of the bootstrap sample
    delta = (V * a).sum(axis=1) / S  # b* (restricted) or b* - b (unrestricted)
    scores = V * a - (V @ C.T) / G - delta[:, None] * d
    se = np.sqrt(cr1_factor(G, T) * (scores**2).sum(axis=1) / S**2)
    return delta / se


def p_wild(Yt: np.ndarray, Dt: np.ndarray, t_obs: float, rng: np.random.Generator, B: int, restricted: bool) -> float:
    """Symmetric bootstrap p-value: the share of |t*| at least |t|."""
    V = rng.choice(WEBB, size=(B, Yt.shape[0]))
    tb = wild_t(Yt, Dt, V, restricted)
    return float((np.abs(tb) >= abs(t_obs) - 1e-12).mean())


def ri_t(Yt: np.ndarray, Dt: np.ndarray, perms: np.ndarray) -> np.ndarray:
    """CR1 t statistics when the rows of D~ are reassigned to countries by each permutation (rows of perms).

    Two-way demeaning commutes with permuting rows, so the permuted D~ is D~[perm]. With P_ij = sum_t D~_it Y~_jt,
    the score of country g is P[perm(g), g] - b d[perm(g)].
    """
    G, T = Yt.shape
    S = float((Dt * Dt).sum())
    d = (Dt * Dt).sum(axis=1)
    P = Dt @ Yt.T
    cols = np.arange(G)
    A = P[perms, cols]  # (n_perm, G): a_g under each permutation
    b = A.sum(axis=1) / S
    scores = A - b[:, None] * d[perms]
    se = np.sqrt(cr1_factor(G, T) * (scores**2).sum(axis=1) / S**2)
    return b / se


def ri_permutations(G: int, treated: np.ndarray, rng: np.random.Generator, n: int, exact_limit: int = 5000):
    """Permutations that move the treated rows to other countries. With few treated countries every distinct
    assignment is enumerated (ordered placements of the treated rows); otherwise n random permutations."""
    k = len(treated)
    count = math.perm(G, k)
    if count <= exact_limit:
        out = []
        untreated = [g for g in range(G) if g not in set(treated.tolist())]
        for places in itertools.permutations(range(G), k):
            perm = np.empty(G, dtype=int)
            # country `places[j]` receives the row of treated[j]; the other countries receive untreated rows
            perm[list(places)] = treated
            rest = [g for g in range(G) if g not in places]
            perm[rest] = untreated
            out.append(perm)
        return np.array(out), True
    return np.array([rng.permutation(G) for _ in range(n)]), False


def p_ri(Yt: np.ndarray, Dt: np.ndarray, t_obs: float, treated: np.ndarray, rng: np.random.Generator, n: int) -> float:
    perms, _ = ri_permutations(Yt.shape[0], treated, rng, n)
    tp = ri_t(Yt, Dt, perms)
    return float((np.abs(tp) >= abs(t_obs) - 1e-12).mean())


def all_pvalues(Y: np.ndarray, D: np.ndarray, rng: np.random.Generator, B: int = 999, n_ri: int = 999) -> dict:
    """Every method's p-value for one panel (Y and D are G x T, not demeaned)."""
    Yt, Dt = demean2(Y), demean2(D)
    f = fit(Yt, Dt)
    treated = np.flatnonzero(D.any(axis=1))
    return {
        "b": f.b,
        "se_cr1": f.se_cr1,
        "se_conv": f.se_conv,
        "t": f.t_cr1,
        "conventional": f.p_conv,
        "cr1": f.p_cr1,
        "wcr": p_wild(Yt, Dt, f.t_cr1, rng, B, restricted=True),
        "wcu": p_wild(Yt, Dt, f.t_cr1, rng, B, restricted=False),
        "ri": p_ri(Yt, Dt, f.t_cr1, treated, rng, n_ri),
    }
