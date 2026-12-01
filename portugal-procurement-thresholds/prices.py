"""What competition does to the price: contract price over the buyer's base price, by number of bidders.

Every procedure records a base price, the most the buyer will pay, set before bids arrive. The ratio of the
contract price to the base price is the discount competition obtained. Comparing that ratio across numbers
of bidders, for the same buyer and the same kind of purchase in the same year, isolates what an extra
bidder is worth. The model is

    log(price / base) = sum over k of beta_k [bidders = k] + buyer effect + (CPV division x year) effect + e

estimated by absorbing both sets of fixed effects (alternating projections) and OLS on the bidder dummies,
with standard errors clustered by buyer. ``beta_1`` is the reference, so exp(beta_k) - 1 is the price gap of
a contract with *k* bidders relative to one with a single bidder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def demean(values: np.ndarray, groups: list[np.ndarray], tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Remove several sets of fixed effects from each column of ``values`` by alternating projections."""
    v = np.array(values, dtype=float, copy=True)
    if v.ndim == 1:
        v = v[:, None]
    codes = [pd.factorize(g)[0] for g in groups]
    sizes = [np.bincount(c) for c in codes]
    for _ in range(max_iter):
        before = v.copy()
        for c, n in zip(codes, sizes, strict=True):
            for j in range(v.shape[1]):
                v[:, j] -= (np.bincount(c, weights=v[:, j]) / n)[c]
        if np.max(np.abs(v - before)) < tol:
            break
    return v


@dataclass
class FitResult:
    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    n: int
    clusters: int


def fit(df: pd.DataFrame, y: str, dummies: list[str], fe: list[str], cluster: str) -> FitResult:
    """OLS of ``y`` on ``dummies`` after absorbing the fixed effects ``fe``; cluster-robust errors.

    Singleton groups (one observation in some fixed effect) are dropped first, iteratively.
    """
    cols = list(dict.fromkeys([y, *dummies, *fe, cluster]))
    d = df[cols].dropna().copy()
    while True:
        keep = np.ones(len(d), dtype=bool)
        for f in fe:
            keep &= d.groupby(f)[f].transform("size").to_numpy() > 1
        if keep.all():
            break
        d = d.loc[keep]
    groups = [d[f].to_numpy() for f in fe]
    M = demean(d[[y, *dummies]].to_numpy(dtype=float), groups)
    Y, X = M[:, 0], M[:, 1:]
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    e = Y - X @ beta
    cl = pd.factorize(d[cluster].to_numpy())[0]
    G = cl.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, cl, X * e[:, None])
    k_fe = sum(len(np.unique(g)) for g in groups)
    n = len(d)
    adj = (G / (G - 1)) * ((n - 1) / max(n - X.shape[1] - k_fe, 1))
    V = adj * XtX_inv @ (S.T @ S) @ XtX_inv
    return FitResult(list(dummies), beta, np.sqrt(np.diag(V)), n, int(G))


def bidder_dummies(bidders: pd.Series, top: int = 5) -> pd.DataFrame:
    """Dummies for 2, 3, ..., top-1 and top-or-more bidders; one bidder is the reference."""
    b = bidders.clip(upper=top)
    out = {}
    for k in range(2, top + 1):
        name = f"b{k}plus" if k == top else f"b{k}"
        out[name] = (b == k).astype(float)
    return pd.DataFrame(out, index=bidders.index)


def gap_vs_single(res: FitResult) -> dict[str, tuple[float, float]]:
    """Price gap of each bidder count relative to a single bidder, in percent, with a 95% interval half-width
    from the delta method."""
    out = {}
    for name, b, s in zip(res.names, res.coef, res.se, strict=True):
        g = np.expm1(b)
        out[name] = (100 * g, 100 * 1.96 * s * np.exp(b))
    return out
