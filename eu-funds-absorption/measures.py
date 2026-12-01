"""Pure functions: relative positions, persistence, and the regression tools.

Nothing here reads data, so every function is tested on hand-built inputs (tests/test_methods.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def relative(s: pd.Series) -> pd.Series:
    """Each country's value minus the unweighted mean of all countries (the "EU" aggregate column excluded)."""
    s = s.drop("EU", errors="ignore").dropna()
    return s - s.mean()


def between_share(frame: pd.DataFrame, value: str, group: str) -> float:
    """Share of the total variance of ``value`` that lies between groups (here: between countries), from a one-way
    decomposition. One means every country keeps its position in every period, zero means none does."""
    d = frame.dropna(subset=[value])
    total = ((d[value] - d[value].mean()) ** 2).sum()
    means = d.groupby(group)[value].transform("mean")
    return float(((means - d[value].mean()) ** 2).sum() / total)


def standardise(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


# OLS with clustered errors -------------------------------------------------------------------------------------------
def design(frame: pd.DataFrame, xs: list[str], fe: list[str]) -> np.ndarray:
    """Regressors ``xs`` plus one dummy per level of each fixed effect (the first level of each dropped) and a constant."""
    cols = [np.ones(len(frame))] + [frame[x].to_numpy(float) for x in xs]
    for f in fe:
        d = pd.get_dummies(frame[f], drop_first=True, dtype=float)
        cols += [d[c].to_numpy() for c in d.columns]
    return np.column_stack(cols)


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust (CR1) standard errors, small-sample corrected as in Stata."""
    y = np.asarray(y, float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    labels = np.unique(clusters)
    meat = np.zeros((k, k))
    for g in labels:
        idx = clusters == g
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    G = len(labels)
    c = G / (G - 1) * (n - 1) / (n - k)
    v = c * xtx_inv @ meat @ xtx_inv
    return b, np.sqrt(np.clip(np.diag(v), 0, None))


def wild_cluster_p(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, col: int, draws: int = 9999, seed: int = 20211231) -> float:
    """Two-sided p-value for coefficient ``col`` from a wild cluster bootstrap (Rademacher weights, null imposed),
    comparing clustered t-statistics. With 27 clusters the sandwich formula alone is too optimistic."""
    b, se = ols_cluster(y, X, clusters)
    t_obs = b[col] / se[col]
    Xr = np.delete(X, col, axis=1)
    br = np.linalg.pinv(Xr.T @ Xr) @ Xr.T @ y
    fitted = Xr @ br
    resid = y - fitted
    labels, pos = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(draws):
        w = rng.choice([-1.0, 1.0], size=len(labels))[pos]
        bb, sb = ols_cluster(fitted + resid * w, X, clusters)
        exceed += abs(bb[col] / sb[col]) >= abs(t_obs) - 1e-12
    return (exceed + 1) / (draws + 1)


def leave_one_cluster_out(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, col: int) -> pd.Series:
    """Coefficient ``col`` re-estimated once without each cluster (dummy columns that become empty are dropped)."""
    out = {}
    for g in np.unique(clusters):
        keep = clusters != g
        Xk = X[keep]
        nonzero = np.abs(Xk).sum(axis=0) > 0
        idx = int(np.sum(nonzero[:col]))
        out[g] = np.linalg.lstsq(Xk[:, nonzero], y[keep], rcond=None)[0][idx]
    return pd.Series(out)


# Cross-section tools -------------------------------------------------------------------------------------------------
def ols_hc3(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC3 heteroskedasticity-robust standard errors."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    cov = xtx_inv @ (X.T * (e / (1 - h)) ** 2) @ X @ xtx_inv
    return b, np.sqrt(np.diag(cov))


def permutation_p(y: np.ndarray, X: np.ndarray, col: int, draws: int = 20000, seed: int = 20210219) -> float:
    """Two-sided p-value for coefficient ``col`` by the Freedman-Lane method: fit the model without that column,
    reshuffle its residuals, add them back to its fitted values and refit the full model. Unlike reshuffling the column
    itself, this keeps the correlation between the regressors, which matters when they are as correlated as plan size
    and government effectiveness are here."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    b_obs = np.linalg.lstsq(X, y, rcond=None)[0][col]
    Xr = np.delete(X, col, axis=1)
    fitted = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    resid = y - fitted
    pinv = np.linalg.pinv(X)
    more = 0
    for _ in range(draws):
        b = pinv @ (fitted + rng.permutation(resid))
        more += abs(b[col]) >= abs(b_obs) - 1e-12
    return (more + 1) / (draws + 1)


def reliability(estimates: pd.Series, std_errors: pd.Series) -> float:
    """Share of the cross-country variance of a noisy measure that is signal: 1 - mean(se^2) / var(estimate). A value
    below one attenuates regression coefficients toward zero by that factor."""
    return float(1 - (std_errors**2).mean() / estimates.var())
