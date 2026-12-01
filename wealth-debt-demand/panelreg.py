"""Panel regression with country fixed effects, standard errors clustered by country, and a wild cluster bootstrap.

The model is the one of Mian, Sufi and Verner (2017): growth of real GDP over the next *h* years regressed on the
change in debt-to-GDP ratios over the previous *h* years, with a fixed effect for each country (and optionally for
each year). Overlapping windows make the errors serially correlated within a country, so inference clusters by
country. With few clusters the sandwich formula is too optimistic, so a wild cluster bootstrap (Rademacher weights,
null imposed) gives the p-value that is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def demean(frame: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    """Remove group means for each grouping in ``by``, applied in turn (one pass; exact for one-way fixed effects and
    for balanced two-way panels)."""
    out = frame[cols].astype(float).copy()
    for g in by:
        out = out - out.groupby(frame[g]).transform("mean")
    return out


def fit(frame: pd.DataFrame, y: str, xs: list[str], cluster: str = "country", fe: tuple[str, ...] = ("country",)) -> pd.DataFrame:
    """OLS on demeaned data. Returns coefficient, clustered standard error, and the number of observations and clusters."""
    d = frame.dropna(subset=[y, *xs])
    if len(fe) == 2:  # two-way: iterate to convergence for unbalanced panels
        z = d[[y, *xs]].astype(float).copy()
        for _ in range(200):
            prev = z.copy()
            for g in fe:
                z = z - z.groupby(d[g]).transform("mean")
            if np.abs((z - prev).to_numpy()).max() < 1e-10:
                break
    else:
        z = demean(d, [y, *xs], list(fe))
    X = z[xs].to_numpy()
    Y = z[y].to_numpy()
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((len(xs), len(xs)))
    groups = d[cluster].to_numpy()
    for g in np.unique(groups):
        idx = groups == g
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    n_clusters = len(np.unique(groups))
    v = xtx_inv @ meat @ xtx_inv * n_clusters / (n_clusters - 1)
    out = pd.DataFrame({"coef": b, "se": np.sqrt(np.diag(v))}, index=xs)
    out.attrs.update(n=len(d), clusters=n_clusters)
    return out


def wild_cluster_p(frame: pd.DataFrame, y: str, xs: list[str], test: str, cluster: str = "country", fe: tuple[str, ...] = ("country",),
                   draws: int = 1999, seed: int = 20261201) -> float:  # fmt: skip
    """Two-sided p-value for coefficient ``test`` = 0 from a wild cluster bootstrap with Rademacher weights and the
    null imposed (the restricted model drops ``test``). Uses the t-statistic with clustered errors."""
    d = frame.dropna(subset=[y, *xs]).reset_index(drop=True)
    t_obs = fit(d, y, xs, cluster, fe).loc[test]
    t_obs = t_obs["coef"] / t_obs["se"]
    others = [x for x in xs if x != test]
    z = demean(d, [y, *xs], list(fe))
    if others:
        Xr = z[others].to_numpy()
        br, *_ = np.linalg.lstsq(Xr, z[y].to_numpy(), rcond=None)
        fitted = Xr @ br
    else:
        fitted = np.zeros(len(d))
    resid = z[y].to_numpy() - fitted
    rng = np.random.default_rng(seed)
    clusters = d[cluster].to_numpy()
    labels = np.unique(clusters)
    pos = np.searchsorted(labels, clusters)
    exceed = 0
    for _ in range(draws):
        w = rng.choice([-1.0, 1.0], size=len(labels))[pos]
        boot = d.copy()
        boot[y] = d[y].to_numpy() - z[y].to_numpy() + fitted + resid * w  # keep group means, swap the demeaned part
        r = fit(boot, y, xs, cluster, fe).loc[test]
        if abs(r["coef"] / r["se"]) >= abs(t_obs):
            exceed += 1
    return (exceed + 1) / (draws + 1)


def leave_one_out(frame: pd.DataFrame, y: str, xs: list[str], test: str, cluster: str = "country") -> pd.Series:
    """Coefficient on ``test`` dropping each cluster in turn."""
    return pd.Series({g: fit(frame[frame[cluster] != g], y, xs, cluster).loc[test, "coef"] for g in sorted(frame[cluster].unique())})
