"""Difference in differences, synthetic control and synthetic difference in differences, written out in numpy.

The three estimators are read here as three ways of weighting the same panel of log emissions:

- difference in differences gives every control unit and every pre-period year the same weight and lets the treated
  unit sit at a different level (an intercept);
- synthetic control chooses non-negative unit weights that sum to one so that the weighted controls follow the treated
  unit before the policy (here on outcomes demeaned over the pre-period, so an intercept is allowed as well);
- synthetic difference in differences (Arkhangelsky et al., 2021) chooses unit weights with a ridge penalty and also
  time weights over the pre-period years, then takes a weighted difference in differences.

Panels are DataFrames with years as the index and units as columns. Every optimisation is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --------------------------------------------------------------------------------------------------------------------
# Simplex-constrained least squares
# --------------------------------------------------------------------------------------------------------------------


def simplex_ls(a: np.ndarray, b: np.ndarray, ridge: float = 0.0, intercept: bool = False) -> tuple[np.ndarray, float]:
    """Minimise ||c + a w - b||^2 + ridge ||w||^2 over w >= 0, sum(w) = 1 (and a free intercept c if asked).

    The intercept is profiled out by demeaning the rows. Solved with SLSQP from the uniform weights, with the exact
    gradient, so the result does not depend on a random start.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if intercept:
        a_c, b_c = a - a.mean(axis=0), b - b.mean()
    else:
        a_c, b_c = a, b
    k = a.shape[1]

    def f(w):
        r = a_c @ w - b_c
        return r @ r + ridge * (w @ w)

    def g(w):
        return 2 * a_c.T @ (a_c @ w - b_c) + 2 * ridge * w

    res = minimize(
        f,
        np.full(k, 1.0 / k),
        jac=g,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}],
        options={"maxiter": 2000, "ftol": 1e-14},
    )
    w = np.clip(res.x, 0.0, None)
    w = w / w.sum()
    c = float(b.mean() - (a @ w).mean()) if intercept else 0.0
    return w, c


# --------------------------------------------------------------------------------------------------------------------
# One treated unit against a donor panel: DiD, SC and SDID as weightings
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Fit:
    """A counterfactual path for one treated unit."""

    method: str
    treated: pd.Series  # observed outcome
    synthetic: pd.Series  # counterfactual outcome, same index
    weights: pd.Series  # unit weights over donors
    pre: list[int]
    post: list[int]
    time_weights: pd.Series | None = None

    @property
    def gap(self) -> pd.Series:
        return self.treated - self.synthetic

    @property
    def effect(self) -> float:
        """Average post-period gap (log points)."""
        if self.time_weights is not None:  # SDID: weighted pre-period baseline
            g = self.gap
            return float(g[self.post].mean() - (self.time_weights * g[self.pre]).sum())
        return float(self.gap[self.post].mean())

    def rmspe(self, years: list[int]) -> float:
        return float(np.sqrt((self.gap[years] ** 2).mean()))

    @property
    def ratio(self) -> float:
        """Post-period RMSPE over pre-period RMSPE (Abadie, Diamond and Hainmueller, 2010)."""
        return self.rmspe(self.post) / self.rmspe(self.pre)


def did(y1: pd.Series, donors: pd.DataFrame, pre: list[int], post: list[int]) -> Fit:
    """Difference in differences: equal donor weights plus the pre-period difference in levels."""
    w = pd.Series(1.0 / donors.shape[1], index=donors.columns)
    base = donors @ w
    shift = float((y1[pre] - base[pre]).mean())
    return Fit("DiD", y1, base + shift, w, pre, post)


def synth(y1: pd.Series, donors: pd.DataFrame, pre: list[int], post: list[int]) -> Fit:
    """Synthetic control on outcomes with a free intercept (demeaned over the pre-period)."""
    w, c = simplex_ls(donors.loc[pre].to_numpy(), y1[pre].to_numpy(), intercept=True)
    w = pd.Series(w, index=donors.columns)
    return Fit("SC", y1, donors @ w + c, w, pre, post)


def sdid(y1: pd.Series, donors: pd.DataFrame, pre: list[int], post: list[int], n_treated: int = 1) -> Fit:
    """Synthetic difference in differences (Arkhangelsky, Athey, Hirshberg, Imbens and Wager, 2021).

    Unit weights: simplex least squares with an intercept and a ridge penalty zeta^2 T_pre, where
    zeta = (N_tr T_post)^(1/4) sigma and sigma is the standard deviation of the donors' first differences before the
    policy. Time weights: simplex least squares of each donor's post-period mean on its pre-period years, with an
    intercept and a tiny ridge.
    """
    y0_pre = donors.loc[pre]
    sigma = float(np.std(np.diff(y0_pre.to_numpy(), axis=0), ddof=1))
    zeta = (n_treated * len(post)) ** 0.25 * sigma
    w, c = simplex_ls(y0_pre.to_numpy(), y1[pre].to_numpy(), ridge=zeta**2 * len(pre), intercept=True)
    lam, _ = simplex_ls(
        y0_pre.T.to_numpy(), donors.loc[post].mean().to_numpy(), ridge=(1e-6 * sigma) ** 2 * donors.shape[1], intercept=True
    )
    w = pd.Series(w, index=donors.columns)
    lam = pd.Series(lam, index=pre)
    return Fit("SDID", y1, donors @ w + c, w, pre, post, time_weights=lam)


ESTIMATORS = {"DiD": did, "SC": synth, "SDID": sdid}


def placebos(panel: pd.DataFrame, treated: str, pre: list[int], post: list[int], method: str = "SC") -> pd.DataFrame:
    """Refit with each donor in turn as the treated unit and the other donors as its pool (in-space placebos)."""
    donors = [c for c in panel.columns if c != treated]
    rows = []
    for unit in [treated, *donors]:
        pool = [d for d in donors if d != unit]
        f = ESTIMATORS[method](panel[unit], panel[pool], pre, post)
        rows.append(
            {
                "unit": unit,
                "effect": f.effect,
                "pre_rmspe": f.rmspe(pre),
                "post_rmspe": f.rmspe(post),
                "ratio": f.ratio,
                "gap": f.gap,
            }
        )
    return pd.DataFrame(rows).set_index("unit")


def placebo_p(table: pd.DataFrame, treated: str, column: str = "ratio", absolute: bool = False) -> float:
    """Share of units (the treated one included) whose statistic is at least the treated unit's."""
    s = table[column].abs() if absolute else table[column]
    return float((s >= s[treated] - 1e-12).mean())


def leave_one_out(y1: pd.Series, donors: pd.DataFrame, pre: list[int], post: list[int], weights: pd.Series) -> pd.Series:
    """Synthetic control effect after dropping, one at a time, each donor with positive weight."""
    out = {}
    for d in weights[weights > 1e-3].index:
        out[d] = synth(y1, donors.drop(columns=d), pre, post).effect
    return pd.Series(out)


# --------------------------------------------------------------------------------------------------------------------
# Two-way fixed effects on a long panel
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Regression:
    coef: pd.Series
    se: pd.Series
    n: int
    clusters: int


def twfe(
    df: pd.DataFrame, y: str, regressors: list[str], unit: str = "unit", time: str = "year", weight: str | None = None
) -> Regression:
    """OLS of y on regressors with unit and year fixed effects, standard errors clustered by unit (CR1)."""
    d = df.dropna(subset=[y, *regressors]).reset_index(drop=True)
    units = pd.Categorical(d[unit])
    years = pd.Categorical(d[time])
    x = np.column_stack(
        [
            d[regressors].to_numpy(float),
            np.eye(len(units.categories))[units.codes],
            np.eye(len(years.categories))[years.codes][:, 1:],
        ]
    )
    yy = d[y].to_numpy(float)
    sw = np.sqrt(d[weight].to_numpy(float)) if weight else np.ones(len(d))
    xw, yw = x * sw[:, None], yy * sw
    xtx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtx_inv @ xw.T @ yw
    resid = yw - xw @ beta
    meat = np.zeros_like(xtx_inv)
    for g in range(len(units.categories)):
        idx = units.codes == g
        s = xw[idx].T @ resid[idx]
        meat += np.outer(s, s)
    n, k, g_n = len(d), x.shape[1], len(units.categories)
    adj = g_n / (g_n - 1) * (n - 1) / (n - k)
    vcov = adj * xtx_inv @ meat @ xtx_inv
    p = len(regressors)
    return Regression(pd.Series(beta[:p], index=regressors), pd.Series(np.sqrt(np.diag(vcov)[:p]), index=regressors), n, g_n)


def event_dummies(df: pd.DataFrame, start: int, treated: str, lo: int, hi: int, ref: int = -1) -> tuple[pd.DataFrame, list[str]]:
    """Add event-time dummies for treated units, binned at lo and hi, leaving out ref."""
    d = df.copy()
    k = (d["year"] - start).clip(lo, hi)
    names = []
    for e in range(lo, hi + 1):
        if e == ref:
            continue
        name = f"e{e:+d}"
        d[name] = ((k == e) & d[treated]).astype(float)
        names.append(name)
    return d, names


def permutation_twfe(
    df: pd.DataFrame, y: str, treated_units: list[str], pool: list[str], start: int, draws: int, seed: int
) -> np.ndarray:
    """TWFE coefficients when the treatment is given to random sets of donor states of the same size, from start."""
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    base = df[df["unit"].isin(pool)].copy()
    for i in range(draws):
        fake = set(rng.choice(pool, size=len(treated_units), replace=False))
        base["d"] = (base["unit"].isin(fake) & (base["year"] >= start)).astype(float)
        out[i] = twfe(base, y, ["d"]).coef["d"]
    return out


def sig(x: float, digits: int = 3) -> str:
    """Round to significant digits for the printed output (stable across machines)."""
    if x == 0 or not np.isfinite(x):
        return f"{x:g}"
    return f"{float(f'{x:.{digits}g}'):g}"


def pct(log_points: float) -> float:
    """Log-point effect as a percentage change."""
    return 100.0 * (np.exp(log_points) - 1.0)
