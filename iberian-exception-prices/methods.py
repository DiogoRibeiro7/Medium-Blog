"""Difference in differences, synthetic control and synthetic difference in differences, written out in numpy.

The three estimators are read here as three ways of weighting the same panel of log prices:

- difference in differences gives every control unit and every pre-period month the same weight and lets the treated
  unit sit at a different level (an intercept);
- synthetic control chooses non-negative unit weights that sum to one so that the weighted controls follow the treated
  unit before the policy (here on outcomes demeaned over the pre-period, so an intercept is allowed as well);
- synthetic difference in differences (Arkhangelsky et al., 2021) chooses unit weights with a ridge penalty and also
  time weights over the pre-period months, then takes a weighted difference in differences.

Panels are DataFrames with periods (here months) as the index and units as columns. Every optimisation is
deterministic. The code is the one of the carbon-pricing-power-emissions companion, without its regression part.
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
    pre: list
    post: list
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

    def rmspe(self, periods: list) -> float:
        return float(np.sqrt((self.gap[periods] ** 2).mean()))

    @property
    def ratio(self) -> float:
        """Post-period RMSPE over pre-period RMSPE (Abadie, Diamond and Hainmueller, 2010)."""
        return self.rmspe(self.post) / self.rmspe(self.pre)


def did(y1: pd.Series, donors: pd.DataFrame, pre: list, post: list) -> Fit:
    """Difference in differences: equal donor weights plus the pre-period difference in levels."""
    w = pd.Series(1.0 / donors.shape[1], index=donors.columns)
    base = donors @ w
    shift = float((y1[pre] - base[pre]).mean())
    return Fit("DiD", y1, base + shift, w, pre, post)


def synth(y1: pd.Series, donors: pd.DataFrame, pre: list, post: list) -> Fit:
    """Synthetic control on outcomes with a free intercept (demeaned over the pre-period)."""
    w, c = simplex_ls(donors.loc[pre].to_numpy(), y1[pre].to_numpy(), intercept=True)
    w = pd.Series(w, index=donors.columns)
    return Fit("SC", y1, donors @ w + c, w, pre, post)


def sdid(y1: pd.Series, donors: pd.DataFrame, pre: list, post: list, n_treated: int = 1) -> Fit:
    """Synthetic difference in differences (Arkhangelsky, Athey, Hirshberg, Imbens and Wager, 2021).

    Unit weights: simplex least squares with an intercept and a ridge penalty zeta^2 T_pre, where
    zeta = (N_tr T_post)^(1/4) sigma and sigma is the standard deviation of the donors' first differences before the
    policy. Time weights: simplex least squares of each donor's post-period mean on its pre-period values, with an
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


def placebos(panel: pd.DataFrame, treated: str, pre: list, post: list, method: str = "SC") -> pd.DataFrame:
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


def leave_one_out(y1: pd.Series, donors: pd.DataFrame, pre: list, post: list, weights: pd.Series) -> pd.Series:
    """Synthetic control effect after dropping, one at a time, each donor with positive weight."""
    out = {}
    for d in weights[weights > 1e-3].index:
        out[d] = synth(y1, donors.drop(columns=d), pre, post).effect
    return pd.Series(out)


def sig(x: float, digits: int = 3) -> str:
    """Round to significant digits for the printed output (stable across machines)."""
    if x == 0 or not np.isfinite(x):
        return f"{x:g}"
    return f"{float(f'{x:.{digits}g}'):g}"


def pct(log_points: float) -> float:
    """Log-point effect as a percentage change."""
    return 100.0 * (np.exp(log_points) - 1.0)
