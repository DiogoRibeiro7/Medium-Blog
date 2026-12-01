"""Pure functions: changes, the price-quantity split of the wage bill, the debt arithmetic, and the regression tools.

Nothing here reads data, so every function is tested on small hand-built inputs (tests/test_methods.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_change(s: pd.Series, a: int, b: int) -> float:
    """100 x ln(s[b] / s[a]): log points, close to a percentage change when small and additive across factors."""
    return float(100 * np.log(s.loc[b] / s.loc[a]))


def pct_change(s: pd.Series, a: int, b: int) -> float:
    return float(100 * (s.loc[b] / s.loc[a] - 1))


def trough(s: pd.Series, a: int, b: int) -> tuple[int, float]:
    """Year and value of the minimum of s over a..b (inclusive)."""
    w = s.loc[a:b].dropna()
    return int(w.idxmin()), float(w.min())


def peak(s: pd.Series, a: int, b: int) -> tuple[int, float]:
    w = s.loc[a:b].dropna()
    return int(w.idxmax()), float(w.max())


def first_year_at_or_above(s: pd.Series, level: float, start: int) -> int | None:
    """First year from ``start`` on in which s returns to ``level`` (None if it never does in the data)."""
    w = s.loc[start:].dropna()
    hit = w[w >= level]
    return int(hit.index[0]) if len(hit) else None


def wage_bill_split(pay_real: pd.Series, employees: pd.Series, a: int, b: int) -> dict[str, float]:
    """Split the change in the real wage bill (real pay per employee x employees) into its two factors, log points.

    The price part is what each employee kept, the quantity part is how many kept a job. The two add up exactly.
    """
    pay = log_change(pay_real, a, b)
    jobs = log_change(employees, a, b)
    return {"pay": pay, "jobs": jobs, "total": pay + jobs, "jobs_share": jobs / (pay + jobs) if pay + jobs else float("nan")}


def debt_decomposition(debt: pd.Series, primary: pd.Series, interest: pd.Series, gdp_real: pd.Series, gdp_nom: pd.Series,
                       start: int, end: int) -> pd.DataFrame:  # fmt: skip
    """Year-by-year change in the debt ratio (points of GDP) from ``start`` to ``end``, split into five parts.

    With d the debt ratio, g nominal growth, gamma real growth and pi = (1+g)/(1+gamma) - 1 the deflator:

        d_t - d_{t-1} = -pb_t + interest_t - gamma/(1+gamma) d_{t-1} - pi/(1+g) d_{t-1} + sfa_t

    ``interest`` is interest paid in year t as % of that year's GDP, which equals i d_{t-1}/(1+g) for an implicit
    rate i. The stock-flow adjustment is the residual (bank rescues, asset sales, restructuring, valuation).
    """
    rows = []
    for t in range(start + 1, end + 1):
        d0 = debt.loc[t - 1]
        g = gdp_nom.loc[t] / gdp_nom.loc[t - 1] - 1
        gamma = gdp_real.loc[t] / gdp_real.loc[t - 1] - 1
        pi = (1 + g) / (1 + gamma) - 1
        change = debt.loc[t] - d0
        parts = {
            "primary_deficit": -primary.loc[t],
            "interest": interest.loc[t],
            "real_growth": -gamma / (1 + gamma) * d0,
            "inflation": -pi / (1 + g) * d0,
        }
        parts["stock_flow"] = change - sum(parts.values())
        rows.append({"year": t, "change": change, **parts})
    return pd.DataFrame(rows).set_index("year")


# Regression tools ----------------------------------------------------------------------------------------------------
def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC3 heteroskedasticity-robust standard errors (MacKinnon and White)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    w = (e / (1 - h)) ** 2
    cov = xtx_inv @ (X.T * w) @ X @ xtx_inv
    return b, np.sqrt(np.diag(cov))


def permutation_pvalue(y: np.ndarray, X: np.ndarray, col: int, draws: int = 20000, seed: int = 20081015) -> float:
    """Two-sided p-value for coefficient ``col`` from reshuffling that column across observations.

    Under the null that the column (here, having no currency of one's own) is unrelated to the outcome once the
    other regressors are held fixed, any assignment of the same labels is equally likely.
    """
    rng = np.random.default_rng(seed)
    b_obs = ols(y, X)[0][col]
    Xp = np.array(X, float)
    more = 0
    for _ in range(draws):
        Xp[:, col] = rng.permutation(X[:, col])
        b = np.linalg.lstsq(Xp, y, rcond=None)[0][col]
        more += abs(b) >= abs(b_obs) - 1e-12
    return (more + 1) / (draws + 1)


def leave_one_out(y: np.ndarray, X: np.ndarray, col: int) -> np.ndarray:
    """Coefficient ``col`` re-estimated once without each observation."""
    n = len(y)
    out = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        out[i] = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0][col]
    return out
