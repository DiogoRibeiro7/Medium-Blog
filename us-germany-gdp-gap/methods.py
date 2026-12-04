"""Estimators and accounting used by analysis.py. Pure functions on numpy arrays and pandas objects.

* ``ratio_decomposition``: exact split of the change in log(US GDP / German GDP in dollars) into real GDP
  per head, population, GDP deflators and the exchange rate.
* ``ols_hac``: least squares with Newey-West (Bartlett) standard errors.
* ``partial_out``: Frisch-Waugh residuals, for added-variable plots.
* ``saving_counterfactual``: consumption the household sector would not have done had its saving rate
  stayed at a base-year value, as a share of GDP.
* ``valuation_level_effect``: consumption level implied by an elasticity to a valuation ratio, as a
  share of GDP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COMPONENTS = ("real_per_head", "population", "prices", "exchange_rate")


def ratio_decomposition(m: pd.DataFrame, t0: int, t1: int) -> dict[str, float]:
    """Split log(R[t1] / R[t0]), R = US nominal GDP / (German nominal GDP x USD per German currency unit).

    R = (y_us N_us P_us) / (y_de N_de P_de e), with y real GDP per head at national constant prices, N
    population, P the GDP deflator and e dollars per unit of German currency. The change in log R is the
    sum of the four differences below; the identity is exact because nominal GDP = real GDP x deflator in
    each country (checked in panel.py). Values are in log points (0.10 = 10 log points).
    """

    def dlog(col: str) -> float:
        return float(np.log(m.at[t1, col] / m.at[t0, col]))

    parts = {
        "real_per_head": dlog("usa_gdp_real_pc") - dlog("deu_gdp_real_pc"),
        "population": dlog("usa_population") - dlog("deu_population"),
        "prices": dlog("usa_gdp_deflator") - dlog("deu_gdp_deflator"),
        "exchange_rate": -dlog("usd_per_deu"),
    }
    total = dlog("ratio_usd")
    residual = total - sum(parts.values())
    if abs(residual) > 1e-6:
        raise ValueError(f"decomposition {t0}-{t1} does not add up: residual {residual:.2e}")
    return {**parts, "total": total, "ratio_start": float(m.at[t0, "ratio_usd"]), "ratio_end": float(m.at[t1, "ratio_usd"])}


def decomposition_path(m: pd.DataFrame, t0: int, t_last: int) -> pd.DataFrame:
    """Cumulative decomposition from t0 to every year t0..t_last (zero at t0)."""
    rows = [{"year": t, **ratio_decomposition(m, t0, t)} for t in range(t0, t_last + 1)]
    return pd.DataFrame(rows).set_index("year")


@dataclass(frozen=True)
class OLSResult:
    names: tuple[str, ...]
    coef: np.ndarray
    se: np.ndarray
    r2: float
    n: int
    resid: np.ndarray
    fitted: np.ndarray
    cov: np.ndarray

    def get(self, name: str) -> tuple[float, float]:
        i = self.names.index(name)
        return float(self.coef[i]), float(self.se[i])

    def sum_of(self, names: tuple[str, ...]) -> tuple[float, float]:
        """Sum of coefficients and its HAC standard error."""
        w = np.array([1.0 if nm in names else 0.0 for nm in self.names])
        return float(w @ self.coef), float(np.sqrt(w @ self.cov @ w))


def ols_hac(y: np.ndarray, X: np.ndarray, names: tuple[str, ...], lags: int = 2) -> OLSResult:
    """OLS of y on a constant and X, with Newey-West covariance (Bartlett weights, ``lags`` lags).

    A small-sample factor n / (n - k) is applied. ``names`` names the columns of X; the constant is
    added and called "const".
    """
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("missing values in the regression sample")
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    u = y - fitted
    xtx_inv = np.linalg.inv(X.T @ X)
    xu = X * u[:, None]
    s = xu.T @ xu
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = xu[lag:].T @ xu[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv * n / (n - k)
    r2 = 1.0 - float(u @ u) / float(((y - y.mean()) ** 2).sum())
    return OLSResult(("const", *names), beta, np.sqrt(np.diag(cov)), r2, n, u, fitted, cov)


def partial_out(y: np.ndarray, x: np.ndarray, controls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residuals of y and of x after regressing each on a constant and the controls (Frisch-Waugh)."""
    Z = np.column_stack([np.ones(len(y)), np.asarray(controls, float)])

    def resid(v: np.ndarray) -> np.ndarray:
        b, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ b

    return resid(np.asarray(y, float)), resid(np.asarray(x, float))


def saving_counterfactual(rate: pd.Series, income: pd.Series, gdp: pd.Series, base_year: int) -> pd.Series:
    """Extra consumption, in % of GDP, from the saving rate falling below its base-year value.

    rate is saving as % of disposable income, income is disposable income and gdp nominal GDP (same
    currency). Consumption out of income is (1 - s) x income, so holding s at s0 would have removed
    (s0 - s) x income of spending. Static accounting: it ignores what the lower spending would have done
    to income itself.
    """
    s0 = float(rate.loc[base_year])
    return ((s0 - rate) / 100.0 * income / gdp * 100.0).rename("extra_consumption_pct_gdp")


def valuation_level_effect(elasticity: float, valuation: pd.Series, base_year: int, cons_share: pd.Series) -> pd.Series:
    """Consumption level attributed to a valuation ratio moving from its base-year value, in % of GDP.

    elasticity x log(V_t / V_base) is the log change in consumption; multiplied by consumption / GDP it
    becomes a share of GDP (for small changes).
    """
    dlog_v = np.log(valuation / float(valuation.loc[base_year]))
    return (elasticity * dlog_v * cons_share * 100.0).rename("consumption_pct_gdp")


def scenario_level_effect(elasticity: float, valuation_from: float, valuation_to: float, cons_share: float) -> float:
    """Change in consumption, % of GDP, if a valuation ratio moves from one level to another."""
    return float(elasticity * np.log(valuation_to / valuation_from) * cons_share * 100.0)
