"""Survival methods for unit closures observed in a calendar window: left truncation, competing risks, hazards.

Every unit is described by three integers and an outcome:

- ``born``: the year it started commercial operation;
- ``entry``: the first calendar year in which it is at risk of closing inside the window
  (the later of the window's first year and the year after it started);
- ``exit``: the last calendar year it is observed (the year it closed, or the window's last year);
- ``event``: 0 if it is still open at ``exit`` (censored), otherwise the code of the way it closed.

Age in calendar year *t* is *t* − ``born``. A unit is at risk at age *a* if
``entry`` − ``born`` ≤ *a* ≤ ``exit`` − ``born``. A unit that started before the window enters the risk set late, at
its age in the window's first year: this is left truncation, and ignoring it is the single largest error available
in this kind of data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def product_limit(
    entry_age: np.ndarray,
    exit_age: np.ndarray,
    event: np.ndarray,
    weight: np.ndarray | None = None,
    ages: np.ndarray | None = None,
) -> pd.DataFrame:
    """Product-limit (Kaplan-Meier) survival over age with delayed entry, in whole years.

    ``event`` is 1 for a closure at ``exit_age`` and 0 for censoring there. With ``weight`` (for instance capacity),
    the risk set and the closures are weighted sums, and survival is the share of weight still open. Returns, for
    every age, the number (or weight) at risk, the closures, the hazard, survival after that age and Greenwood's
    standard error (unweighted counts only).
    """
    entry_age = np.asarray(entry_age, int)
    exit_age = np.asarray(exit_age, int)
    event = np.asarray(event, int)
    w = np.ones(len(entry_age)) if weight is None else np.asarray(weight, float)
    if ages is None:
        ages = np.arange(max(int(entry_age.min()), 0), int(exit_age.max()) + 1)
    n = np.array([w[(entry_age <= a) & (exit_age >= a)].sum() for a in ages])
    d = np.array([w[(exit_age == a) & (event == 1)].sum() for a in ages])
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n > 0, d / n, 0.0)
        surv = np.cumprod(1 - h)
        gw = np.cumsum(np.where((n > d) & (n > 0), d / (n * (n - d)), 0.0))
    return pd.DataFrame({"age": ages, "at_risk": n, "closed": d, "hazard": h, "surv": surv, "se": surv * np.sqrt(gw)})


def median_age(table: pd.DataFrame) -> float:
    """First age at which survival falls to one half or below (NaN if it never does)."""
    below = table[table.surv <= 0.5]
    return float(below.age.iloc[0]) if len(below) else float("nan")


def surv_at(table: pd.DataFrame, age: int) -> float:
    """Survival after ``age`` (the last value at or before it)."""
    t = table[table.age <= age]
    return float(t.surv.iloc[-1]) if len(t) else 1.0


def conditional(table: pd.DataFrame, from_age: int) -> pd.DataFrame:
    """Survival from ``from_age`` on, for units open at that age: S(*a*) / S(``from_age`` − 1), *a* ≥ ``from_age``."""
    base = surv_at(table, from_age - 1)
    t = table[table.age >= from_age].copy()
    t["surv"] = t.surv / base
    t["se"] = t.se / base
    return t


def band_hazard(table: pd.DataFrame, width: int = 5) -> pd.DataFrame:
    """Closures per unit-year at risk (or per MW-year, if the table is weighted) in bands of age."""
    t = table.assign(band=(table.age // width) * width)
    g = t.groupby("band").agg(at_risk=("at_risk", "sum"), closed=("closed", "sum"))
    g["rate"] = g.closed / g.at_risk
    return g.reset_index()


def closure_probability(rate_by_age: pd.Series, age_now: np.ndarray, years: int) -> np.ndarray:
    """Probability of closing within ``years`` for units now aged ``age_now``, if each future year of age carries
    the yearly closure rate ``rate_by_age`` (indexed by age; ages beyond the index take its last value)."""
    last = float(rate_by_age.iloc[-1])
    out = []
    for a in np.asarray(age_now, int):
        r = [float(rate_by_age.get(a + k, last)) for k in range(1, years + 1)]
        out.append(1 - np.prod(1 - np.array(r)))
    return np.array(out)


def cumulative_incidence(
    entry_age: np.ndarray, exit_age: np.ndarray, cause: np.ndarray, causes: tuple[int, ...]
) -> pd.DataFrame:
    """Aalen-Johansen cumulative incidence of each cause of closure, with delayed entry.

    ``cause`` is 0 for censoring and a positive code for each way of closing. The incidence of cause *k* by age *a*
    is the sum over ages *b* ≤ *a* of S(*b* − 1) · d_k(*b*) / n(*b*), where S is survival from closure of any kind.
    """
    entry_age = np.asarray(entry_age, int)
    exit_age = np.asarray(exit_age, int)
    cause = np.asarray(cause, int)
    ages = np.arange(max(int(entry_age.min()), 0), int(exit_age.max()) + 1)
    n = np.array([((entry_age <= a) & (exit_age >= a)).sum() for a in ages], float)
    dk = {k: np.array([((exit_age == a) & (cause == k)).sum() for a in ages], float) for k in causes}
    d = sum(dk.values())
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n > 0, d / n, 0.0)
        surv = np.cumprod(1 - h)
        before = np.r_[1.0, surv[:-1]]
        out = {"age": ages, "at_risk": n, "surv": surv}
        for k in causes:
            out[f"cif_{k}"] = np.cumsum(before * np.where(n > 0, dk[k] / n, 0.0))
    return pd.DataFrame(out)


def unit_years(units: pd.DataFrame) -> pd.DataFrame:
    """One row per unit and calendar year at risk, with ``closed`` = 1 in the year of closure (any cause)."""
    reps = (units.exit - units.entry + 1).clip(lower=0).to_numpy()
    idx = np.repeat(units.index.to_numpy(), reps)
    uy = units.loc[idx].copy()
    uy["year"] = uy.entry.to_numpy() + np.concatenate([np.arange(r) for r in reps]) if len(reps) else []
    uy["age"] = uy.year - uy.born
    uy["closed"] = ((uy.year == uy.exit) & (uy.event > 0)).astype(int)
    return uy.reset_index(names="unit_row")


def hazard_by_year(uy: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Share of units at risk that closed, by calendar year (and group)."""
    keys = ["year"] if by is None else [by, "year"]
    g = uy.groupby(keys).agg(at_risk=("closed", "size"), closed=("closed", "sum"))
    g["hazard"] = g.closed / g.at_risk
    return g.reset_index()


@dataclass
class HazardFit:
    params: pd.Series
    bse: pd.Series
    n_obs: int
    n_closed: int


def discrete_hazard(uy: pd.DataFrame, formula: str) -> HazardFit:
    """Complementary log-log regression of closure on unit-year data: the grouped-time proportional hazards model.

    Coefficients are log hazard ratios, as in a Cox model with ties grouped by year.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    link = sm.families.links.CLogLog()
    fit = smf.glm(formula, data=uy, family=sm.families.Binomial(link=link)).fit()
    return HazardFit(fit.params, fit.bse, int(fit.nobs), int(uy.closed.sum()))


@dataclass
class CoxFit:
    params: pd.Series
    bse: pd.Series
    ph_test: pd.DataFrame
    n_units: int
    n_closed: int


def cox_left_truncated(units: pd.DataFrame, covariates: list[str], strata: str | None = None) -> CoxFit:
    """Cox model on the age scale with delayed entry (Efron ties), and a check of proportional hazards.

    A unit is at risk on (``entry`` − ``born`` − 1, ``exit`` − ``born``], so it can close at its first age at risk.
    The check is the Pearson correlation between each covariate's Schoenfeld residuals and the rank of the closure
    age; a clear correlation means the covariate's effect changes with age.
    """
    from scipy import stats
    from statsmodels.duration.hazard_regression import PHReg

    d = units.dropna(subset=covariates).copy()
    time = (d.exit - d.born).to_numpy(float)
    entry = (d.entry - d.born - 1).to_numpy(float)
    status = (d.event > 0).astype(int).to_numpy()
    model = PHReg(
        time, d[covariates].to_numpy(float), status=status, entry=entry, ties="efron",
        strata=None if strata is None else d[strata].to_numpy(),
    )  # fmt: skip
    res = model.fit()
    params = pd.Series(res.params, index=covariates)
    bse = pd.Series(res.bse, index=covariates)
    sch = res.schoenfeld_residuals
    keep = ~np.isnan(sch).any(axis=1)
    ranks = stats.rankdata(time[keep])
    rows = []
    for j, c in enumerate(covariates):
        r, p = stats.pearsonr(ranks, sch[keep, j])
        rows.append({"covariate": c, "rho": r, "p": p})
    return CoxFit(params, bse, pd.DataFrame(rows), len(d), int(status.sum()))


def simulate_fleet(
    n: int, shape: float, scale: float, first_born: int, last_born: int, window: tuple[int, int], seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Units built uniformly over ``first_born`` to ``last_born`` with Weibull lifetimes, seen only inside ``window``.

    Units that closed before the window's first year are not in the data at all, as in a register that starts late.
    Returns the observed units and the true survival function over ages 0 to 120.
    """
    rng = np.random.default_rng(seed)
    born = rng.integers(first_born, last_born + 1, n)
    life = np.maximum(1, np.ceil(scale * rng.weibull(shape, n))).astype(int)
    closes = born + life
    w0, w1 = window
    seen = closes >= w0
    born, closes = born[seen], closes[seen]
    entry = np.maximum(w0, born + 1)
    exit_ = np.minimum(closes, w1)
    event = (closes <= w1).astype(int)
    units = pd.DataFrame({"born": born, "entry": entry, "exit": exit_, "event": event})
    units = units[units.entry <= units.exit].reset_index(drop=True)
    ages = np.arange(0, 121)
    truth = np.exp(-((ages / scale) ** shape))
    return units, truth
