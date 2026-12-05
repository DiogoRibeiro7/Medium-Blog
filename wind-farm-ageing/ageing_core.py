"""Methods for performance decline with age: weather-normalised ratios, mixed-effects models, within estimators,
partial pooling and the age-period-cohort identity.

Every function takes plain arrays or a long DataFrame with one row per unit (turbine or plant) and year, so the
tests in ``tests/`` can check it on panels simulated with a known answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HOURS = {False: 8760.0, True: 8784.0}


def hours_in_year(year: np.ndarray) -> np.ndarray:
    y = np.asarray(year)
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    return np.where(leap, HOURS[True], HOURS[False])


def capacity_factor(energy_kwh: np.ndarray, capacity_kw: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Annual capacity factor: energy over what the capacity would give running flat out all year."""
    return np.asarray(energy_kwh, float) / (np.asarray(capacity_kw, float) * hours_in_year(year))


# --------------------------------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MixedFit:
    slope: float  # fixed effect of age on log performance ratio (per year)
    slope_se: float
    intercept_sd: float  # SD of unit intercepts
    slope_sd: float  # SD of unit age slopes
    corr: float  # correlation of intercepts and slopes
    resid_sd: float
    n_units: int
    n_obs: int
    params: pd.Series
    bse: pd.Series
    blups: pd.DataFrame  # unit-level random effects (intercept, slope deviations)


def fit_mixed(df: pd.DataFrame, formula: str, group: str = "unit", re_formula: str = "~age") -> MixedFit:
    """Linear mixed model by REML: fixed effects from ``formula``, a random intercept and a random age slope
    per ``group``. ``age`` must be a column of ``df``."""
    model = smf.mixedlm(formula, df, groups=df[group], re_formula=re_formula)
    res = model.fit(reml=True, method=["lbfgs", "powell"], maxiter=2000)
    cov = res.cov_re
    names = list(cov.index)
    sd = np.sqrt(np.diag(cov.to_numpy()))
    corr = float(cov.iloc[0, 1] / (sd[0] * sd[1])) if len(names) > 1 and sd[0] > 0 and sd[1] > 0 else float("nan")
    blups = pd.DataFrame(res.random_effects).T
    blups.columns = ["intercept", "slope"][: blups.shape[1]]
    return MixedFit(
        slope=float(res.fe_params.get("age", np.nan)),
        slope_se=float(res.bse_fe.get("age", np.nan)),
        intercept_sd=float(sd[0]),
        slope_sd=float(sd[1]) if len(sd) > 1 else 0.0,
        corr=corr,
        resid_sd=float(np.sqrt(res.scale)),
        n_units=int(df[group].nunique()),
        n_obs=int(len(df)),
        params=res.fe_params,
        bse=res.bse_fe,
        blups=blups,
    )


def within_slope(y: np.ndarray, age: np.ndarray, unit: np.ndarray, extra: np.ndarray | None = None) -> float:
    """Fixed-effects (within) estimate of the age slope: OLS after removing each unit's mean.

    ``extra`` holds further regressors (columns), demeaned in the same way.
    """
    df = pd.DataFrame({"y": y, "age": age, "unit": unit})
    cols = ["y", "age"]
    if extra is not None:
        for j in range(extra.shape[1]):
            df[f"x{j}"] = extra[:, j]
            cols.append(f"x{j}")
    dm = df[cols] - df.groupby("unit")[cols].transform("mean")
    X = dm.drop(columns="y").to_numpy()
    beta, *_ = np.linalg.lstsq(X, dm["y"].to_numpy(), rcond=None)
    return float(beta[0])


def unit_ols_slopes(df: pd.DataFrame, y: str = "log_pr", min_years: int = 6) -> pd.Series:
    """Separate least-squares age slope for each unit with at least ``min_years`` observations (no pooling)."""
    out = {}
    for u, g in df.groupby("unit"):
        if len(g) >= min_years and g["age"].nunique() > 2:
            out[u] = float(np.polyfit(g["age"].to_numpy(float), g[y].to_numpy(float), 1)[0])
    return pd.Series(out, name="ols_slope")


def apc_rank(age: np.ndarray, year: np.ndarray, unit: np.ndarray) -> tuple[int, int]:
    """Rank and column count of a design with unit dummies, year dummies and a linear age term.

    Because age = year - commissioning year, and the commissioning year is constant within a unit, the linear
    age term lies in the span of the unit and year dummies: the rank is one short of the column count.
    """
    U = pd.get_dummies(pd.Series(unit), drop_first=False).to_numpy(float)
    Y = pd.get_dummies(pd.Series(year), drop_first=True).to_numpy(float)
    X = np.column_stack([U, Y, np.asarray(age, float)])
    return int(np.linalg.matrix_rank(X)), int(X.shape[1])


def age_profile_with_year_effects(df: pd.DataFrame, y: str, max_age: int) -> pd.Series:
    """Age effects (categorical, ages 1..max_age) with unit and year fixed effects, by OLS.

    Only the shape of the profile net of a straight line is identified, so the profile is reported with its
    least-squares line removed (it says where the curve bends, not how steeply it falls overall).
    """
    d = df[(df.age >= 1) & (df.age <= max_age)].copy()
    d["age_c"] = d["age"].astype(int)
    # within transformation for units, then year and age dummies
    yv = d[y] - d.groupby("unit")[y].transform("mean")
    Yd = pd.get_dummies(d["year"].astype(int), prefix="y", drop_first=True, dtype=float)
    Ad = pd.get_dummies(d["age_c"], prefix="a", drop_first=True, dtype=float)
    X = pd.concat([Yd, Ad], axis=1)
    Xd = X - X.groupby(d["unit"].to_numpy()).transform("mean")
    beta, *_ = np.linalg.lstsq(Xd.to_numpy(), yv.to_numpy(), rcond=None)
    coef = pd.Series(beta, index=X.columns)
    ages = np.arange(1, max_age + 1)
    prof = np.array([0.0] + [coef.get(f"a_{a}", np.nan) for a in ages[1:]])
    # remove the unidentified straight line
    line = np.polyfit(ages, prof, 1)
    return pd.Series(prof - np.polyval(line, ages), index=ages)


def anchored_age_profile(
    df: pd.DataFrame, y: str, max_age: int, flat: tuple[int, int] = (3, 5)
) -> tuple[pd.Series, float]:
    """Age effects with unit and year fixed effects, identified by assuming no change over the ages in ``flat``.

    Year effects absorb anything common to all units in a calendar year (curtailment, market rules, a drifting
    weather baseline), and the restriction that a band of ages shares one effect pins down the trend that the
    age-period-cohort identity would otherwise leave free. Returns the profile (ages 1..max_age, the band set to
    zero) and the least-squares slope through it from the end of the band to ``max_age``.
    """
    lo, hi = flat
    d = df[(df.age >= 1) & (df.age <= max_age)].copy()
    d["age_c"] = np.where((d["age"] >= lo) & (d["age"] <= hi), lo, d["age"]).astype(int)
    g = d["unit"].to_numpy()
    yv = (d[y] - d.groupby("unit")[y].transform("mean")).to_numpy()
    Yd = pd.get_dummies(d["year"].astype(int), prefix="y", drop_first=True, dtype=float)
    Ad = pd.get_dummies(d["age_c"], prefix="a", dtype=float).drop(columns=f"a_{lo}")
    X = pd.concat([Yd, Ad], axis=1)
    Xd = (X - X.groupby(g).transform("mean")).to_numpy()
    beta, *_ = np.linalg.lstsq(Xd, yv, rcond=None)
    coef = pd.Series(beta, index=X.columns)
    ages = np.arange(1, max_age + 1)
    prof = pd.Series([0.0 if lo <= a <= hi else coef.get(f"a_{a}", np.nan) for a in ages], index=ages)
    tail = prof.loc[hi:].dropna()
    slope = float(np.polyfit(tail.index, tail.values, 1)[0])
    return prof, slope


def step_at(df: pd.DataFrame, y: str, at: int, window: int = 3) -> tuple[float, float]:
    """Within-unit jump in ``y`` when age crosses ``at``: the coefficient of an indicator for age >= ``at`` in a
    regression on ages at-window..at+window-1 with unit effects, year effects and a linear age term. Returns the
    jump and its standard error clustered by unit.

    A step is a departure from linearity, so it stays identified when year effects absorb any linear trend.
    """
    d = df.copy()
    d["post"] = (d["age"] >= at).astype(float)
    d = d[(d.age >= at - window) & (d.age <= at + window - 1)]
    Yd = pd.get_dummies(d["year"].astype(int), prefix="y", drop_first=True, dtype=float)
    X = pd.concat([d[["post", "age"]], Yd], axis=1)
    g = d["unit"].to_numpy()
    Xd = (X - X.groupby(g).transform("mean")).to_numpy()
    yd = (d[y] - d.groupby("unit")[y].transform("mean")).to_numpy()
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    resid = yd - Xd @ beta
    # cluster-robust (by unit) standard error of the step
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    meat = np.zeros((Xd.shape[1], Xd.shape[1]))
    for u in np.unique(g):
        m = g == u
        s = Xd[m].T @ resid[m]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    return float(beta[0]), float(np.sqrt(V[0, 0]))


def simulate_panel(
    n_units: int,
    years: tuple[int, int],
    slope: float,
    slope_sd: float,
    intercept_sd: float,
    noise_sd: float,
    rng: np.random.Generator,
    period_trend: float = 0.0,
) -> pd.DataFrame:
    """A panel with known answer: log ratio = a_i + (slope + b_i) * age + period_trend * (year - first) + e."""
    first, last = years
    rows = []
    for i in range(n_units):
        start = int(rng.integers(first - 10, last - 5))
        a = rng.normal(0, intercept_sd)
        b = rng.normal(0, slope_sd)
        for yr in range(max(first, start + 1), last + 1):
            age = yr - start
            e = rng.normal(0, noise_sd)
            rows.append(
                {
                    "unit": i,
                    "year": yr,
                    "age": age,
                    "start": start,
                    "log_pr": a + (slope + b) * age + period_trend * (yr - first) + e,
                }
            )
    return pd.DataFrame(rows)


def lifetime_effect(b: float, life_years: int, rate: float) -> tuple[float, float]:
    """Output lost over a life, and the rise in levelised cost, for a constant log age slope b.

    Output in year t (t = 0, ..., life - 1) is exp(b t) times the first year's. Levelised cost is
    discounted cost over discounted energy, so with the same costs it rises by the ratio of
    discounted energy without and with the decline.
    """
    t = np.arange(life_years)
    decay = np.exp(b * t)
    disc = (1 + rate) ** -(t + 1)
    return float(1 - decay.mean()), float(disc.sum() / (disc * decay).sum() - 1)


def max_window_change(v: np.ndarray, k: int = 3, sign: int = 1) -> tuple[float, int]:
    """Largest change (rise for sign=1, fall for sign=-1) between the mean of k consecutive values and the mean
    of the k values before them, as a positive number, and the position where the later window starts.
    Returns (0.0, -1) if no change in that direction or fewer than 2k values."""
    v = np.asarray(v, float)
    best, at = 0.0, -1
    for i in range(k, len(v) - k + 1):
        change = sign * (v[i : i + k].mean() - v[i - k : i].mean())
        if change > best:
            best, at = change, i
    return best, at


def noise_flag_counts(
    series: list[np.ndarray], threshold: float, reps: int, rng: np.random.Generator, k: int = 3
) -> tuple[float, float]:
    """How many series a sustained-change rule would flag if each were its own straight line plus noise.

    Each series is replaced by its least-squares line in position plus independent normal noise with the
    robust scale (1.4826 times the median absolute deviation) of its residuals. Returns the mean number of
    series with a rise, and with a fall, larger than ``threshold`` over ``reps`` simulations.
    """
    fits = []
    for v in series:
        t = np.arange(len(v), dtype=float)
        b = np.polyfit(t, v, 1)
        r = v - np.polyval(b, t)
        fits.append((t, b, 1.4826 * float(np.median(np.abs(r - np.median(r))))))
    up = dn = 0
    for _ in range(reps):
        for t, b, scale in fits:
            sim = np.polyval(b, t) + rng.normal(0.0, scale, len(t))
            up += max_window_change(sim, k, 1)[0] > threshold
            dn += max_window_change(sim, k, -1)[0] > threshold
    return up / reps, dn / reps
