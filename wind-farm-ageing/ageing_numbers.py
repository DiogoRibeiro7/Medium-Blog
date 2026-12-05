"""Every number in the article, printed in order; tables and series for the figures go to results/.

    python ageing_numbers.py > output.txt

Reads the tables that ``fetch.py build`` writes to ``derived/`` and the panels that ``panels.py`` builds from them:
Danish decommissioned turbines (1979-2019) and US wind plants of the 2020 fleet (2001-2022).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import ageing_core as ac
import panels

warnings.filterwarnings("ignore")  # statsmodels convergence chatter; fits are checked through their output
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PTC_AGE = 10


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:+.{d}f}%"


def slope_line(name: str, b: float, se: float | None = None) -> str:
    s = f"{name}: {pct(np.expm1(b))} a year"
    if se is not None:
        s += f" (95% interval {pct(np.expm1(b - 1.96 * se))} to {pct(np.expm1(b + 1.96 * se))})"
    return s


def estimators(d: pd.DataFrame, label: str, res: dict) -> ac.MixedFit:
    pooled = smf.ols("log_cf ~ age", d).fit()
    within_raw = ac.within_slope(d.log_cf.to_numpy(), d.age.to_numpy(), d.unit.to_numpy())
    within_w = ac.within_slope(d.log_cf.to_numpy(), d.age.to_numpy(), d.unit.to_numpy(), extra=d[["log_w"]].to_numpy())
    fit = ac.fit_mixed(d, "log_cf ~ age + log_w", group="unit")
    print(f"{label}:")
    print("  " + slope_line("pooled least squares, no weather, no unit effects", pooled.params["age"]))
    print("  " + slope_line("within each unit, no weather", within_raw))
    print("  " + slope_line("within each unit, with the weather index", within_w))
    print(
        "  "
        + slope_line("mixed model (random intercept and age slope), with the weather index", fit.slope, fit.slope_se)
    )
    print(
        f"  weather elasticity {fit.params['log_w']:.2f} (se {fit.bse['log_w']:.2f}); SD of unit intercepts"
        f" {fit.intercept_sd:.3f}, SD of unit slopes {fit.slope_sd:.4f} ({pct(fit.slope_sd)}), correlation"
        f" {fit.corr:+.2f}, residual SD {fit.resid_sd:.3f}; {fit.n_units} units, {fit.n_obs} unit-years"
    )
    res[label] = {
        "pooled": float(pooled.params["age"]),
        "within_raw": within_raw,
        "within_w": within_w,
        "mixed": fit.slope,
        "mixed_se": fit.slope_se,
        "slope_sd": fit.slope_sd,
        "intercept_sd": fit.intercept_sd,
        "corr": fit.corr,
        "elasticity": float(fit.params["log_w"]),
    }
    return fit


def pooling(d: pd.DataFrame, fit: ac.MixedFit, label: str, res: dict) -> None:
    d = d.copy()
    d["adj"] = d.log_cf - fit.params["log_w"] * d.log_w  # weather removed with the fitted elasticity
    ols = ac.unit_ols_slopes(d, y="adj", min_years=6)
    blup = fit.slope + fit.blups.loc[ols.index, "slope"]
    print(f"{label}: {len(ols)} units with 6+ years")
    print(
        f"  unit-by-unit least squares slopes: SD {ols.std():.4f}, 5th-95th percentile"
        f" {pct(np.expm1(ols.quantile(0.05)))} to {pct(np.expm1(ols.quantile(0.95)))},"
        f" declining {np.mean(ols < 0):.0%}"
    )
    print(
        f"  mixed-model slopes (fixed + unit deviation): SD {blup.std():.4f}, 5th-95th percentile"
        f" {pct(np.expm1(blup.quantile(0.05)))} to {pct(np.expm1(blup.quantile(0.95)))},"
        f" declining {np.mean(blup < 0):.0%}"
    )
    print(f"  shrinkage: the mixed slopes' SD is {blup.std() / ols.std():.0%} of the separate slopes' SD")
    res[f"{label}_pooling"] = {"ols": ols.round(5).tolist(), "blup": blup.round(5).tolist()}


def age_profile(d: pd.DataFrame, fit: ac.MixedFit, max_age: int) -> pd.DataFrame:
    """Mean of log output net of the weather and of each unit's own intercept, by age, with a 95% interval."""
    e = d.copy()
    e["r"] = e.log_cf - fit.params["log_w"] * e.log_w - (fit.params["Intercept"] + e.unit.map(fit.blups["intercept"]))
    t = e[e.age <= max_age].groupby("age").r.agg(["mean", "std", "count"])
    t["lo"] = t["mean"] - 1.96 * t["std"] / np.sqrt(t["count"])
    t["hi"] = t["mean"] + 1.96 * t["std"] / np.sqrt(t["count"])
    return t


DISCOUNT = 0.05
NULL_REPS, NULL_SEED = 40, 20261205


def _within(d: pd.DataFrame, col: str) -> pd.Series:
    """Deviation of a column from each unit's own mean."""
    return d[col] - d.groupby("unit")[col].transform("mean")


def _detrended(d: pd.DataFrame, col: str) -> pd.Series:
    """Residual of a column from each unit's own linear trend in age."""
    a, v = _within(d, "age"), _within(d, col)
    b = (a * v).groupby(d.unit).transform("sum") / (a * a).groupby(d.unit).transform("sum")
    return v - b.fillna(0.0) * a


def _r2(y: pd.Series, x: pd.Series) -> float:
    """Share of the variance of y explained by a straight line through the origin in x."""
    beta = float((x * y).sum() / (x * x).sum())
    return float(1 - np.var(y - beta * x) / np.var(y))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    res: dict = {}
    dk, ndk = panels.denmark()
    us_all, nus, excl = panels.united_states()
    us = us_all[~us_all.repower_flag].copy()

    print("WIND-FARM AGEING: DANISH TURBINES 1979-2019, US PLANTS 2001-2022")
    print()
    print("1. DATA")
    print(
        f"Denmark: {ndk['dk_turbines_register']} decommissioned turbines in the register; {ndk['dk_estimated']} with"
        f" estimated (repeated) yearly values and {ndk['dk_offshore']} offshore left out; {ndk['dk_out_of_range_cf']}"
        f" turbine-years with a capacity factor outside 0.02-0.75 dropped"
    )
    print(
        f"  panel: {dk.unit.nunique()} turbines, {len(dk)} turbine-years, {dk.year.min()}-{dk.year.max()}; commissioned"
        f" {dk.start_year.min()}-{dk.start_year.max()} (median {dk.groupby('unit').start_year.first().median():.0f});"
        f" decommissioned {dk.end_year.min()}-{dk.end_year.max()}"
        f" (median {dk.groupby('unit').end_year.first().median():.0f});"
        f" capacity median {dk.groupby('unit').kw.first().median():.0f} kW (max {dk.kw.max():.0f});"
        f" ages 1-{dk.age.max()}"
    )
    print(
        f"  years per turbine: median {dk.groupby('unit').size().median():.0f}; mean capacity factor {dk.cf.mean():.3f}"
    )
    print(
        f"United States: {nus['us_plants_923']} wind plants and {nus['us_plant_years_923']} plant-years"
        " in EIA-923, 2001-2025"
    )
    for r in excl.itertuples():
        print(f"  dropped, {r.step}: {r.plant_years_dropped} plant-years")
    print(
        f"  plants with a sustained rise of more than {panels.US_JUMP} in log performance ratio (probable repowering):"
        f" {us_all[us_all.repower_flag].plant.nunique()} of {us_all.plant.nunique()}, left out of the main sample"
    )
    fl = us_all[us_all.repower_flag].groupby("plant").agg(jy=("jump_year", "first"), start=("start_year", "first"))
    last_jump = us_all.year.max() - 2
    print(
        f"    year of the rise: {fl.jy.min():.0f}-{fl.jy.max():.0f}, median {fl.jy.median():.0f};"
        f" {(fl.jy == last_jump).sum()} in {last_jump}, the last year a three-year window can test;"
        f" median age at the rise {(fl.jy - fl.start).median():.0f}"
    )
    by_plant = us_all.sort_values("year").groupby("plant")
    series = [g.log_pr.to_numpy(float) for _, g in by_plant if len(g) >= 6]
    falls = (by_plant.fall.first() > panels.US_JUMP).sum()
    null_up, null_dn = ac.noise_flag_counts(series, panels.US_JUMP, NULL_REPS, np.random.default_rng(NULL_SEED))
    print(
        f"    placebo: {falls} plants show a sustained fall of the same size. Of the {len(series)} plants with six"
        f" or more years, noise alone around each plant's own straight line (robust scale, {NULL_REPS}"
        f" simulations) flags {null_up:.0f} rises and {null_dn:.0f} falls"
    )
    print(
        f"  main panel: {us.plant.nunique()} plants, {len(us)} plant-years, {us.year.min()}-{us.year.max()};"
        f" commissioned {us.start_year.min():.0f}-{us.start_year.max():.0f} (median"
        f" {us.groupby('plant').start_year.first().median():.0f}); median capacity"
        f" {us.groupby('plant').mw.first().median():.0f} MW; ages 1-{us.age.max():.0f};"
        f" mean capacity factor {us.cf.mean():.3f}"
    )
    print()

    print("2. THE WEATHER")
    for label, d in (("Denmark", dk), ("US", us)):
        dm, dw = _within(d, "log_cf"), _within(d, "log_w")
        yr = pd.DataFrame({"year": d.year, "o": dm, "w": dw}).groupby("year").mean()
        do, dwy = np.diff(yr.o), np.diff(yr.w)
        r = np.corrcoef(do, dwy)[0, 1]
        slope = float(np.polyfit(dwy, do, 1)[0])
        r2 = _r2(dm, dw)
        r2d = _r2(_detrended(d, "log_cf"), _detrended(d, "log_w"))
        print(
            f"{label}: year-to-year changes in the yearly means of within-unit log output and log weather index"
            f" correlate at {r:.2f} (slope {slope:.2f});"
            f" the weather index explains {r2:.0%} of the within-unit variance of log output,"
            f" {r2d:.0%} once each unit's own linear age trend is removed"
        )
        res[f"{label}_years"] = {"year": yr.index.tolist(), "o": yr.o.round(5).tolist(), "w": yr.w.round(5).tolist()}
    print()

    print("3. FOUR ESTIMATES OF THE SAME AGE SLOPE")
    fit_dk = estimators(dk, "Denmark", res)
    fit_us = estimators(us, "US", res)
    fit_us_all = ac.fit_mixed(us_all, "log_cf ~ age + log_w", group="unit")
    print("  " + slope_line("US including the probable repowerings", fit_us_all.slope, fit_us_all.slope_se))
    print()

    print("4. PARTIAL POOLING: ONE SLOPE PER UNIT")
    pooling(dk, fit_dk, "Denmark", res)
    pooling(us, fit_us, "US", res)
    print()

    print("5. COHORTS")
    for label, d, cuts, names in (
        ("Denmark", dk, [0, 1985, 1990, 1995, 2100], ["before 1986", "1986-1990", "1991-1995", "1996 and later"]),
        ("US", us, [0, 2007, 2012, 2100], ["before 2008", "2008-2012", "2013 and later"]),
        ("US_all", us_all, [0, 2007, 2012, 2100], ["before 2008", "2008-2012", "2013 and later"]),
    ):
        e = d.copy()
        e["cohort"] = pd.cut(e.start_year, cuts, labels=[f"c{i}" for i in range(len(names))], right=True)
        f = ac.fit_mixed(e, "log_cf ~ log_w + C(cohort) + age:C(cohort)", group="unit")
        rows = []
        for i, nm in enumerate(names):
            k = f"age:C(cohort)[c{i}]"
            b, se = float(f.params[k]), float(f.bse[k])
            n_u = int(e[e.cohort == f"c{i}"].unit.nunique())
            rows.append({"cohort": nm, "slope": b, "se": se, "units": n_u})
            shown = "US, all plants" if label == "US_all" else label
            print(f"  {shown}, commissioned {nm} ({n_u} units): " + slope_line("age slope", b, se))
        res[f"{label}_cohorts"] = rows
        if label == "US":
            ages = e.groupby("cohort", observed=True).age.max()
            print(f"  US oldest age observed by cohort: {dict(zip(names, ages.astype(int).tolist(), strict=False))}")
    print()

    print("6. AGE, PERIOD AND COHORT")
    for label, d in (("Denmark", dk), ("US", us)):
        rank, cols = ac.apc_rank(d.age.to_numpy(), d.year.to_numpy(), d.unit.to_numpy())
        print(
            f"{label}: design with unit effects, year effects and a linear age term has rank {rank} of {cols} columns"
        )
    print("  with year effects, the linear part of the age profile is not identified; bends and steps are.")
    for label, d, max_age in (("Denmark", dk, 25), ("US", us, 18)):
        for band in ((3, 5), (2, 4), (4, 6)):
            prof, sl = ac.anchored_age_profile(d, "log_cf", max_age, flat=band)
            print(
                f"  {label}, unit and year effects, no change assumed over ages {band[0]}-{band[1]}: "
                + slope_line(f"slope over ages {band[1]}-{max_age}", sl)
                + f"; age 1 {pct(np.expm1(prof.iloc[0]))}, age {max_age} {pct(np.expm1(prof.iloc[-1]))}"
            )
            if band == (3, 5):
                keep_prof, keep_sl = prof, sl
        prof, sl = keep_prof, keep_sl
        res[f"{label}_anchored"] = {"age": prof.index.tolist(), "v": prof.round(4).tolist(), "slope": sl}
    prof_us = ac.age_profile_with_year_effects(us, "log_cf", 18)
    prof_dk = ac.age_profile_with_year_effects(dk, "log_cf", 25)
    jump_us, se_us = ac.step_at(us, "log_cf", PTC_AGE)
    jump_dk, se_dk = ac.step_at(dk, "log_cf", PTC_AGE)
    print(
        f"  step in log output when a plant turns {PTC_AGE} (unit and year effects, linear age, ages"
        f" {PTC_AGE - 3}-{PTC_AGE + 2}): US {pct(np.expm1(jump_us))} (se {100 * se_us:.2f} points),"
        f" Denmark {pct(np.expm1(jump_dk))} (se {100 * se_dk:.2f} points)"
    )
    jump_all, se_all = ac.step_at(us_all, "log_cf", PTC_AGE)
    print(f"  the same step, US with all plants: {pct(np.expm1(jump_all))} (se {100 * se_all:.2f} points)")
    for name, d in (("US", us), ("US with all plants", us_all)):
        e = d.copy()
        e["post"] = (e.age >= PTC_AGE).astype(float)
        e["after"] = np.maximum(e.age - PTC_AGE, 0)
        f = ac.fit_mixed(e, "log_cf ~ age + post + after + log_w", group="unit")
        print(
            f"  {name}, mixed model with a break at {PTC_AGE}: slope before {pct(np.expm1(f.params['age']))} a year,"
            f" step {pct(np.expm1(f.params['post']))} (se {100 * f.bse['post']:.2f} points), slope after"
            f" {pct(np.expm1(f.params['age'] + f.params['after']))} a year"
        )
    res["profiles"] = {
        "us_year_fe": {"age": prof_us.index.tolist(), "v": prof_us.round(4).tolist()},
        "dk_year_fe": {"age": prof_dk.index.tolist(), "v": prof_dk.round(4).tolist()},
    }
    for label, d, fit, max_age in (("Denmark", dk, fit_dk, 25), ("US", us, fit_us, 18)):
        t = age_profile(d, fit, max_age)
        res["profiles"][f"{label}_mixed"] = {
            "age": t.index.tolist(),
            "mean": t["mean"].round(4).tolist(),
            "lo": t["lo"].round(4).tolist(),
            "hi": t["hi"].round(4).tolist(),
            "n": t["count"].astype(int).tolist(),
            "slope": fit.slope,
        }
    print()

    print("7. SURVIVORSHIP: TURBINES ON THEIR WAY OUT")
    e = dk.copy()
    for k in (1, 2, 3):
        e[f"last{k}"] = (e.years_to_end == k).astype(float)
    f = ac.fit_mixed(e, "log_cf ~ age + log_w + last1 + last2 + last3", group="unit")
    print(
        f"  Denmark, output in the last three full years before decommissioning, relative to the turbine's own"
        f" trend: 3 years before {pct(np.expm1(f.params['last3']))}, 2 years {pct(np.expm1(f.params['last2']))},"
        f" final year {pct(np.expm1(f.params['last1']))} (se {100 * f.bse['last1']:.2f} points)"
    )
    print("  " + slope_line("age slope with the last three years separated", f.params["age"], f.bse["age"]))
    e2 = dk[dk.years_to_end > 3]
    f2 = ac.fit_mixed(e2, "log_cf ~ age + log_w", group="unit")
    print("  " + slope_line("age slope with the last three years dropped", f2.slope, f2.slope_se))
    life = dk.groupby("unit").life.first()
    for lo, hi in ((0, 15), (15, 20), (20, 60)):
        units = life[(life >= lo) & (life < hi)].index
        g = dk[dk.unit.isin(units)]
        b = ac.within_slope(g.log_cf.to_numpy(), g.age.to_numpy(), g.unit.to_numpy(), extra=g[["log_w"]].to_numpy())
        print(
            f"  turbines that lasted {lo}-{hi - 1} years ({len(units)}): " + slope_line("within-turbine age slope", b)
        )
    tte = dk.copy()
    tte["r"] = (
        tte.log_cf
        - fit_dk.params["log_w"] * tte.log_w
        - (
            fit_dk.params["Intercept"]
            + tte.unit.map(fit_dk.blups["intercept"])
            + fit_dk.slope * tte.age
            + tte.unit.map(fit_dk.blups["slope"]) * tte.age
        )
    )
    tt = tte[tte.years_to_end <= 12].groupby("years_to_end").r.agg(["mean", "std", "count"])
    res["terminal"] = {
        "k": tt.index.tolist(),
        "mean": tt["mean"].round(4).tolist(),
        "se": (tt["std"] / np.sqrt(tt["count"])).round(4).tolist(),
    }
    print()

    print("8. WHAT A SLOPE MEANS OVER A LIFETIME")
    print(
        "  share of lifetime output lost against a unit that kept its first-year output, constant log slope;"
        f" levelised cost uplift at a {DISCOUNT:.0%} real discount rate"
    )
    for name, b in (
        ("Denmark, mixed model", fit_dk.slope),
        ("US, mixed model", fit_us.slope),
        ("US, built before 2008", res["US_cohorts"][0]["slope"]),
        ("US, built 2013 and later", res["US_cohorts"][-1]["slope"]),
    ):
        parts = []
        for life_years in (20, 25, 30):
            lost, uplift = ac.lifetime_effect(b, life_years, DISCOUNT)
            parts.append(f"{life_years} years: {lost:.1%} lost, cost +{uplift:.1%}")
        print(f"  {name} ({pct(np.expm1(b))} a year): " + "; ".join(parts))
    print()

    (RESULTS / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
