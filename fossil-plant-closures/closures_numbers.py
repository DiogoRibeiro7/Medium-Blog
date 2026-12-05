"""Every number in the article, in order: data, left truncation, closure rates by age and by calendar year, hazard
models, routes out of the fleet, and what recent closure rates imply for the units still running.

    python closures_numbers.py > output.txt

Writes results/results.json for figures.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import closures_core as cc
import panels

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MIN_MW = 25.0
FROM_AGE = 40
MIN_UNITS = 30  # gas technologies with fewer units of 25 MW or more are not shown
BANDS = [(20, 29), (30, 39), (40, 49), (50, 59), (60, 200)]


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def ages(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (x.entry - x.born).to_numpy(), (x.exit - x.born).to_numpy()


def km(x: pd.DataFrame, closed: np.ndarray | None = None, weighted: bool = False) -> pd.DataFrame:
    ea, xa = ages(x)
    ev = (x.event > 0).astype(int).to_numpy() if closed is None else closed
    return cc.product_limit(ea, xa, ev, x.mw.to_numpy() if weighted else None)


def band_rates(x: pd.DataFrame, weighted: bool = False) -> dict[str, tuple[float, float, float]]:
    """Closures per unit-year (or per MW-year) in each age band, with the closures and the unit-years behind it."""
    t = km(x, weighted=weighted)
    out = {}
    for lo, hi in BANDS:
        s = t[(t.age >= lo) & (t.age <= hi)]
        n, c = float(s.at_risk.sum()), float(s.closed.sum())
        out[f"{lo}+" if hi > 100 else f"{lo}-{hi}"] = (c / n if n else np.nan, c, n)
    return out


def from_age(x: pd.DataFrame, weighted: bool = False) -> tuple[float, float, float]:
    """Median age at closure, and the shares still open at 60 and 70, for units open at FROM_AGE."""
    c = cc.conditional(km(x, weighted=weighted), FROM_AGE)
    return cc.median_age(c), cc.surv_at(c, 60), cc.surv_at(c, 70)


def describe_fleet(label: str, x: pd.DataFrame) -> None:
    ea, _ = ages(x)
    print(
        f"  {label}: {len(x)} units, {x.mw.sum() / 1000:.1f} GW; built {x.born.min()}-{x.born.max()} (median"
        f" {x.born.median():.0f}); closed in the window {int((x.event > 0).sum())}"
        f" ({x.mw[x.event > 0].sum() / 1000:.1f} GW); median age on entering the window {np.median(ea):.0f}"
    )


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    res: dict = {}
    print("FOSSIL-PLANT CLOSURES: US GENERATORS AND GERMAN UNITS, CLOSURES IN 2012-2025")
    print()

    print("1. DATA")
    log_us: list[str] = []
    us_all = panels.united_states(log_us)
    print("\n".join(log_us))
    log_de: list[str] = []
    de_all = panels.germany(log_de)
    print("\n".join(log_de))
    us = us_all[us_all.mw >= MIN_MW]
    de = de_all[de_all.mw >= MIN_MW]
    print(f"  units of {MIN_MW:.0f} MW or more kept: US {len(us)} of {len(us_all)}, Germany {len(de)} of {len(de_all)}")
    usc, dec = us[us.fuel == "coal"], de[de.fuel == "coal"]
    hard, lig = dec[dec.coal_kind == "hard coal"], dec[dec.coal_kind == "lignite"]
    describe_fleet("US coal", usc)
    describe_fleet("German hard coal", hard)
    describe_fleet("German lignite", lig)
    for country, x in (("US", us), ("German", de)):
        for tech, g in x[x.fuel == "gas"].groupby("tech"):
            if len(g) >= MIN_UNITS and tech != "other gas":
                describe_fleet(f"{country} gas, {tech}", g)
    ev = usc.event.value_counts()
    conv_gas = int(((usc.event == panels.CONVERTED) & (usc.conv_fuel == "NG")).sum())
    print(
        f"  US coal ways out: retired {ev.get(panels.RETIRED, 0)}, converted to another fuel"
        f" {ev.get(panels.CONVERTED, 0)} (to gas {conv_gas}), vanished from the files {ev.get(panels.VANISHED, 0)},"
        f" open at the end of 2025 {ev.get(panels.OPEN, 0)}"
    )
    ev = dec.event.value_counts()
    print(
        f"  German coal ways out: coal phase-out law (KVBG) {ev.get(panels.KVBG, 0)}, closure notified under"
        f" § 13b EnWG {ev.get(panels.ENWG_13B, 0)}, other final closure {ev.get(panels.OTHER, 0)},"
        f" open, in reserve or temporarily closed at the end of 2025 {ev.get(panels.OPEN, 0)}"
    )
    n, n25, mw, mw25 = panels.retirements_missing_from_last_file(us)
    print(
        f"  US coal retirements 2012-2025 found in the annual files: {n} units, {mw / 1000:.1f} GW; listed in the"
        f" 2025 file alone: {n25} units, {mw25 / 1000:.1f} GW ({pct(1 - n25 / n)} of units, {pct(1 - mw25 / mw)} of"
        " capacity missing)"
    )
    res["missing"] = panels.missing_by_year(us)
    sample = usc.sample(n=min(260, len(usc)), random_state=20261205).sort_values("born")
    res["lexis"] = {
        "born": sample.born.tolist(), "exit": sample.exit.tolist(), "closed": (sample.event > 0).astype(int).tolist()
    }  # fmt: skip
    print()

    print("2. LEFT TRUNCATION")
    units, truth = cc.simulate_fleet(20000, 3.0, 50.0, 1930, 2020, panels.WINDOW, seed=20261205)
    ea, xa = ages(units)
    t_ok = cc.product_limit(ea, xa, units.event.to_numpy())
    t_naive = cc.product_limit(np.ones_like(ea), xa, units.event.to_numpy())
    true_median = int(np.argmax(truth <= 0.5))
    print(
        f"  simulated fleet (Weibull lifetimes, true median {true_median} years, seen only in 2012-2025):"
        f" median with delayed entry {cc.median_age(t_ok):.0f}, ignoring it {cc.median_age(t_naive):.0f};"
        f" share open at 60: true {truth[60]:.3f}, delayed entry {cc.surv_at(t_ok, 60):.3f}, ignoring it"
        f" {cc.surv_at(t_naive, 60):.3f}"
    )
    res["sim"] = {
        "age": list(range(0, 101)),
        "truth": truth[:101].round(5).tolist(),
        "ok": [round(cc.surv_at(t_ok, a), 5) for a in range(0, 101)],
        "naive": [round(cc.surv_at(t_naive, a), 5) for a in range(0, 101)],
    }
    for label, x in (("US coal", usc), ("German coal", dec)):
        ea, xa = ages(x)
        closed = (x.event > 0).astype(int).to_numpy()
        ok = cc.conditional(cc.product_limit(ea, xa, closed), FROM_AGE)
        naive = cc.conditional(cc.product_limit(np.ones_like(ea), xa, closed), FROM_AGE)
        print(
            f"  {label}, open at {FROM_AGE}: median age at closure {cc.median_age(ok):.0f} with delayed entry,"
            f" {cc.median_age(naive):.0f} ignoring it; open at 60: {pct(cc.surv_at(ok, 60))} against"
            f" {pct(cc.surv_at(naive, 60))}"
        )
        res[f"{label}_trunc"] = {
            "age": ok.age.tolist(),
            "ok": ok.surv.round(5).tolist(),
            "naive": naive.set_index("age").surv.reindex(ok.age).ffill().round(5).tolist(),
        }
    print()

    print("3. CLOSURE RATES BY AGE (closures per unit-year, and per MW-year, in 2012-2025)")
    fleets = {"US coal": usc, "German hard coal": hard, "German lignite": lig}
    for country, x in (("US", us), ("German", de)):
        for tech, g in x[x.fuel == "gas"].groupby("tech"):
            if len(g) >= MIN_UNITS and tech != "other gas":
                fleets[f"{country} gas, {tech}"] = g
    res["bands"] = {}
    for label, x in fleets.items():
        r, rw = band_rates(x), band_rates(x, weighted=True)
        res["bands"][label] = {"units": {k: v[0] for k, v in r.items()}, "mw": {k: v[0] for k, v in rw.items()}}
        print(
            f"  {label}: "
            + "; ".join(
                f"{k} {pct(v[0])} ({v[1]:.0f} of {v[2]:.0f}; {pct(rw[k][0])} of MW)" for k, v in r.items() if v[2] > 0
            )
        )
    for label in ("US coal", "German hard coal", "German lignite"):
        x = fleets[label]
        m, s60, s70 = from_age(x)
        mw_, sw60, sw70 = from_age(x, weighted=True)
        print(
            f"  {label}, open at {FROM_AGE}: median age at closure {m:.0f} (capacity {mw_:.0f}); open at 60"
            f" {pct(s60)} ({pct(sw60)} of MW), at 70 {pct(s70)} ({pct(sw70)} of MW)"
        )
    res["curves"] = {}
    for label in ("US coal", "German hard coal", "German lignite"):
        c = cc.conditional(km(fleets[label]), FROM_AGE)
        res["curves"][label] = {"age": c.age.tolist(), "surv": c.surv.round(5).tolist(), "se": c.se.round(5).tolist()}
    print()

    print("4. CLOSURE RATES BY CALENDAR YEAR")
    res["years"] = {}
    for label, x in (("US coal", usc), ("German coal", dec)):
        uy = cc.unit_years(x)
        g = uy.groupby("year").agg(n=("closed", "size"), c=("closed", "sum"), mw=("mw", "sum"))
        g["cmw"] = uy[uy.closed == 1].groupby("year").mw.sum().reindex(g.index).fillna(0)
        g["rate"], g["rate_mw"] = g.c / g.n, g.cmw / g.mw
        res["years"][label] = {
            "year": g.index.tolist(), "rate": g.rate.round(5).tolist(), "rate_mw": g.rate_mw.round(5).tolist()
        }  # fmt: skip
        print(
            f"  {label}: "
            + "; ".join(f"{y} {pct(r)} ({pct(m)} of MW)" for y, r, m in zip(g.index, g.rate, g.rate_mw, strict=True))
        )
    print()

    print("5. HAZARD MODELS (log hazard ratios; age bands and calendar years in the discrete-time model)")
    us_x = usc.assign(bituminous=(usc.coal_rank == "bituminous").astype(int))
    de_x = dec.assign(lignite=(dec.coal_kind == "lignite").astype(int))
    for label, x, covs in (
        ("US coal", us_x, ["log_mw", "bituminous"]),
        ("German coal", de_x, ["log_mw", "lignite", "chp"]),
    ):
        uy = cc.unit_years(x).assign(age_band=lambda d: (d.age // 10).clip(2, 7) * 10)
        f = cc.discrete_hazard(uy, "closed ~ C(age_band) + C(year) + " + " + ".join(covs))
        cox = cc.cox_left_truncated(x, covs)
        print(
            f"  {label}: {f.n_obs} unit-years, {f.n_closed} closures; Cox {cox.n_units} units, {cox.n_closed} closures"
        )
        for c in covs:
            scale, what = (np.log(2), "per doubling of capacity") if c == "log_mw" else (1.0, "yes vs no")
            ph = cox.ph_test.set_index("covariate").loc[c]
            print(
                f"    {c} ({what}): hazard ratio {np.exp(scale * f.params[c]):.2f} (se of log {scale * f.bse[c]:.2f})"
                f" discrete-time; {np.exp(scale * cox.params[c]):.2f} (se {scale * cox.bse[c]:.2f}) Cox;"
                f" proportional-hazards check rho {ph.rho:+.2f} (p {ph.p:.2f})"
            )
        yr = f.params.filter(like="C(year)")
        top = yr.sort_values(ascending=False).head(3)
        print(
            "    largest year effects against 2012: "
            + "; ".join(f"{k[-5:-1]} x{np.exp(v):.2f} (se of log {f.bse[k]:.2f})" for k, v in top.items())
        )
    print()

    print(f"6. ROUTES OUT OF THE FLEET (cumulative incidence for units open at {FROM_AGE})")
    res["routes"] = {}
    for label, x, causes, names in (
        ("US coal", usc, (panels.RETIRED, panels.CONVERTED, panels.VANISHED), ("retired", "converted", "vanished")),
        ("German coal", dec, (panels.KVBG, panels.ENWG_13B, panels.OTHER), ("KVBG", "13b EnWG", "other")),
    ):
        ea, xa = ages(x)
        keep = xa >= FROM_AGE
        ci = cc.cumulative_incidence(np.maximum(ea[keep], FROM_AGE), xa[keep], x.event.to_numpy()[keep], causes)
        res["routes"][label] = {
            "age": ci.age.tolist(),
            **{n: ci[f"cif_{k}"].round(5).tolist() for k, n in zip(causes, names, strict=True)},
        }
        for a in (60, 70):
            row = ci[ci.age <= a].iloc[-1]
            print(
                f"  {label}, by age {a}: "
                + "; ".join(f"{n} {pct(row[f'cif_{k}'])}" for k, n in zip(causes, names, strict=True))
                + f"; still open {pct(row.surv)}"
            )
    print()

    print("7. WHAT 2012-2025 CLOSURE RATES IMPLY FOR THE UNITS STILL OPEN")
    outlook = panels.us_open_coal(usc)
    rates = {}
    for label, years in (("2012-2025", (2012, 2025)), ("2021-2025", (2021, 2025))):
        uy = cc.unit_years(usc)
        uy = uy[uy.year.between(*years)]
        g = (
            uy.assign(band=(uy.age // 5) * 5)
            .groupby("band")[["mw", "closed"]]
            .apply(lambda d: float((d.mw * d.closed).sum() / d.mw.sum()))
        )
        rates[label] = pd.Series({a: float(g.get((a // 5) * 5, g.iloc[-1])) for a in range(0, 121)})
    total = outlook.mw.sum()
    print(
        f"  US coal units of {MIN_MW:.0f} MW or more open at the end of 2025: {len(outlook)}, {total / 1000:.1f} GW,"
        f" median age {outlook.age.median():.0f}; with a planned retirement year: {outlook.planned.notna().sum()}"
        f" units, {outlook.mw[outlook.planned.notna()].sum() / 1000:.1f} GW"
    )
    res["outlook_us"] = {"year": list(range(2026, 2036))}
    res["outlook_us"]["announced"] = [float(outlook.mw[outlook.planned <= y].sum() / total) for y in range(2026, 2036)]
    for label, r in rates.items():
        res["outlook_us"][label] = [
            float((cc.closure_probability(r, outlook.age.to_numpy(), y - 2025) * outlook.mw).sum() / total)
            for y in range(2026, 2036)
        ]
    for y in (2030, 2035):
        i = y - 2026
        print(
            f"  share of that capacity closed by {y}: announced {pct(res['outlook_us']['announced'][i])}; at"
            f" 2012-2025 rates {pct(res['outlook_us']['2012-2025'][i])}; at 2021-2025 rates"
            f" {pct(res['outlook_us']['2021-2025'][i])}"
        )
    de_open = dec[dec.event == panels.OPEN].assign(age=lambda d: panels.WINDOW[1] - d.born)
    uy = cc.unit_years(dec)
    g = (
        uy.assign(band=(uy.age // 5) * 5)
        .groupby("band")[["mw", "closed"]]
        .apply(lambda d: float((d.mw * d.closed).sum() / d.mw.sum()))
    )
    r_de = pd.Series({a: float(g.get((a // 5) * 5, g.iloc[-1])) for a in range(0, 121)})
    tot_de = de_open.mw.sum()
    res["outlook_de"] = {
        "year": list(range(2026, 2039)),
        "2012-2025": [
            float((cc.closure_probability(r_de, de_open.age.to_numpy(), y - 2025) * de_open.mw).sum() / tot_de)
            for y in range(2026, 2039)
        ],
    }
    print(
        f"  German coal units of {MIN_MW:.0f} MW or more open (including reserves) at the end of 2025: {len(de_open)},"
        f" {tot_de / 1000:.1f} GW, median age {de_open.age.median():.0f}; share closed by 2030 at 2012-2025 rates"
        f" {pct(res['outlook_de']['2012-2025'][4])}, by 2038 {pct(res['outlook_de']['2012-2025'][-1])} (the law"
        " requires all of it by 2038)"
    )
    print()

    (RESULTS / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
