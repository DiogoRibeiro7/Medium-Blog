"""Every number in the article, printed in the order the article uses them, and the tables behind the figures.

    python engel_numbers.py > output.txt

Reads data/ (written by fetch.py); writes results/*.csv for figures.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engel_core import (
    AMECO_PCPH_EU27,
    MEMBERS,
    NAMES,
    REAL_WAVES,
    cash_shares,
    decompose,
    engel_fit,
    load_ameco_series,
    load_hbs,
    real_spending,
    silc,
    spearman,
)
from jsonstat import read_jsonstat

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "eurostat"
AMECO = HERE / "data" / "ameco" / "ameco0.zip"
RES = HERE / "results"
GOODS_REPORTED = ["food", "housing", "rent", "energy", "transport", "comms"]
LABEL = {
    "food": "food and non-alcoholic drink",
    "housing": "housing, cash (rent, repairs, water, energy)",
    "rent": "actual rent",
    "energy": "electricity, gas and other fuels",
    "housing_ex_energy": "housing, cash, without energy",
    "transport": "transport",
    "comms": "communications",
}


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def pp(x: float, nd: int = 1) -> str:
    return f"{100 * x:+.{nd}f} pp"


def section(title: str) -> None:
    print()
    print(f"== {title}")


def main() -> None:
    RES.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    # ------------------------------------------------------------------ cells
    deflator = load_ameco_series(AMECO, AMECO_PCPH_EU27)
    cells = cash_shares(load_hbs(DATA))
    cells["x_real"] = real_spending(cells, deflator)
    cells.loc[~cells["time"].isin(REAL_WAVES), "x_real"] = np.nan
    cells["lnx"] = np.log(cells["x_real"])
    cells.to_csv(RES / "cells.csv", index=False)

    section("1. Data")
    print(f"AMECO {AMECO_PCPH_EU27}, EU27 private consumption deflator (2020 = 100): " + ", ".join(f"{t} {deflator[t]:.2f}" for t in REAL_WAVES))
    cov = cells.groupby("time").agg(
        countries=("geo", "nunique"),
        cells=("geo", "size"),
        cash_food=("food", "count"),
        cash_housing=("housing", "count"),
        real_x=("x_real", "count"),
    )
    print("Country-fifth cells by wave (cash basis needs imputed rent; real spending needs a deflator, from 1999):")
    print(cov.to_string())
    print("2020 waves left out because Eurostat repriced the 2015 survey: Cyprus, France, Malta.")

    # ------------------------------------------------------------------ Engel curves
    section("2. Engel curves, pooled, 1999-2020: w = a(wave) + g(country) + b ln x, errors clustered by country")
    real = cells[cells["time"].isin(REAL_WAVES)]
    fits = {g: engel_fit(real, g) for g in [*GOODS_REPORTED, "housing_ex_energy"]}
    rows = []
    for g, f in fits.items():
        print(
            f"{LABEL[g]}: n={f.n} cells, {f.countries} countries, R2={f.r2:.3f}; slope b={f.slope:.4f} (se {f.slope_se:.4f}) per unit of ln x; "
            + "; ".join(f"shift {t} {pp(f.waves[t], 2)} (se {100 * f.waves_se[t]:.2f})" for t in sorted(f.waves) if t != f.base)
        )
        for t in sorted(f.waves):
            rows.append({"good": g, "wave": t, "shift": f.waves[t], "se": f.waves_se[t], "slope": f.slope, "slope_se": f.slope_se})
    pd.DataFrame(rows).to_csv(RES / "wave_shifts.csv", index=False)
    ff, fh = fits["food"], fits["housing"]
    print(f"A doubling of real spending moves the food share by {pp(ff.slope * np.log(2))} and the cash housing share by {pp(fh.slope * np.log(2))}.")
    print(
        f"At the same real spending, 2020 against 1999: food {pp(ff.waves[2020])}, cash housing {pp(fh.waves[2020])}, "
        f"rent {pp(fits['rent'].waves[2020])}, energy {pp(fits['energy'].waves[2020])}, transport {pp(fits['transport'].waves[2020])}, "
        f"communications {pp(fits['comms'].waves[2020], 2)}."
    )
    print(f"2015 against 1999: food {pp(ff.waves[2015])}, cash housing {pp(fh.waves[2015])}.")

    # lines for figure 1: the curve of each wave fitted across countries (no country levels), drawn over the raw cells
    grid = np.linspace(real["lnx"].min(), real["lnx"].max(), 50)
    lines = []
    for g in ["food", "housing"]:
        f = engel_fit(real, g, country_effects=False)
        level = 0.0
        for t in REAL_WAVES:
            for v in grid:
                lines.append({"good": g, "wave": t, "lnx": v, "share": f.intercept + level + f.waves[t] + f.slope * v})
    pd.DataFrame(lines).to_csv(RES / "engel_lines.csv", index=False)

    section("3. Robustness of the shifts (2020 against the base wave)")
    print("Without country levels (pooled across countries):")
    for g in ["food", "housing"]:
        f = engel_fit(real, g, country_effects=False)
        print(f"  {LABEL[g]}: slope {f.slope:.4f}; shift 2020 {pp(f.waves[2020])}, 2015 {pp(f.waves[2015])}")
    print("With a quadratic term in ln x:")
    for g in ["food", "housing"]:
        f = engel_fit(real, g, quadratic=True)
        print(f"  {LABEL[g]}: slope {f.slope:.4f}, curvature {f.curvature:.4f}; shift 2020 {pp(f.waves[2020])}, 2015 {pp(f.waves[2015])}")
    present = real.dropna(subset=["food", "housing", "lnx"]).groupby("geo")["time"].apply(lambda s: set(s))
    balanced = [c for c, s in present.items() if {2005, 2010, 2015, 2020} <= s]
    bal = real[real["geo"].isin(balanced) & real["time"].isin([2005, 2010, 2015, 2020])]
    print(f"Balanced panel, 2005-2020, the {len(balanced)} countries with all four waves ({', '.join(balanced)}):")
    for g in ["food", "housing", "rent", "energy"]:
        f = engel_fit(bal, g)
        print(
            f"  {LABEL[g]}: slope {f.slope:.4f}; shift 2020 against 2005 {pp(f.waves[2020])} (se {100 * f.waves_se[2020]:.2f}), 2015 {pp(f.waves[2015])}"
        )
    late = real[real["time"] >= 2005]
    print(f"All countries, 2005-2020 (the 1999 wave left out), base 2005, {late['geo'].nunique()} countries:")
    for g in ["food", "housing", "rent", "energy"]:
        f = engel_fit(late, g)
        print(
            f"  {LABEL[g]}: slope {f.slope:.4f}; shift 2020 against 2005 {pp(f.waves[2020])} (se {100 * f.waves_se[2020]:.2f}), 2015 {pp(f.waves[2015])}"
        )
    odd = real[~((real["time"] == 1999) & real["geo"].isin(["IE", "IT"]))]
    print("Without the 1999 surveys of Ireland and Italy (their poorest fifth's spending doubles or falls by a third between neighbouring waves):")
    for g in ["food", "housing"]:
        f = engel_fit(odd, g)
        print(f"  {LABEL[g]}: slope {f.slope:.4f}; shift 2020 {pp(f.waves[2020])}, 2015 {pp(f.waves[2015])}")
    print("Housing without energy (rent, repairs, water), pooled 1999-2020: " + f"shift 2020 {pp(fits['housing_ex_energy'].waves[2020])}")
    print("Leave one country out, 1999-2020, range of the 2020 shift:")
    for g in ["food", "housing"]:
        vals = [engel_fit(real[real["geo"] != c], g).waves[2020] for c in sorted(real["geo"].unique())]
        print(f"  {LABEL[g]}: {pp(min(vals))} to {pp(max(vals))}")

    # ------------------------------------------------------------------ the poorest fifth, all waves
    section("4. The poorest fifth in every wave, cash basis")
    q1 = cells[(cells["fifth"] == "QU1")].dropna(subset=["food", "housing"]).copy()
    q1["housing_over_food"] = q1["housing"] > q1["food"]
    by_wave = q1.groupby("time").agg(countries=("geo", "size"), housing_above_food=("housing_over_food", "sum"))
    print("Countries where the poorest fifth spent more on cash housing than on food:")
    print(by_wave.to_string())
    first = q1.sort_values("time").groupby("geo").first()
    last = q1.sort_values("time").groupby("geo").last()
    paths = pd.DataFrame(
        {
            "t0": first["time"],
            "t1": last["time"],
            "food0": first["food"],
            "food1": last["food"],
            "housing0": first["housing"],
            "housing1": last["housing"],
        }
    )
    paths = paths[paths["t0"] < paths["t1"]]
    paths["multiplier0"] = 1 / paths["food0"]
    paths["multiplier1"] = 1 / paths["food1"]
    paths["name"] = [NAMES[c] for c in paths.index]
    paths.to_csv(RES / "poorest_fifth_paths.csv", index_label="geo")
    print(f"Countries with at least two waves: {len(paths)}")
    print(
        f"Food share of the poorest fifth fell in {(paths.food1 < paths.food0).sum()}; cash housing share rose in {(paths.housing1 > paths.housing0).sum()}; "
        f"housing above food in the first wave {(paths.housing0 > paths.food0).sum()}, in the last {(paths.housing1 > paths.food1).sum()}."
    )
    print(
        f"Food multiplier (1 / food share) of the poorest fifth: median {paths.multiplier0.median():.2f} in the first wave, {paths.multiplier1.median():.2f} in the last; "
        f"it rose in {(paths.multiplier1 > paths.multiplier0).sum()} of {len(paths)}."
    )
    keep = ["t0", "t1", "food0", "food1", "housing0", "housing1", "multiplier0", "multiplier1"]
    show = paths[keep].copy()
    for c in ["food0", "food1", "housing0", "housing1"]:
        show[c] = (100 * show[c]).round(1)
    print(show.round(2).sort_values("multiplier1").to_string())
    lastq = q1.sort_values("time").groupby("geo").last()
    clothing = lastq["CP03"] / lastq["cash_total"]
    transport = lastq["CP07"] / lastq["cash_total"]
    print(
        f"For scale, the poorest fifth's last wave: clothing and footwear median {pct(clothing.median())}, transport median {pct(transport.median())}, "
        f"communications median {pct((lastq['CP08'] / lastq['cash_total']).median())}."
    )
    old = paths[paths["t0"] <= 1994]
    print(
        f"Countries surveyed in 1988 or 1994 ({len(old)}): median food share of the poorest fifth {pct(old.food0.median())} then, "
        f"{pct(old.food1.median())} in their last wave; median multiplier {old.multiplier0.median():.2f} to {old.multiplier1.median():.2f}."
    )
    # A line set at the first wave as food times its first-wave multiplier, applied to the last wave's budget: the share
    # of the last wave's cash budget it would cover is m0 / m1 = food1 / food0.
    paths["coverage"] = paths["multiplier0"] / paths["multiplier1"]
    print(
        "A food-times-multiplier line fixed at the first wave would cover, at the last wave, a median "
        f"{pct(paths.coverage.median())} of the poorest fifth's cash budget (range {pct(paths.coverage.min())} to {pct(paths.coverage.max())}); "
        f"below 80% in {(paths.coverage < 0.8).sum()} countries."
    )
    for c in ["PT", "ES", "IE", "EL", "DE", "NL"]:
        if c in paths.index:
            r = paths.loc[c]
            print(
                f"  {NAMES[c]} {int(r.t0)}->{int(r.t1)}: food {pct(r.food0)} -> {pct(r.food1)}, cash housing {pct(r.housing0)} -> {pct(r.housing1)}, "
                f"multiplier {r.multiplier0:.2f} -> {r.multiplier1:.2f}"
            )

    # ------------------------------------------------------------------ decomposition
    section("5. Poorest fifth, first wave from 2005 to last: move along the curve against shift of the curve (1999-2020 fit)")
    q1r = cells[(cells["fifth"] == "QU1") & (cells["time"] >= 2005)].dropna(subset=["food", "housing", "lnx"])
    dec = []
    for c, d in q1r.groupby("geo"):
        d = d.sort_values("time")
        if len(d) < 2:
            continue
        a, b = d.iloc[0], d.iloc[-1]
        row = {"geo": c, "t0": int(a.time), "t1": int(b.time), "real_growth": float(np.exp(b.lnx - a.lnx) - 1)}
        for g in ["food", "housing"]:
            parts = decompose(a[g], b[g], a.lnx, b.lnx, fits[g], int(a.time), int(b.time))
            row.update({f"{g}_{k}": v for k, v in parts.items()})
        dec.append(row)
    dec = pd.DataFrame(dec).set_index("geo")
    dec.to_csv(RES / "decomposition.csv")
    print(f"Countries: {len(dec)}; median real growth of the poorest fifth's cash spending per adult equivalent {pct(dec.real_growth.median())}")
    for g in ["food", "housing"]:
        print(
            f"{LABEL[g]}: median change {pp(dec[f'{g}_change'].median())}; median along the curve {pp(dec[f'{g}_along'].median())}; "
            f"median shift {pp(dec[f'{g}_shift'].median())}; median rest {pp(dec[f'{g}_rest'].median())}"
        )
    fell = dec[dec["food_change"] < 0]
    share_along = (fell["food_along"] / fell["food_change"]).clip(lower=0)
    print(
        f"Where the food share fell ({len(fell)} countries), richer households explain a median {pct(share_along.median(), 0)} of the fall; "
        f"the shift of the curve explains a median {pct((fell['food_shift'] / fell['food_change']).median(), 0)}."
    )
    rose = dec[dec["housing_change"] > 0]
    print(
        f"Where the cash housing share rose ({len(rose)} countries), richer households predict a median {pp(rose['housing_along'].median())} "
        f"(a fall), the shift a median {pp(rose['housing_shift'].median())}."
    )
    print(dec.round(3).to_string())

    # ------------------------------------------------------------------ rent: quantity against price
    section("6. Rent and energy of the poorest fifth: change in the budget share against change in the relative price")
    h = read_jsonstat(DATA / "prc_hicp_aind.json")
    h = h[h["unit"] == "INX_A_AVG"].pivot_table(index=["geo", "time"], columns="coicop", values="value")
    q1p = cells[(cells["fifth"] == "QU1") & cells["time"].isin(REAL_WAVES)].dropna(subset=["rent", "energy"])
    rows = []
    for c, d in q1p.groupby("geo"):
        d = d.sort_values("time")
        if len(d) < 2:
            continue
        a, b = d.iloc[0], d.iloc[-1]
        t0, t1 = int(a.time), int(b.time)
        if (c, t0) not in h.index or (c, t1) not in h.index:
            continue

        def rel(code: str, c: str = c, t0: int = t0, t1: int = t1) -> float:
            return float((h.loc[(c, t1), code] / h.loc[(c, t1), "CP00"]) / (h.loc[(c, t0), code] / h.loc[(c, t0), "CP00"]))

        rows.append(
            {
                "geo": c,
                "t0": t0,
                "t1": t1,
                "rent0": a.rent,
                "rent1": b.rent,
                "rent_share_ratio": b.rent / a.rent,
                "rent_rel_price": rel("CP041"),
                "energy0": a.energy,
                "energy1": b.energy,
                "energy_share_ratio": b.energy / a.energy,
                "energy_rel_price": rel("CP045"),
                "food_share_ratio": b.food / a.food,
                "food_rel_price": rel("CP01"),
            }
        )
    rp = pd.DataFrame(rows).set_index("geo")
    rp["name"] = [NAMES[c] for c in rp.index]
    rp.to_csv(RES / "rent_quantity_price.csv")
    print(f"Countries: {len(rp)}")
    print(
        f"Rent: the poorest fifth's share grew more than the relative price of rent in {(rp.rent_share_ratio > rp.rent_rel_price).sum()} of {len(rp)}; "
        f"median share ratio {rp.rent_share_ratio.median():.2f}, median relative-price ratio {rp.rent_rel_price.median():.2f}."
    )
    implied = rp.rent_share_ratio / rp.rent_rel_price
    print(
        f"Median change in the implied quantity of rent (share ratio over price ratio) {implied.median():.2f}; above 1.5 in {(implied > 1.5).sum()} countries."
    )
    print(
        f"Energy: share grew more than relative price in {(rp.energy_share_ratio > rp.energy_rel_price).sum()} of {len(rp)}; "
        f"median share ratio {rp.energy_share_ratio.median():.2f}, median relative-price ratio {rp.energy_rel_price.median():.2f}."
    )
    hu = rp.loc["HU"]
    print(
        f"Hungary {int(hu.t0)}-{int(hu.t1)}: energy share of the poorest fifth {pct(hu.energy0)} -> {pct(hu.energy1)}, "
        f"relative price of household energy x{hu.energy_rel_price:.2f}."
    )
    print(
        f"Food: share fell while the relative price rose in {((rp.food_share_ratio < 1) & (rp.food_rel_price > 1)).sum()} of {len(rp)}; "
        f"median share ratio {rp.food_share_ratio.median():.2f}, median relative-price ratio {rp.food_rel_price.median():.2f}."
    )
    show = rp[["t0", "t1", "rent0", "rent1", "rent_share_ratio", "rent_rel_price", "energy_share_ratio", "energy_rel_price"]].copy()
    show["rent0"] = (100 * show["rent0"]).round(1)
    show["rent1"] = (100 * show["rent1"]).round(1)
    print(show.round(2).sort_values("rent_share_ratio").to_string())

    # ------------------------------------------------------------------ HICP weights
    section("7. The price index's weights against the poorest fifth's budget (same year)")
    wts = read_jsonstat(DATA / "prc_hicp_inw.json").pivot_table(index=["geo", "time"], columns="coicop", values="value") / 1000
    eu = wts.loc["EU27_2020"]
    print(
        "EU27 HICP weights 2025: "
        + f"food {pct(eu.loc[2025, 'CP01'])}, housing and energy {pct(eu.loc[2025, 'CP04'])}, actual rent {pct(eu.loc[2025, 'CP041'])}, "
        + f"energy {pct(eu.loc[2025, 'CP045'])}; imputed rent is not in the HICP."
    )
    rows = []
    for c in MEMBERS:
        d = q1[(q1["geo"] == c) & q1["time"].isin([2015, 2020])].dropna(subset=["rent"]).sort_values("time")
        if d.empty or (c, int(d.iloc[-1].time)) not in wts.index:
            continue
        b = d.iloc[-1]
        w = wts.loc[(c, int(b.time))]
        rows.append({"geo": c, "wave": int(b.time), "q1_rent": b.rent, "hicp_rent": w["CP041"], "q1_food": b.food, "hicp_food": w["CP01"]})
    hw = pd.DataFrame(rows).set_index("geo")
    hw.to_csv(RES / "hicp_weights.csv")
    print(
        f"Countries: {len(hw)}. The poorest fifth's cash rent share exceeds the HICP weight of rent in {(hw.q1_rent > hw.hicp_rent).sum()}; "
        f"median ratio {(hw.q1_rent / hw.hicp_rent).median():.2f}. Its food share exceeds the HICP weight of food in {(hw.q1_food > hw.hicp_food).sum()}; "
        f"median ratio {(hw.q1_food / hw.hicp_food).median():.2f}."
    )

    # ------------------------------------------------------------------ EU-SILC: poverty after housing costs
    section("8. EU-SILC: poverty before and after housing costs (threshold 60% of the median, before housing costs)")
    arop = silc(DATA, "ilc_li02", statinfo="MED_EI", unit="PC", rskpovth="B_60", age="TOTAL", sex="T").pivot_table(
        index="geo", columns="time", values="value"
    )
    ahc = silc(DATA, "ilc_li45", unit="PC", age="TOTAL", sex="T").pivot_table(index="geo", columns="time", values="value")
    for t in [2015, 2020, 2025]:
        print(
            f"EU27 {t}: before housing costs {arop.loc['EU27_2020', t]:.1f}%, after {ahc.loc['EU27_2020', t]:.1f}%, gap {ahc.loc['EU27_2020', t] - arop.loc['EU27_2020', t]:.1f} points"
        )
    pv = pd.DataFrame({"before": arop[2025], "after": ahc[2025]}).loc[MEMBERS].dropna()
    pv["rank_before"] = pv["before"].rank(method="min")
    pv["rank_after"] = pv["after"].rank(method="min")
    pv["gap"] = pv["after"] - pv["before"]
    pv["name"] = [NAMES[c] for c in pv.index]
    pv.to_csv(RES / "poverty_before_after.csv")
    print(
        f"2025, {len(pv)} member states: Spearman rank correlation {spearman(pv.before, pv.after):.2f}; gap median {pv.gap.median():.1f} points, range {pv.gap.min():.1f} to {pv.gap.max():.1f}"
    )
    mv = (pv["rank_after"] - pv["rank_before"]).sort_values()
    print(f"Moved 10 or more places: {(mv.abs() >= 10).sum()} countries")
    print(pv.sort_values("gap")[["before", "after", "gap", "rank_before", "rank_after"]].to_string())

    section("9. EU-SILC: housing costs of people below the poverty line")
    mded = silc(DATA, "ilc_mded01", unit="PC", hhcomp="TOTAL").pivot_table(index=["geo", "rskpovth"], columns="time", values="value")
    over = silc(DATA, "ilc_lvho07a", unit="PC", age="TOTAL", sex="T").pivot_table(index=["geo", "rskpovth"], columns="time", values="value")
    years = [2010, 2013, 2015, 2019, 2021, 2023, 2025]
    print(
        "EU27, housing costs as a share of disposable income, below / above the line: "
        + "; ".join(f"{t} {mded.loc[('EU27_2020', 'B_60'), t]:.1f} / {mded.loc[('EU27_2020', 'A_60'), t]:.1f}" for t in years)
    )
    print(
        "EU27, overburden rate (costs above 40% of income), below the line: "
        + "; ".join(f"{t} {over.loc[('EU27_2020', 'B_60'), t]:.1f}" for t in years)
    )
    b25 = mded.xs("B_60", level="rskpovth")[2025].loc[MEMBERS].dropna()
    print(
        f"2025, below the line: housing cost share median {b25.median():.1f}%, range {b25.min():.1f}% ({NAMES[b25.idxmin()]}) to {b25.max():.1f}% ({NAMES[b25.idxmax()]})"
    )
    mt = mded.xs("B_60", level="rskpovth").loc[MEMBERS]
    up = (mt[2025] - mt[2010]).dropna()
    print(f"Change 2010 to 2025 below the line: rose in {(up > 0).sum()} of {len(up)} member states, median {up.median():+.1f} points")

    tenure = silc(DATA, "ilc_lvho02", unit="PC", hhcomp="TOTAL").pivot_table(index=["geo", "rskpovth", "tenure"], columns="time", values="value")
    for c in ["EU27_2020", "ES", "IE", "PT"]:
        r = tenure.loc[(c, "B_60", "RENT_MKT")]
        print(f"Below the line renting at market price, {NAMES[c]}: 2010 {r[2010]:.1f}%, 2025 {r[2025]:.1f}%")
    rent25 = tenure.xs(("B_60", "RENT_MKT"), level=["rskpovth", "tenure"])[2025].loc[MEMBERS]
    print(
        f"2025: rank correlation across member states between the share below the line renting at market price and the gap between "
        f"poverty after and before housing costs {spearman(rent25, pv['gap']):.2f}; renting at market price below the line "
        f"Denmark {rent25['DK']:.1f}%, Germany {rent25['DE']:.1f}%, Sweden {rent25['SE']:.1f}%, Croatia {rent25['HR']:.1f}%, "
        f"Slovakia {rent25['SK']:.1f}%, Hungary {rent25['HU']:.1f}%."
    )

    # ------------------------------------------------------------------ EU-SILC: deprivation items
    section("10. EU-SILC: items people below the poverty line cannot afford, 2025")
    items = {
        "meal": ("ilc_mdes03", {"hhcomp": "TOTAL"}),
        "warm": ("ilc_mdes01", {"hhcomp": "TOTAL"}),
        "arrears_utilities": ("ilc_mdes07", {"hhcomp": "TOTAL"}),
        "arrears_rent_mortgage": ("ilc_mdes06", {"hhcomp": "TOTAL"}),
        "clothes": ("ilc_mddu06a", {"age": "Y_GE16", "sex": "T"}),
        "social": ("ilc_mdes10a", {"age": "Y_GE16", "sex": "T"}),
        "internet": ("ilc_mddu07a", {"age": "Y_GE16", "sex": "T"}),
        "unexpected": ("ilc_mdes04", {"hhcomp": "TOTAL"}),
    }
    series = {}
    for k, (ds, sel) in items.items():
        d = silc(DATA, ds, unit="PC", rskpovth="B_60", **sel)
        series[k] = d.pivot_table(index="geo", columns="time", values="value")
    dep = pd.DataFrame({k: v[2025] for k, v in series.items()})
    dep["name"] = [NAMES[c] for c in dep.index]
    dep.to_csv(RES / "deprivation_2025.csv")
    eu = dep.loc["EU27_2020"]
    print("EU27 2025, below the line: " + "; ".join(f"{k} {eu[k]:.1f}%" for k in items))
    m = dep.loc[MEMBERS]
    housing_items = ["warm", "arrears_utilities", "arrears_rent_mortgage"]
    needs = ["meal", "warm", "arrears_utilities", "arrears_rent_mortgage", "clothes", "social", "internet"]
    print(f"Cannot keep the home warm more often than cannot afford the meal: {(m.warm > m.meal).sum()} of {len(m)}")
    print(
        f"At least one housing item (warmth, utility arrears, rent or mortgage arrears) above the meal item: {(m[housing_items].max(axis=1) > m.meal).sum()} of {len(m)}"
    )
    top = m[needs].idxmax(axis=1).value_counts()
    print("Most common of the seven items (unexpected expense left out): " + ", ".join(f"{k} {v}" for k, v in top.items()))
    print(
        f"Meal item: median {m.meal.median():.1f}%, range {m.meal.min():.1f}% ({NAMES[m.meal.idxmin()]}) to {m.meal.max():.1f}% ({NAMES[m.meal.idxmax()]})"
    )
    print(
        f"Warmth item: median {m.warm.median():.1f}%, range {m.warm.min():.1f}% ({NAMES[m.warm.idxmin()]}) to {m.warm.max():.1f}% ({NAMES[m.warm.idxmax()]})"
    )
    print(
        "EU27 below the line, 2015 -> 2025: "
        + "; ".join(f"{k} {series[k].loc['EU27_2020', 2015]:.1f} -> {series[k].loc['EU27_2020', 2025]:.1f}" for k in items)
    )
    print(
        "EU27 below the line, the energy year 2022 -> 2023 -> 2025: "
        + "; ".join(
            f"{k} {series[k].loc['EU27_2020', 2022]:.1f} -> {series[k].loc['EU27_2020', 2023]:.1f} -> {series[k].loc['EU27_2020', 2025]:.1f}"
            for k in ["meal", "warm", "arrears_utilities"]
        )
    )
    print(m[needs].round(1).sort_values("meal").to_string())


if __name__ == "__main__":
    main()
