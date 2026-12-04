"""Print every number the article uses (output.txt) and write results/results.json for figures.py.

    python analysis.py > output.txt

Sections:
 1. The chart's numbers: the US/Germany GDP ratio in dollars, at purchasing power standards, per head.
 2. Exact decomposition of the change in the dollar ratio, 1991-2025 (and to the 2026 forecast).
 3. How the decomposition depends on the start year; growth of real GDP per head by period.
 4. Household balance sheets: how much of their income households hold in shares.
 5. Consumption and real share prices: regressions for both countries, with checks.
 6. Valuation against earnings: the US response split into CAPE and ten-year earnings (Shiller).
 7. What the share-price response adds to growth, by period.
 8. Level counterfactuals: the falling saving rate and the rise in valuations, as shares of GDP.
 9. Years of falling share prices: what consumption did against the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import methods
import panel

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

START, END = 1991, 2025
REG_LAST = 2024  # last year with US disposable income in AMECO
MAIN_FIRST = 1982  # first year with German (West German) disposable income growth and its lag
# Published CAPE readings used only as scenario inputs (not in the pinned data): about 40 in late 2026,
# 27.9 as GuruFocus's twenty-year average, 17 as the long-run average since 1871.
CAPE_SCENARIOS = {"late 2026 reading": 40.0, "twenty-year average": 27.9, "long-run average": 17.0}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def lp(x: float) -> str:
    """Log points with sign."""
    return f"{100 * x:+.1f}"


def header(n: int, text: str) -> None:
    print()
    print(f"{n}. {text}")
    print("-" * (len(text) + 3))


def regression_frame(m: pd.DataFrame, annual_sp: pd.DataFrame, area: str, sp_col: str | None = None) -> pd.DataFrame:
    """Growth rates for the consumption regression of one area: dC, dYD, r, r1 (log changes)."""
    a = area.lower()
    sp_col = sp_col or area
    if area == "DEU":
        income = m["deu_disp_income_chained"]
    else:
        income = m["usa_disp_income"]
    df = pd.DataFrame(
        {
            "dC": np.log(m[f"{a}_cons_real"]).diff(),
            "dYD": np.log(income).diff() - np.log(m[f"{a}_cons_deflator"]).diff(),
            "r": np.log(annual_sp[sp_col]).diff(),
        }
    )
    df["r1"] = df["r"].shift(1)
    df["cons_share"] = (m[f"{a}_cons_nominal"] / m[f"{a}_gdp_nominal"]).shift(1)
    return df


def fit(df: pd.DataFrame, first: int, last: int, cols: tuple[str, ...] = ("dYD", "r", "r1"), drop: tuple[int, ...] = ()) -> methods.OLSResult:
    sub = df.loc[first:last, ["dC", *cols]].dropna()
    sub = sub.drop(index=[y for y in drop if y in sub.index])
    return methods.ols_hac(sub["dC"].to_numpy(), sub[list(cols)].to_numpy(), cols, lags=2)


def show(label: str, res: methods.OLSResult, years: str) -> None:
    b_inc, s_inc = res.get("dYD")
    b0, s0 = res.get("r")
    b1, s1 = res.get("r1")
    tot, stot = res.sum_of(("r", "r1"))
    print(
        f"{label} ({years}, n={res.n}): income {b_inc:.3f} (se {s_inc:.3f}); share prices same year {b0:.4f} (se {s0:.4f}), "
        f"previous year {b1:.4f} (se {s1:.4f}); sum {tot:.4f} (se {stot:.4f}, t {tot / stot:.1f}); R2 {res.r2:.2f}"
    )


def main() -> None:
    m = panel.macro()
    mo_sp, an_sp = panel.real_share_prices()
    hh = panel.household()
    sh = panel.shiller_annual()
    out: dict = {}

    print("US and German GDP: what the dollar chart measures")
    print("Inputs: AMECO autumn 2026 (2026-2028 forecasts), OECD share prices and CPI, OECD financial dashboard, Shiller.")

    # 1 ---------------------------------------------------------------------------------------------
    header(1, "The chart's numbers")
    for t in (START, END, 2026):
        tag = " (Commission forecast)" if t >= panel.FIRST_FORECAST_YEAR else ""
        print(
            f"{t}{tag}: US GDP ${m.at[t, 'usa_gdp_nominal'] / 1000:.2f} trillion, Germany ${m.at[t, 'deu_gdp_usd'] / 1000:.2f} trillion "
            f"(EUR {m.at[t, 'deu_gdp_nominal'] / 1000:.2f} trillion at {m.at[t, 'usd_per_deu']:.3f} dollars per euro); "
            f"ratio {m.at[t, 'ratio_usd']:.2f}"
        )
    print(f"Ratio at purchasing power standards: {m.at[START, 'ratio_pps']:.2f} in {START}, {m.at[END, 'ratio_pps']:.2f} in {END}")
    pc0 = m.at[START, "usa_gdp_pc_pps"] / m.at[START, "deu_gdp_pc_pps"]
    pc1 = m.at[END, "usa_gdp_pc_pps"] / m.at[END, "deu_gdp_pc_pps"]
    print(f"GDP per head at purchasing power standards, US / Germany: {pc0:.3f} in {START}, {pc1:.3f} in {END}")
    real_pc_ratio = (m["usa_gdp_real_pc"] / m["deu_gdp_real_pc"]) / (m.at[START, "usa_gdp_real_pc"] / m.at[START, "deu_gdp_real_pc"])
    print(f"Real GDP per head (national constant prices), US relative to Germany, {START} = 1: {real_pc_ratio.loc[END]:.3f} in {END}")
    print(
        f"Population: US {m.at[START, 'usa_population'] / 1000:.1f} million -> {m.at[END, 'usa_population'] / 1000:.1f} million; "
        f"Germany {m.at[START, 'deu_population'] / 1000:.1f} million -> {m.at[END, 'deu_population'] / 1000:.1f} million"
    )
    fx = m.loc[START:END, "usd_per_deu"]
    print(
        f"Dollars per euro (Deutsche Mark in euro units before 1999): {START} {fx.loc[START]:.3f}, low {fx.min():.3f} ({fx.idxmin()}), high {fx.max():.3f} ({fx.idxmax()}), {END} {fx.loc[END]:.3f}"
    )
    r = m.loc[START:END, "ratio_usd"]
    print(f"Dollar ratio range {START}-{END}: low {r.min():.2f} ({r.idxmin()}), high {r.max():.2f} ({r.idxmax()})")
    pps_since = m.loc[2000:2026, "ratio_pps"]
    print(
        f"Ratio at purchasing power standards, 2000-2026: between {pps_since.min():.2f} ({pps_since.idxmin()}) and {pps_since.max():.2f} ({pps_since.idxmax()})"
    )
    print(
        f"Growth {START}-{END}: population x{m.at[END, 'usa_population'] / m.at[START, 'usa_population']:.3f} US, "
        f"x{m.at[END, 'deu_population'] / m.at[START, 'deu_population']:.3f} Germany; GDP deflator x{m.at[END, 'usa_gdp_deflator'] / m.at[START, 'usa_gdp_deflator']:.3f} US, "
        f"x{m.at[END, 'deu_gdp_deflator'] / m.at[START, 'deu_gdp_deflator']:.3f} Germany"
    )
    print("Year by year (dollar ratio, PPS ratio, dollars per euro unit; dollars per Deutsche Mark before 1999):")
    for t in range(START, 2027):
        dm = f", {m.at[t, 'usd_per_deu'] / 1.95583:.3f} per DM" if t < 1999 else ""
        print(f"  {t}: {m.at[t, 'ratio_usd']:.2f}, {m.at[t, 'ratio_pps']:.2f}, {m.at[t, 'usd_per_deu']:.3f}{dm}")
    out["ratios"] = {
        "years": list(range(START, 2027)),
        "usd": m.loc[START:2026, "ratio_usd"].round(4).tolist(),
        "pps": m.loc[START:2026, "ratio_pps"].round(4).tolist(),
        "real_pc_index": real_pc_ratio.loc[START:2026].round(4).tolist(),
        "pc_pps": (m.loc[START:2026, "usa_gdp_pc_pps"] / m.loc[START:2026, "deu_gdp_pc_pps"]).round(4).tolist(),
        "usd_per_eur": m.loc[START:2026, "usd_per_deu"].round(4).tolist(),
        "forecast_from": panel.FIRST_FORECAST_YEAR,
    }

    # 2 ---------------------------------------------------------------------------------------------
    header(2, f"Decomposition of the change in the dollar ratio, {START}-{END}")
    d = methods.ratio_decomposition(m, START, END)
    print(f"Ratio {d['ratio_start']:.2f} -> {d['ratio_end']:.2f}: x{d['ratio_end'] / d['ratio_start']:.2f}, {lp(d['total'])} log points")
    for c in methods.COMPONENTS:
        print(f"  {c:14s} {lp(d[c])} log points, {pct(d[c] / d['total'])} of the change")
    d26 = methods.ratio_decomposition(m, START, 2026)
    print(
        f"To 2026 (forecast): total {lp(d26['total'])}; real per head {lp(d26['real_per_head'])}, population {lp(d26['population'])}, "
        f"prices {lp(d26['prices'])}, exchange rate {lp(d26['exchange_rate'])}"
    )
    path = methods.decomposition_path(m, START, 2026)
    out["path"] = {"years": path.index.tolist(), **{c: path[c].round(5).tolist() for c in (*methods.COMPONENTS, "total")}}

    # 3 ---------------------------------------------------------------------------------------------
    header(3, "Start year and periods")
    rows = []
    for t0 in range(START, 2021):
        dd = methods.ratio_decomposition(m, t0, END)
        rows.append({"start": t0, **{c: dd[c] for c in (*methods.COMPONENTS, "total")}})
    st = pd.DataFrame(rows).set_index("start")
    for t0 in (1991, 1995, 2000, 2002, 2008, 2013, 2019):
        x = st.loc[t0]
        print(
            f"From {t0} (ratio {m.at[t0, 'ratio_usd']:.2f}): total {lp(x['total'])}; real per head {lp(x['real_per_head'])}, "
            f"population {lp(x['population'])}, prices {lp(x['prices'])}, exchange rate {lp(x['exchange_rate'])}"
        )
    print(
        f"Exchange-rate term across start years 1991-2020: from {lp(st['exchange_rate'].min())} ({st['exchange_rate'].idxmin()}) to {lp(st['exchange_rate'].max())} ({st['exchange_rate'].idxmax()})"
    )
    print(
        f"Real-per-head term across start years 1991-2020: from {lp(st['real_per_head'].min())} ({st['real_per_head'].idxmin()}) to {lp(st['real_per_head'].max())} ({st['real_per_head'].idxmax()})"
    )
    out["start_years"] = {"start": st.index.tolist(), **{c: st[c].round(5).tolist() for c in (*methods.COMPONENTS, "total")}}
    periods = [(1991, 2007), (2007, 2019), (2019, 2025), (1991, 2025)]
    out["periods"] = []
    for a0, a1 in periods:
        g = {}
        for area in ("usa", "deu"):
            pcg = np.log(m.at[a1, f"{area}_gdp_real_pc"] / m.at[a0, f"{area}_gdp_real_pc"]) / (a1 - a0)
            tot = np.log(m.at[a1, f"{area}_gdp_real"] / m.at[a0, f"{area}_gdp_real"]) / (a1 - a0)
            g[area] = (pcg, tot)
        print(
            f"{a0}-{a1}: real GDP per head {100 * g['usa'][0]:.2f}%/yr US, {100 * g['deu'][0]:.2f}%/yr Germany "
            f"(gap {100 * (g['usa'][0] - g['deu'][0]):+.2f}); real GDP {100 * g['usa'][1]:.2f}% and {100 * g['deu'][1]:.2f}%"
        )
        out["periods"].append({"from": a0, "to": a1, "usa_pc": g["usa"][0], "deu_pc": g["deu"][0], "usa": g["usa"][1], "deu": g["deu"][1]})

    # 4 ---------------------------------------------------------------------------------------------
    header(4, "Household balance sheets (OECD financial dashboard, % of gross disposable income unless a share)")
    for area, years in (("USA", (1995, 2007, 2024)), ("DEU", (1995, 2007, 2024, 2025))):
        for y in years:
            x = hh.loc[y, area]
            print(
                f"{area} {y}: deposits {x['deposits_share']:.1f}% of financial assets, equity {x['equity_share']:.1f}%, funds {x['fund_share']:.1f}%, "
                f"pensions {x['pension_share']:.1f}%, life insurance {x['life_share']:.1f}%; financial assets {x['fin_assets_to_income']:.0f}% of income, "
                f"equity and funds {x['equity_funds_to_income']:.0f}% of income, net worth {x['net_worth_to_income']:.0f}%, debt {x['debt_to_income']:.0f}%"
            )
    for area in ("USA", "DEU"):
        x = hh.loc[2024, area]
        print(f"{area} 2024: pension and life insurance entitlements {x['pension_share'] + x['life_share']:.1f}% of financial assets")
    print(
        f"DEU equity share of financial assets: {hh.at[2015, ('DEU', 'equity_share')]:.1f}% in 2015, {hh.at[2016, ('DEU', 'equity_share')]:.1f}% in 2016"
    )
    eu = hh[("USA", "equity_funds_to_income")]
    ed = hh[("DEU", "equity_funds_to_income")]
    print(
        f"Equity and funds to income, US / Germany: {eu.loc[1995] / ed.loc[1995]:.1f} times in 1995, {eu.loc[2024] / ed.loc[2024]:.1f} times in 2024"
    )
    for area in ("USA", "DEU"):
        e = hh.loc[2024, (area, "equity_funds_to_income")]
        print(
            f"A 10% fall in share prices in 2024 removes about {0.10 * e:.0f}% of a year's disposable income from {area} households' directly held equity and funds"
        )
    out["household"] = {
        "years": hh.index.tolist(),
        **{
            f"{area}_{col}": hh[(area, col)].round(3).where(hh[(area, col)].notna(), None).tolist()
            for area in ("USA", "DEU")
            for col in ("equity_funds_to_income", "deposits_share", "net_worth_to_income", "debt_to_income")
        },
    }

    # 5 ---------------------------------------------------------------------------------------------
    header(5, "Real consumption growth on real disposable income growth and real share price changes (HAC, 2 lags)")
    frames = {area: regression_frame(m, an_sp, area) for area in ("USA", "DEU")}
    res_us = fit(frames["USA"], MAIN_FIRST, REG_LAST)
    res_de = fit(frames["DEU"], MAIN_FIRST, REG_LAST)
    show("US", res_us, f"{MAIN_FIRST}-{REG_LAST}")
    show("Germany", res_de, f"{MAIN_FIRST}-{REG_LAST}")
    show("US", fit(frames["USA"], 1972, REG_LAST), f"1972-{REG_LAST}")
    show("US", fit(frames["USA"], 1992, REG_LAST), f"1992-{REG_LAST}")
    show("Germany", fit(frames["DEU"], 1992, REG_LAST), f"1992-{REG_LAST}")
    print("Checks:")
    show("  US without 2020-2021", fit(frames["USA"], MAIN_FIRST, REG_LAST, drop=(2020, 2021)), f"{MAIN_FIRST}-{REG_LAST}")
    show("  Germany without 2020-2021", fit(frames["DEU"], MAIN_FIRST, REG_LAST, drop=(2020, 2021)), f"{MAIN_FIRST}-{REG_LAST}")
    show("  US, December-to-December prices", fit(regression_frame(m, an_sp, "USA", "USA_dec"), MAIN_FIRST, REG_LAST), f"{MAIN_FIRST}-{REG_LAST}")
    show(
        "  Germany, December-to-December prices", fit(regression_frame(m, an_sp, "DEU", "DEU_dec"), MAIN_FIRST, REG_LAST), f"{MAIN_FIRST}-{REG_LAST}"
    )
    show("  Germany on US share prices", fit(regression_frame(m, an_sp, "DEU", "USA"), MAIN_FIRST, REG_LAST), f"{MAIN_FIRST}-{REG_LAST}")
    # Implied marginal propensity to consume out of a dollar of share wealth, 1995-2024 averages.
    b_us, _ = res_us.sum_of(("r", "r1"))
    c_to_yd = (m.loc[1995:2024, "usa_cons_nominal"] / m.loc[1995:2024, "usa_disp_income"]).mean()
    eq_to_yd = hh.loc[1995:2024, ("USA", "equity_funds_to_income")].mean() / 100
    pens_to_yd = (hh.loc[1995:2024, ("USA", "pension_share")] / 100 * hh.loc[1995:2024, ("USA", "fin_assets_to_income")] / 100).mean()
    print(
        f"Implied US spending per dollar of share wealth: {100 * b_us * c_to_yd / eq_to_yd:.1f} cents (equity and funds, {eq_to_yd:.2f} x income), "
        f"{100 * b_us * c_to_yd / (eq_to_yd + pens_to_yd):.1f} cents (adding all pension entitlements, {eq_to_yd + pens_to_yd:.2f} x income); "
        f"consumption / disposable income {c_to_yd:.2f}"
    )
    added = {}
    for area, res in (("USA", res_us), ("DEU", res_de)):
        df = frames[area].loc[MAIN_FIRST:REG_LAST].dropna()
        ry, rx = methods.partial_out(df["dC"].to_numpy(), df["r"].to_numpy(), df[["dYD", "r1"]].to_numpy())
        added[area] = {"years": df.index.tolist(), "x": rx.round(5).tolist(), "y": ry.round(5).tolist(), "slope": res.get("r")[0]}
    out["added_variable"] = added
    out["coefficients"] = {
        area: {"same_year": res.get("r"), "previous_year": res.get("r1"), "sum": res.sum_of(("r", "r1")), "income": res.get("dYD")}
        for area, res in (("USA", res_us), ("DEU", res_de))
    }

    # 6 ---------------------------------------------------------------------------------------------
    header(6, "US consumption on valuation (CAPE) and ten-year real earnings (Shiller), 1972-2022")
    us = frames["USA"].copy()
    us["dcape"] = np.log(sh["cape"]).diff()
    us["de10"] = np.log(sh["e10"]).diff()
    us["rsh"] = np.log(sh["real_price"]).diff()
    us["dcape1"] = us["dcape"].shift(1)
    us["de101"] = us["de10"].shift(1)
    us["rsh1"] = us["rsh"].shift(1)
    res_sh = fit(us.rename(columns={"r": "r_oecd", "r1": "r1_oecd", "rsh": "r", "rsh1": "r1"}), 1972, 2022)
    show("US, Shiller real price", res_sh, "1972-2022")
    res_split = fit(us, 1972, 2022, cols=("dYD", "dcape", "dcape1", "de10", "de101"))
    cape_sum = res_split.sum_of(("dcape", "dcape1"))
    e10_sum = res_split.sum_of(("de10", "de101"))
    print(
        f"Split (n={res_split.n}, R2 {res_split.r2:.2f}): CAPE same year {res_split.get('dcape')[0]:.4f} (se {res_split.get('dcape')[1]:.4f}), "
        f"previous {res_split.get('dcape1')[0]:.4f} (se {res_split.get('dcape1')[1]:.4f}), sum {cape_sum[0]:.4f} (se {cape_sum[1]:.4f}); "
        f"ten-year earnings sum {e10_sum[0]:.4f} (se {e10_sum[1]:.4f}); income {res_split.get('dYD')[0]:.3f}"
    )
    var_c = np.log(sh["cape"]).diff().loc[1972:2022].var()
    var_e = np.log(sh["e10"]).diff().loc[1972:2022].var()
    print(f"Variance of yearly log changes, 1972-2022: CAPE {var_c:.4f}, ten-year earnings {var_e:.4f} (ratio {var_c / var_e:.0f})")
    for y in (1991, 1999, 2000, 2002, 2007, 2009, 2019, 2021, 2022):
        print(f"  CAPE {y}: {sh.at[y, 'cape']:.1f}")
    out["cape"] = {"years": sh.loc[1960:].index.tolist(), "cape": sh.loc[1960:, "cape"].round(3).tolist()}

    # 7 ---------------------------------------------------------------------------------------------
    header(7, "Consumption growth associated with share prices, and its contribution to GDP growth")
    contrib = {}
    for area, res in (("USA", res_us), ("DEU", res_de)):
        df = frames[area]
        b0 = res.get("r")[0]
        b1 = res.get("r1")[0]
        cons = (b0 * df["r"] + b1 * df["r1"]).loc[1992:REG_LAST]
        gdp = (cons * df["cons_share"]).loc[1992:REG_LAST]
        contrib[area] = (cons, gdp)
    out["contribution"] = {"years": list(range(1992, REG_LAST + 1))}
    for area in ("USA", "DEU"):
        out["contribution"][area] = contrib[area][1].round(6).tolist()
    for a0, a1 in ((1992, 2000), (2001, 2007), (2008, 2019), (2020, 2024), (1992, 2024)):
        n = a1 - a0 + 1
        cu = contrib["USA"][1].loc[a0:a1].sum()
        cd = contrib["DEU"][1].loc[a0:a1].sum()
        gu = np.log(m.at[a1, "usa_gdp_real"] / m.at[a0 - 1, "usa_gdp_real"])
        gd = np.log(m.at[a1, "deu_gdp_real"] / m.at[a0 - 1, "deu_gdp_real"])
        pu = np.log(m.at[a1, "usa_gdp_real_pc"] / m.at[a0 - 1, "usa_gdp_real_pc"])
        pdd = np.log(m.at[a1, "deu_gdp_real_pc"] / m.at[a0 - 1, "deu_gdp_real_pc"])
        rr = np.log(an_sp.at[a1, "USA"] / an_sp.at[a0 - 1, "USA"])
        print(
            f"{a0}-{a1} ({n} yrs): US real share prices {lp(rr)} log points; share-price term {100 * cu / n:+.2f} pp of US GDP growth a year "
            f"(Germany {100 * cd / n:+.2f}); real GDP growth US {100 * gu / n:.2f}%, Germany {100 * gd / n:.2f}%; per head gap {100 * (pu - pdd) / n:+.2f} pp"
        )

    # 8 ---------------------------------------------------------------------------------------------
    header(8, "Level counterfactuals, % of GDP")
    for area in ("usa", "deu"):
        net = methods.saving_counterfactual(m[f"{area}_saving_rate_net"], m[f"{area}_disp_income_net"], m[f"{area}_gdp_nominal"], START)
        gross = methods.saving_counterfactual(m[f"{area}_saving_rate_gross"], m[f"{area}_disp_income"], m[f"{area}_gdp_nominal"], START)
        s = m[f"{area}_saving_rate_gross"]
        sn = m[f"{area}_saving_rate_net"]
        last = 2024
        print(
            f"{area.upper()}: gross saving rate {s.loc[START]:.1f}% in {START}, min {s.loc[START:last].min():.1f}% ({s.loc[START:last].idxmin()}), "
            f"{s.loc[last]:.1f}% in {last}; net {sn.loc[START]:.1f}% -> {sn.loc[last]:.1f}% (min {sn.loc[START:last].min():.1f}% in {sn.loc[START:last].idxmin()})"
        )
        for y in (2005, 2007, 2019, 2024):
            print(
                f"  {y}: spending above the {START} gross saving rate {gross.loc[y]:+.2f}% of GDP (net saving rate and net income {net.loc[y]:+.2f}%)"
            )
        out[f"saving_{area}"] = {
            "years": list(range(START, last + 1)),
            "gross": gross.loc[START:last].round(4).tolist(),
            "rate": s.loc[START:last].round(3).tolist(),
        }
    gross_us = methods.saving_counterfactual(m["usa_saving_rate_gross"], m["usa_disp_income"], m["usa_gdp_nominal"], START).loc[START:2024]
    gross_de = methods.saving_counterfactual(m["deu_saving_rate_gross"], m["deu_disp_income"], m["deu_gdp_nominal"], START).loc[START:2024]
    print(
        f"Germany's gross-saving measure peaks at {gross_de.max():+.2f}% of GDP ({gross_de.idxmax()}); US at {gross_us.max():+.2f}% ({gross_us.idxmax()})"
    )
    cons_share_us = m["usa_cons_nominal"] / m["usa_gdp_nominal"]
    val = methods.valuation_level_effect(cape_sum[0], sh["cape"], START, cons_share_us)
    for y in (2000, 2007, 2009, 2019, 2021, 2022):
        print(f"  CAPE {sh.at[START, 'cape']:.1f} ({START}) -> {sh.at[y, 'cape']:.1f} ({y}): consumption {val.loc[y]:+.2f}% of GDP")
    lo, hi = cape_sum[0] - 1.96 * cape_sum[1], cape_sum[0] + 1.96 * cape_sum[1]
    print(f"Interval for the CAPE elasticity: {lo:.3f} to {hi:.3f}")
    for name, series in (("US saving-rate measure", gross_us), ("US valuation measure", val.loc[START:2022])):
        x = series.loc[1995:]
        share = float(((x >= 1.5) & (x <= 4.5)).mean())
        print(
            f"{name}, 1995-{x.index.max()}: between 1.5% and 4.5% of GDP in {share:.0%} of years; min {x.min():+.2f}% ({x.idxmin()}), max {x.max():+.2f}% ({x.idxmax()})"
        )
    out["valuation"] = {"years": list(range(START, 2023)), "pct_gdp": val.loc[START:2022].round(4).tolist()}
    share24 = float(cons_share_us.loc[2024])
    print(f"Scenarios (CAPE readings are external inputs; elasticity {cape_sum[0]:.4f}; US consumption share of GDP {share24:.3f} in 2024):")
    v_late = CAPE_SCENARIOS["late 2026 reading"]
    print(
        f"  {START} level {sh.at[START, 'cape']:.1f} -> {v_late:.0f}: consumption {methods.scenario_level_effect(cape_sum[0], sh.at[START, 'cape'], v_late, share24):+.2f}% of GDP"
    )
    for name in ("twenty-year average", "long-run average"):
        v = CAPE_SCENARIOS[name]
        eff = methods.scenario_level_effect(cape_sum[0], v_late, v, share24)
        effl = methods.scenario_level_effect(lo, v_late, v, share24)
        effh = methods.scenario_level_effect(hi, v_late, v, share24)
        print(f"  {v_late:.0f} -> {v} ({name}): consumption {eff:+.2f}% of GDP (interval {effh:+.2f} to {effl:+.2f})")

    # 9 ---------------------------------------------------------------------------------------------
    header(9, "Years when real share prices fell (annual averages): consumption against each country's model")
    res_long = fit(frames["USA"], 1972, REG_LAST)
    df = frames["USA"].loc[1972:REG_LAST, ["dC", "dYD", "r", "r1"]].dropna()
    fitted = pd.Series(res_long.fitted, index=df.index)
    falls = df.index[df["r"] < -0.10].tolist()
    print(f"United States, falls of more than 10 log points, model 1972-{REG_LAST}:")
    debt = hh[("USA", "debt_to_income")]
    crash_rows = []
    for y in falls:
        dchg = debt.loc[y - 1] - debt.loc[y - 6] if (y - 6) in debt.index and (y - 1) in debt.index else np.nan
        de_c = frames["DEU"].at[y, "dC"]
        print(
            f"{y}: real share prices {lp(df.at[y, 'r'])} log points; US consumption {100 * df.at[y, 'dC']:+.1f}% (model {100 * fitted.loc[y]:+.1f}%, "
            f"surprise {100 * (df.at[y, 'dC'] - fitted.loc[y]):+.1f} pp); US household debt change over the five years before "
            f"{'n/a' if np.isnan(dchg) else f'{dchg:+.0f} points of income'}; German consumption {100 * de_c:+.1f}%"
        )
        crash_rows.append({"year": y, "r": df.at[y, "r"], "actual": df.at[y, "dC"], "fitted": float(fitted.loc[y])})
    print(f"US model 1972-{REG_LAST}: residual standard deviation {100 * res_long.resid.std(ddof=len(res_long.coef)):.2f} pp")
    dfd = frames["DEU"].loc[MAIN_FIRST:REG_LAST, ["dC", "dYD", "r", "r1"]].dropna()
    fitted_de = pd.Series(res_de.fitted, index=dfd.index)
    print(f"Germany, falls of more than 20 log points, model {MAIN_FIRST}-{REG_LAST}:")
    for y in dfd.index[dfd["r"] < -0.20]:
        print(
            f"{y}: German real share prices {lp(dfd.at[y, 'r'])} log points; German consumption {100 * dfd.at[y, 'dC']:+.1f}% "
            f"(model {100 * fitted_de.loc[y]:+.1f}%), real disposable income {100 * dfd.at[y, 'dYD']:+.1f}%"
        )
    out["crash"] = crash_rows
    out["us_fit"] = {"years": df.index.tolist(), "actual": df["dC"].round(5).tolist(), "fitted": fitted.round(5).tolist()}
    out["share_prices"] = {
        "years": an_sp.loc[1990:2024].index.tolist(),
        "USA": (an_sp.loc[1990:2024, "USA"] / an_sp.at[1991, "USA"]).round(4).tolist(),
        "DEU": (an_sp.loc[1990:2024, "DEU"] / an_sp.at[1991, "DEU"]).round(4).tolist(),
    }
    print(
        f"Real share prices 1991 -> 2024 (annual averages): US x{an_sp.at[2024, 'USA'] / an_sp.at[1991, 'USA']:.2f}, Germany x{an_sp.at[2024, 'DEU'] / an_sp.at[1991, 'DEU']:.2f}"
    )
    print(
        f"Monthly series end {mo_sp.index.max()}; US annual average for 2025 unavailable: {int(mo_sp.loc['2025', 'USA'].notna().sum())} of 12 months"
    )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
