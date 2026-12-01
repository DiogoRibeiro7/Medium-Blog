"""Every number in the article, printed in the order it appears, and saved to results/results.json.

    python fetch.py      # pinned files from the data registry
    python analysis.py   # prints what output.txt holds

Sections:
 1. Wages and consumption: adjusted wage share and private consumption, euro area and United States, 1960-2025
 2. Wealth: shares of household net wealth in the euro area, 2009-2026, by country, and the US reference
 3. Who consumes and who saves: propensity to consume by income quintile
 4. Who holds the claims and who owes the loans: household balance sheets by wealth group
 5. Who borrowed the saving: net lending by sector
 6. Debt by sector, 1995-2025
 7. Debt build-ups and later growth: a panel of 17 euro area countries and the United States
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import measures
import panel
import panelreg

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
R: dict = {}
ISO = list(panel.EA_OECD) + ["USA"]


def say(text: str) -> None:
    print(text, flush=True)


def section(title: str) -> None:
    say("")
    say(f"== {title}")


def wage_share() -> pd.DataFrame:
    """Adjusted wage share (% of GDP at factor cost): euro area 12 (with West Germany before 1991) and United States."""
    w = panel.ameco(["DA12.1.0.0.0.ALCD2", "EA12.1.0.0.0.ALCD2", "USA.1.0.0.0.ALCD2"])
    ea = measures.splice(w["DA12.1.0.0.0.ALCD2"], w["EA12.1.0.0.0.ALCD2"], 1991)
    return pd.DataFrame({"EA": ea, "US": w["USA.1.0.0.0.ALCD2"]})


def consumption_share() -> pd.DataFrame:
    c = panel.ameco(["DA12.1.0.0.0.UCPH", "EA12.1.0.0.0.UCPH", "USA.1.0.0.0.UCPH"])
    g = panel.ameco(["DA12.1.0.0.0.UVGD", "EA12.1.0.0.0.UVGD", "USA.1.0.0.0.UVGD"])
    r = 100 * c.to_numpy() / g.to_numpy()
    r = pd.DataFrame(r, index=c.index, columns=["DA12", "EA12", "US"])
    return pd.DataFrame({"EA": measures.splice(r["DA12"], r["EA12"], 1991), "US": r["US"]})


def sector_balances() -> dict[str, pd.DataFrame]:
    """Net lending (+) / borrowing (-) by sector, % of GDP (AMECO, non-financial accounts)."""
    out = {}
    for area, code in [("EA", "EA20"), ("US", "USA")]:
        g = panel.ameco([f"{code}.1.0.0.0.UVGD"]).iloc[:, 0]
        s = {}
        for k, c in [("households", "UBLH"), ("corporations", "UBLC"), ("government", "UBLG"), ("total economy", "UBLA")]:
            s[k] = panel.ameco([f"{code}.1.0.0.0.{c}"]).iloc[:, 0]
        lev = pd.DataFrame(s)
        lev["rest of world"] = -lev["total economy"]
        out[area] = {"pct": 100 * lev.div(g, axis=0), "level": lev}
    return out


def sector_debt() -> dict[str, pd.DataFrame]:
    """Debt of households, non-financial corporations and general government, % of GDP (OECD financial dashboard).
    Household debt is published relative to disposable income, so it is converted with AMECO's household disposable
    income and GDP. The euro area is the GDP-weighted aggregate of the 17 OECD members that use the euro."""
    d = panel.dashboard()
    gdp = panel.ameco([f"{c}.1.0.0.0.UVGD" for c in ISO])
    gdp.columns = ISO
    hdi = panel.ameco([f"{c}.1.0.0.0.UVGH" for c in ISO])
    hdi.columns = ISO
    series = {
        "households": (d[("LES1M_FD4", "PT_B6G_S1M")].unstack(0).reindex(columns=ISO), hdi),
        "corporations": (d[("LES11_FD4", "PT_B1GQ")].unstack(0).reindex(columns=ISO), gdp),
        "government": (d[("LES13_FD4", "PT_B1GQ")].unstack(0).reindex(columns=ISO), gdp),
    }
    ea = list(panel.EA_OECD)
    out = {"EA": {}, "US": {}, "country": {}}
    for k, (pct, base) in series.items():
        idx = pct.index
        agg = measures.weighted_ratio(pct[ea], base.reindex(idx)[ea], gdp.reindex(idx)[ea])
        out["EA"][k] = agg["value"].where(agg["coverage"] > 0.95)
        out["US"][k] = (pct["USA"] / 100 * base.reindex(idx)["USA"] / gdp.reindex(idx)["USA"] * 100).dropna()
        out["country"][k] = pct / 100 * base.reindex(idx) / gdp.reindex(idx) * 100
    out["EA"] = pd.DataFrame(out["EA"]).dropna()
    out["US"] = pd.DataFrame(out["US"]).dropna()
    for a in ("EA", "US"):
        out[a]["total"] = out[a][["households", "corporations", "government"]].sum(axis=1)
    return out


def regression_panel(debt: dict, horizon: int = 3) -> pd.DataFrame:
    rgdp = panel.ameco([f"{c}.1.1.0.0.OVGD" for c in ISO])
    rgdp.columns = ISO
    rcons = panel.ameco([f"{c}.1.1.0.0.OCPH" for c in ISO])
    rcons.columns = ISO
    rows = []
    for c in ISO:
        f = pd.DataFrame(
            {
                "growth": measures.log_growth(rgdp[c], horizon),
                "cons_growth": measures.log_growth(rcons[c], horizon),
                "past_growth": -measures.log_growth(rgdp[c], horizon).shift(horizon),
                "d_households": measures.change_over(debt["country"]["households"][c], horizon),
                "d_corporations": measures.change_over(debt["country"]["corporations"][c], horizon),
                "d_government": measures.change_over(debt["country"]["government"][c], horizon),
            }
        )
        f["country"] = c
        f["year"] = f.index
        rows.append(f)
    p = pd.concat(rows).dropna(subset=["growth", "d_households", "d_corporations", "d_government"])
    return p[(p["year"] >= 1998) & (p["year"] <= 2022)].reset_index(drop=True)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # 1 ---------------------------------------------------------------------------------------------
    section("1. Wages and consumption, euro area and United States (AMECO)")
    w = wage_share()
    for y in [1960, 1975, 1990, 2000, 2007, 2015, 2025]:
        say(f"  {y}: adjusted wage share, euro area {w.loc[y, 'EA']:.1f}%, United States {w.loc[y, 'US']:.1f}% of GDP at factor cost")
    say(f"Euro area peak {w['EA'].max():.1f}% in {int(w['EA'].idxmax())}; low {w['EA'].loc[1990:].min():.1f}% in {int(w['EA'].loc[1990:].idxmin())}.")
    say(
        f"United States: {w.loc[1975, 'US']:.1f}% in 1975, {w.loc[2025, 'US']:.1f}% in 2025, the lowest since 1960 is {w['US'].min():.1f}% in {int(w['US'].idxmin())}."
    )
    c = consumption_share()
    for y in [1960, 1980, 1991, 2000, 2007, 2015, 2025]:
        say(f"  {y}: private consumption, euro area {c.loc[y, 'EA']:.1f}%, United States {c.loc[y, 'US']:.1f}% of GDP")
    sav = panel.ameco(["EA20.1.0.0.0.ASGH", "USA.1.0.0.0.ASGH"])
    sav.columns = ["EA", "US"]
    say(
        f"Gross household saving rate, United States: 1975 {sav.loc[1975, 'US']:.1f}%, 2005 {sav.loc[2005, 'US']:.1f}% (lowest {sav['US'].min():.1f}% in {int(sav['US'].idxmin())}), 2019 {sav.loc[2019, 'US']:.1f}%."
    )
    say(
        f"Gross household saving rate, euro area: 2000 {sav.loc[2000, 'EA']:.1f}%, 2007 {sav.loc[2007, 'EA']:.1f}%, 2019 {sav.loc[2019, 'EA']:.1f}%, 2025 {sav.loc[2025, 'EA']:.1f}%."
    )
    rng = sav.loc[2000:2019, "EA"]
    say(f"Euro area household saving rate 2000-2019: between {rng.min():.1f}% ({int(rng.idxmin())}) and {rng.max():.1f}% ({int(rng.idxmax())}).")
    gdp17 = panel.ameco([f"{c}.1.0.0.0.UVGD" for c in panel.EA_OECD]).sum(axis=1)
    ea21 = panel.ameco(["EA21.1.0.0.0.UVGD"]).iloc[:, 0]
    say(
        f"The 17 euro area members of the OECD produced {100 * gdp17.loc[2025] / ea21.loc[2025]:.1f}% of euro area (21) GDP in 2025 and {100 * gdp17.loc[2000] / ea21.loc[2000]:.1f}% in 2000."
    )
    R["wage_share"] = w.round(2).to_dict()
    R["consumption_share"] = c.round(2).to_dict()

    # 2 ---------------------------------------------------------------------------------------------
    section("2. Wealth: shares of household net wealth (ECB Distributional Wealth Accounts)")
    s = panel.wealth_shares("I10")
    for q in ["2009-Q1", "2011-Q4", "2015-Q1", "2019-Q4", "2022-Q4", "2026-Q2"]:
        say(f"  {q}: top 10% {s.loc[q, 'T10']:.1f}%, top 5% {s.loc[q, 'T5']:.1f}%, bottom 50% {s.loc[q, 'B50']:.1f}% (euro area 21)")
    say(
        f"Top 10% share: highest {s['T10'].max():.2f}% in {s['T10'].idxmax()}; change 2009-Q1 to 2015-Q1 {s.loc['2015-Q1', 'T10'] - s.loc['2009-Q1', 'T10']:+.1f} points, 2015-Q1 to 2026-Q2 {s.loc['2026-Q2', 'T10'] - s.loc['2015-Q1', 'T10']:+.1f}."
    )
    s9 = panel.wealth_shares("I9")
    say(f"Euro area 20 (before Bulgaria joined): top 10% {s9.loc['2009-Q1', 'T10']:.1f}% in 2009-Q1, {s9.loc['2024-Q4', 'T10']:.1f}% in 2024-Q4.")
    nw = panel.holdings("I10", "NWA", "N")[measures.GROUPS]
    d = nw.loc["2026-Q2"] - nw.loc["2009-Q1"]
    sh = measures.group_shares(d)
    say(
        f"Net wealth: EUR {nw.loc['2009-Q1'].sum() / 1e6:.1f} tn in 2009-Q1, EUR {nw.loc['2026-Q2'].sum() / 1e6:.1f} tn in 2026-Q2; of the increase, top 10% {sh['D10']:.1f}%, middle 40% {sh['MID40']:.1f}%, bottom 50% {sh['B50']:.1f}%."
    )
    dw = panel.dwa()
    t10 = dw[(dw["instr"] == "NWA") & (dw["unit"] == "PT") & (dw["group"] == "T10")].pivot_table(index="period", columns="area", values="value")
    rows = []
    for a in t10.columns:
        ser = t10[a].dropna()
        rows.append({"area": a, "first": ser.index[0], "v0": ser.iloc[0], "v1": ser.iloc[-1], "change": ser.iloc[-1] - ser.iloc[0]})
    ct = pd.DataFrame(rows).set_index("area").sort_values("change")
    countries = ct.drop(index=["I9", "I10", "HU"])  # Hungary reports to the DWA but is not in the euro area
    say(
        f"Euro area countries: top 10% share rose in {(countries['change'] > 0).sum()} of {len(countries)} since their first quarter, fell in {(countries['change'] < 0).sum()}."
    )
    for a, r in countries.iterrows():
        say(f"  {panel.NAMES[a]}: {r['v0']:.1f}% ({r['first']}) to {r['v1']:.1f}% ({r['change']:+.1f})")
    ow = panel.oecd_wealth()
    us = ow.loc["USA", ("SH_TOP10", "PT_B90_S14", "_Z")]
    us1 = ow.loc["USA", ("SH_TOP1", "PT_B90_S14", "_Z")]
    say("United States (OECD Wealth Distribution Database, Survey of Consumer Finances): top 10% "
        + ", ".join(f"{int(y)} {v:.1f}%" for y, v in us.dropna().items()) + "; top 1% " + ", ".join(f"{int(y)} {v:.1f}%" for y, v in us1.dropna().items()) + ".")  # fmt: skip
    R["wealth_shares_ea21"] = s.round(2).to_dict()
    R["country_top10"] = ct.round(2).to_dict("index")

    # 3 ---------------------------------------------------------------------------------------------
    section("3. Who consumes and who saves: propensity to consume by income quintile")
    apc = panel.propensity_to_consume()
    for y in ["2015", "2020"]:
        r = apc.loc[("EA", y)]
        say(
            f"  Euro area {y}: consumption as % of disposable income, quintile 1 {r['QU1']:.1f}, 2 {r['QU2']:.1f}, 3 {r['QU3']:.1f}, 4 {r['QU4']:.1f}, 5 {r['QU5']:.1f}; all {r['TOTAL']:.1f}"
        )
    q = panel.quintiles()
    props = {}
    for a in ["BEL", "IRL", "NLD", "SVN", "FRA"]:
        sub = q.loc[a]
        years = [
            y
            for y in sub.index.get_level_values(0).unique()
            if sub.loc[y].loc[["QG1", "QG2", "QG3", "QG4", "QG5"], ["B8G_B", "B6G_B", "D1_C", "D4_C"]].notna().all().all()
        ]
        if not years:
            continue
        y = max(years)
        pr = measures.propensities(sub.loc[y])
        props[a] = {"year": int(y), **pr.round(4).to_dict()}
        say(
            f"  {a} {y}: saving rate quintile 1 {1 - pr['apc_QG1']:+.0%}, quintile 5 {1 - pr['apc_QG5']:+.0%}; top quintile's share of household saving {pr['top_share_saving']:.0%}; "
            f"of property income {pr['top_share_property']:.0%}, of wages {pr['top_share_wages']:.0%}; a euro of wages consumed {pr['apc_wages']:.2f}, a euro of property income {pr['apc_property']:.2f}"
        )
    gap = np.mean([v["apc_wages"] - v["apc_property"] for v in props.values()])
    say(f"Average gap between the propensity to consume wages and property income across these countries: {gap:.3f}.")
    drop = w.loc[1975, "EA"] - w.loc[2007, "EA"]
    say(
        f"Arithmetic: the euro area wage share fell {drop:.1f} points of GDP at factor cost from 1975 to 2007. If all of it had reached households as property income, "
        f"consumption would be lower by about {drop * gap:.1f}% of GDP at factor cost; the part kept by companies as retained earnings is not consumed at all."
    )
    R["apc_ea"] = apc.loc["EA"].round(2).to_dict("index")
    R["propensities"] = props

    # 4 ---------------------------------------------------------------------------------------------
    section("4. Who holds the claims and who owes the loans: euro area households by wealth group (EUR)")
    items = [("NWA", "N", "net wealth"), ("F2M", "A", "deposits"), ("F3", "A", "debt securities"), ("F5", "A", "equity and fund shares"), ("F62", "A", "pension and insurance"),
             ("NUN", "A", "housing"), ("NUB", "A", "business wealth"), ("F4B", "L", "loans for house purchase"), ("F4X", "L", "other loans"), ("F_NNA", "L", "all liabilities")]  # fmt: skip
    shares = {}
    for q_ in ["2009-Q1", "2026-Q2"]:
        for ins, ent, lab in items:
            h = panel.holdings("I10", ins, ent).loc[q_]
            shares[(q_, lab)] = measures.group_shares(h.abs())
            tot = h[measures.GROUPS].abs().sum() / 1e6
            if q_ == "2026-Q2":
                g = shares[(q_, lab)]
                say(f"  {q_} {lab} (EUR {tot:.1f} tn): bottom 50% {g['B50']:.1f}%, middle 40% {g['MID40']:.1f}%, top 10% {g['D10']:.1f}%")
    dep = panel.holdings("I10", "F2M")[measures.GROUPS]
    bonds = panel.holdings("I10", "F3")[measures.GROUPS]
    liab = -panel.holdings("I10", "F_NNA", "L")[measures.GROUPS]
    assets = panel.holdings("I10", "F_NNA", "A")[measures.GROUPS]
    for q_ in ["2009-Q1", "2026-Q2"]:
        dd = dep.loc[q_] + bonds.loc[q_]
        say(
            f"  {q_}: top 10% hold {100 * dd['D10'] / dd.sum():.1f}% of deposits and debt securities together; bottom 90% owe {100 * liab.loc[q_, ['B50', 'D6', 'D7', 'D8', 'D9']].sum() / liab.loc[q_].sum():.1f}% of liabilities"
        )
        nc = (dep.loc[q_] + bonds.loc[q_] - liab.loc[q_]) / 1e3
        say(
            f"  {q_}: deposits plus debt securities minus liabilities, EUR bn: bottom 50% {nc['B50']:,.0f}, middle 40% {nc[['D6', 'D7', 'D8', 'D9']].sum():,.0f}, top 10% {nc['D10']:,.0f}"
        )
        lev = 100 * liab.loc[q_] / assets.loc[q_]
        say(
            f"  {q_}: liabilities as % of total assets: bottom 50% {lev['B50']:.1f}%, decile 6 {lev['D6']:.1f}%, decile 9 {lev['D9']:.1f}%, top 10% {lev['D10']:.1f}%"
        )
    say(
        f"Liabilities of the bottom 50%: EUR {liab.loc['2009-Q1', 'B50'] / 1e3:,.0f} bn in 2009-Q1, EUR {liab.loc['2026-Q2', 'B50'] / 1e3:,.0f} bn in 2026-Q2; of the top 10%: EUR {liab.loc['2009-Q1', 'D10'] / 1e3:,.0f} bn and EUR {liab.loc['2026-Q2', 'D10'] / 1e3:,.0f} bn; all households EUR {liab.loc['2009-Q1'].sum() / 1e3:,.0f} bn and EUR {liab.loc['2026-Q2'].sum() / 1e3:,.0f} bn."
    )
    R["holdings_shares"] = {f"{k[0]} {k[1]}": v.round(2).to_dict() for k, v in shares.items()}

    # 5 ---------------------------------------------------------------------------------------------
    section("5. Who borrowed the saving: net lending by sector (% of GDP, AMECO)")
    sb = sector_balances()
    for area, years in [("US", [1980, 1990, 2000, 2006, 2009, 2019, 2024]), ("EA", [1999, 2006, 2009, 2012, 2015, 2019, 2025])]:
        p = sb[area]["pct"]
        for y in years:
            r = p.loc[y]
            say(
                f"  {area} {y}: households {r['households']:+.1f}, corporations {r['corporations']:+.1f}, government {r['government']:+.1f}, rest of world {r['rest of world']:+.1f}"
            )
    us_hh = sb["US"]["pct"]["households"]
    neg = us_hh.loc[1995:2008]
    say(f"US households were net borrowers in {(neg < 0).sum()} of the 14 years 1995-2008, deepest {neg.min():.1f}% of GDP in {int(neg.idxmin())}.")
    pe = sb["EA"]["pct"].loc[1999:2025]
    hh_ex = pe["households"].drop(2020)
    say(
        f"Euro area households net lenders in {(pe['households'] > 0).sum()} of {len(pe)} years 1999-2025; outside 2020 between {hh_ex.min():.1f}% ({int(hh_ex.idxmin())}) and {hh_ex.max():.1f}% ({int(hh_ex.idxmax())}); 2020 {pe.loc[2020, 'households']:.1f}%."
    )
    cp = pe.loc[2009:2025, "corporations"]
    say(
        f"Euro area corporations (financial and non-financial) net lenders in {(cp > 0).sum()} of {len(cp)} years 2009-2025 (lowest {cp.min():.1f}% in {int(cp.idxmin())}); in 1999-2008 in {(pe.loc[1999:2008, 'corporations'] > 0).sum()} of 10."
    )
    row = pe.loc[1999:2011, "rest of world"]
    say(f"Euro area external balance 1999-2011 (rest of world net lending): between {row.min():+.1f}% and {row.max():+.1f}% of GDP.")
    disc = pe["total economy"] - pe[["households", "corporations", "government"]].sum(axis=1)
    say(
        f"Statistical discrepancy (total economy minus the three sectors), euro area 1999-2025: between {disc.min():+.1f}% and {disc.max():+.1f}% of GDP."
    )
    ea = sb["EA"]["level"].loc[2009:2025]
    cum = ea.sum()
    say(
        f"Euro area, cumulative 2009-2025 (EUR bn): households {cum['households']:,.0f}, corporations {cum['corporations']:,.0f}, government {cum['government']:,.0f}, rest of world {cum['rest of world']:,.0f}."
    )
    pea = sb["EA"]["pct"]
    say(
        f"Euro area current-account surplus (rest of world borrowing) above 2% of GDP in {(pea.loc[2012:2025, 'rest of world'] < -2).sum()} of the 14 years 2012-2025; before 2012 never above {(-pea.loc[1999:2011, 'rest of world']).max():.1f}%."
    )
    us = sb["US"]["level"].loc[2009:2024]
    cumu = us.sum()
    say(
        f"United States, cumulative 2009-2024 (USD bn): households {cumu['households']:,.0f}, corporations {cumu['corporations']:,.0f}, government {cumu['government']:,.0f}, rest of world {cumu['rest of world']:,.0f}."
    )
    R["sector_balances"] = {a: sb[a]["pct"].round(2).dropna(how="all").to_dict("index") for a in sb}

    # 6 ---------------------------------------------------------------------------------------------
    section("6. Debt by sector, % of GDP (OECD financial dashboard; euro area = 17 OECD members using the euro)")
    debt = sector_debt()
    for area in ["EA", "US"]:
        t = debt[area]
        for y in [1995, 2000, 2007, 2009, 2012, 2015, 2019, 2020, 2024]:
            if y in t.index:
                r = t.loc[y]
                say(
                    f"  {area} {y}: households {r['households']:.0f}, corporations {r['corporations']:.0f}, government {r['government']:.0f}, total {r['total']:.0f}"
                )
        if 2025 in t.index:
            r = t.loc[2025]
            say(
                f"  {area} 2025: households {r['households']:.0f}, corporations {r['corporations']:.0f}, government {r['government']:.0f}, total {r['total']:.0f}"
            )
        for k in ["households", "government", "total"]:
            say(f"  {area} {k}: peak {t[k].max():.0f}% in {int(t[k].idxmax())}")
        g = t.loc[:2008, "government"]
        say(
            f"  {area} government debt up to 2008: between {g.min():.0f}% ({int(g.idxmin())}) and {g.max():.0f}% ({int(g.idxmax())}); total before 2020: peak {t.loc[:2019, 'total'].max():.0f}% in {int(t.loc[:2019, 'total'].idxmax())}"
        )
    R["debt"] = {a: debt[a].round(2).to_dict("index") for a in ("EA", "US")}

    # 7 ---------------------------------------------------------------------------------------------
    section("7. Debt build-ups and growth over the next three years (17 euro area countries and the United States)")
    p = regression_panel(debt)
    say(f"Observations {len(p)} country-years, {p['country'].nunique()} countries, start years {p['year'].min()}-{p['year'].max()}.")
    xs = ["d_households", "d_corporations", "d_government"]
    m1 = panelreg.fit(p, "growth", ["d_households"])
    m2 = panelreg.fit(p, "growth", xs)
    m3 = panelreg.fit(p, "growth", xs, fe=("country", "year"))
    m4 = panelreg.fit(p, "growth", [*xs, "past_growth"])
    m5 = panelreg.fit(p, "cons_growth", xs)
    m6 = panelreg.fit(p[p["country"] != "USA"], "growth", xs)
    for lab, m in [("household debt only", m1), ("three sectors", m2), ("three sectors, year effects", m3), ("plus past growth", m4),
                   ("consumption growth as outcome", m5), ("euro area countries only", m6)]:  # fmt: skip
        say(f"  {lab}: " + "; ".join(f"{k} {m.loc[k, 'coef']:+.3f} (s.e. {m.loc[k, 'se']:.3f})" for k in m.index) + f"; n = {m.attrs['n']}")
    pval = panelreg.wild_cluster_p(p, "growth", xs, "d_households")
    say(f"Wild cluster bootstrap p-value for household debt (three sectors, 1,999 draws): {pval:.3f}.")
    loo = panelreg.leave_one_out(p, "growth", xs, "d_households")
    say(
        f"Leaving out one country at a time, the household-debt coefficient ranges from {loo.min():+.3f} (without {loo.idxmin()}) to {loo.max():+.3f} (without {loo.idxmax()})."
    )
    b = m2.loc["d_households", "coef"]
    say(
        f"Reading: a rise of 10 points of GDP in household debt over three years goes with real GDP growth {abs(10 * b):.1f} points lower over the following three years."
    )
    big = p[p["d_households"] >= 10]
    say(
        f"Windows with household debt up 10 points of GDP or more in three years: {len(big)}, in {big['country'].nunique()} countries; mean growth over the next three years {big['growth'].mean():.1f}% "
        f"against {p.loc[p['d_households'] < 10, 'growth'].mean():.1f}% in the others."
    )
    say("  " + ", ".join(f"{c} {', '.join(str(y) for y in g['year'])}" for c, g in big.groupby("country")))
    say(
        f"Of these windows, {(big['year'] <= 2008).sum()} end in 2008 or earlier; the later ones are in {', '.join(sorted(big.loc[big['year'] > 2008, 'country'].unique()))}."
    )
    R["regression"] = {k: m.round(4).to_dict("index") for k, m in [("hh", m1), ("three", m2), ("twoway", m3), ("past", m4), ("cons", m5), ("ea", m6)]}
    R["regression_p"] = pval
    R["panel"] = p.round(3).to_dict("records")

    (RESULTS / "results.json").write_text(json.dumps(R, indent=1, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
