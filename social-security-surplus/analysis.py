"""Every number in the article, printed in the order it appears, and saved to results/results.json.

    python fetch.py      # pinned Eurostat responses from the data registry
    python analysis.py   # prints what output.txt holds

Sections:
 1. Portugal: the balance of each subsector, 1995-2025
 2. The same years in euros
 3. EU27: who produces a general government surplus
 4. The size of social security balances across the EU in 2025
 5. Portugal: where the social security surplus comes from
 6. Flows between the State and Social Security
 7. What drove the surplus: contributions, the wage bill, benefits
 8. Scenarios: how long the surplus lasts under stated growth rates
 9. Quarterly: the in-year pattern
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import decompose
import panel
import regimes
import scenario

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
R: dict = {}


def say(text: str) -> None:
    print(text, flush=True)


def section(title: str) -> None:
    say("")
    say(f"== {title}")


def m(x: float) -> str:
    return f"EUR {x:,.0f} m"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    b = panel.balances_pc_gdp()
    b["rest"] = regimes.rest_of_government(b)
    b["regime"] = regimes.classify_frame(b)

    # 1 ---------------------------------------------------------------------------------------------
    section("1. Portugal: balance by subsector, % of GDP")
    pt = b.loc["PT"]
    for y in range(1995, 2026):
        r = pt.loc[y]
        say(
            f"  {y}: general government {r['S13']:+.1f}; central {r['S1311']:+.1f}; local {r['S1313']:+.1f}; social security {r['S1314']:+.1f}; "
            f"without social security {r['rest']:+.1f}"
        )
    surplus_years = [int(y) for y in pt.index if pt.loc[y, "S13"] >= 0]
    say(f"Years with a general government surplus or balance: {surplus_years}.")
    say(f"In each of them the general government balance without social security was negative: {all(pt.loc[y, 'rest'] < 0 for y in surplus_years)}.")
    say(
        f"Social security funds in surplus in {(pt['S1314'] > 0).sum()} of {len(pt)} years; central government in deficit in {(pt['S1311'] < 0).sum()} of {len(pt)}."
    )
    years_ss_pos = [int(y) for y in pt.index if pt.loc[y, "S1314"] <= 0]
    say(f"Years with social security not in surplus: {years_ss_pos}.")
    say(
        f"Social security balance: 2015 {pt.loc[2015, 'S1314']:.1f}%, 2019 {pt.loc[2019, 'S1314']:.1f}%, 2025 {pt.loc[2025, 'S1314']:.1f}% of GDP; "
        f"highest in the series {pt['S1314'].max():.1f}% in {int(pt['S1314'].idxmax())}."
    )
    cols = ["S13", "S1311", "S1314", "rest"]
    d = pt.loc[2025, cols] - pt.loc[2023, cols]
    say(
        f"Change 2023 to 2025, points of GDP: general government {d['S13']:+.1f}, social security {d['S1314']:+.1f}, without social security {d['rest']:+.1f}, central {d['S1311']:+.1f}."
    )
    R["pt_pc"] = pt[["S13", "S1311", "S1313", "S1314", "rest"]].round(2).to_dict("index")

    # 2 ---------------------------------------------------------------------------------------------
    section("2. The surplus years in euros (million)")
    euros = {}
    for sector in ("S13", "S1311", "S1313", "S1314"):
        euros[sector] = panel.accounts("PT", sector)["B9"]
    e = pd.DataFrame(euros)
    e["rest"] = e["S13"] - e["S1314"]
    for y in surplus_years + [2022]:
        r = e.loc[y]
        say(
            f"  {y}: general government {m(r['S13'])}; central {m(r['S1311'])}; local {m(r['S1313'])}; social security {m(r['S1314'])}; "
            f"without social security {m(r['rest'])}"
        )
    tot = e.loc[2023:2025].sum()
    say(f"2023-2025 together: general government {m(tot['S13'])}, social security {m(tot['S1314'])}, the rest {m(tot['rest'])}.")
    R["pt_eur"] = e.round(1).to_dict("index")

    # 3 ---------------------------------------------------------------------------------------------
    section("3. EU27: who produces a general government surplus (1995-2025)")
    x = b.dropna(subset=["S13", "S1314"])
    counts = x["regime"].value_counts()
    say(f"Country-years with both balances: {len(x)}. " + "; ".join(f"{regimes.LABELS[k]}: {int(counts.get(k, 0))}" for k in regimes.ORDER) + ".")
    surplus = x[x["S13"] >= 0]
    flagged = surplus[surplus["regime"] == "surplus_from_ss"]
    say(
        f"Of {len(surplus)} country-years with a surplus or balance, {len(flagged)} ({len(flagged) / len(surplus):.0%}) had it only because of social security."
    )
    per_country = x.groupby(level="geo").apply(
        lambda d: pd.Series(
            {
                "surplus": int((d["S13"] >= 0).sum()),
                "from_ss": int((d["regime"] == "surplus_from_ss").sum()),
                "ss_positive": int((d["S1314"] > 0).sum()),
            }
        )
    )
    per_country = per_country.sort_values(["from_ss", "surplus"], ascending=False)
    for geo, r in per_country[per_country["from_ss"] > 0].iterrows():
        yrs = sorted(int(y) for y in flagged.loc[geo].index) if geo in flagged.index.get_level_values(0) else []
        say(f"  {panel.NAMES[geo]}: {r['from_ss']} of {r['surplus']} surplus years from social security {yrs}")
    all_from_ss = [panel.NAMES[g] for g, r in per_country.iterrows() if r["surplus"] > 0 and r["from_ss"] == r["surplus"]]
    say(f"Countries in which every surplus year came from social security: {all_from_ss}.")
    for y in (2023, 2024, 2025):
        z = x.xs(y, level="year")
        s_ = z[z["S13"] >= 0]
        say(
            f"  {y}: {len(s_)} countries in surplus or balance ({', '.join(panel.NAMES[g] for g in s_.index)}); "
            f"only because of social security: {', '.join(panel.NAMES[g] for g in s_[s_['regime'] == 'surplus_from_ss'].index) or 'none'}"
        )
    R["regimes"] = {f"{g}|{y}": r for (g, y), r in x["regime"].items()}
    R["per_country"] = per_country.to_dict("index")

    # 4 ---------------------------------------------------------------------------------------------
    section("4. Social security balances across the EU, 2025 (% of GDP)")
    z = x.xs(2025, level="year").sort_values("S1314", ascending=False)
    say(
        "  "
        + "; ".join(
            f"{panel.NAMES[g]} {r['S1314']:+.1f} (general {r['S13']:+.1f}, without social security {r['rest']:+.1f})" for g, r in z.head(8).iterrows()
        )
    )
    say(f"  Countries with a social security surplus in 2025: {(z['S1314'] > 0).sum()} of {len(z)}; median {z['S1314'].median():+.1f}.")
    say(f"  Portugal ranks {list(z.index).index('PT') + 1} of {len(z)} by the size of its social security surplus.")
    R["eu2025"] = z[["S13", "S1314", "rest"]].to_dict("index")

    # 5 ---------------------------------------------------------------------------------------------
    section("5. Portugal: components of the social security balance (EUR million)")
    acc = panel.accounts("PT", "S1314")
    comp = decompose.components(acc)
    check = (comp["balance"] - acc["B9"]).abs().max()
    say(f"Identity check: the components reproduce the published balance within EUR {check:.1f} m in every year.")
    for y in (2015, 2019, 2024, 2025):
        c = comp.loc[y]
        say(
            f"  {y}: contributions {m(c['contributions'])}; transfers from the rest of government {m(c['transfers_in'])}; property income {m(c['property_income'])}; "
            f"other revenue {m(c['other_revenue'])}; benefits {m(c['benefits'])}; transfers to the rest of government {m(c['transfers_out'])}; "
            f"other expenditure {m(c['other_expenditure'])}; balance {m(c['balance'])}"
        )
    tr = acc["TR"]
    for y in (2015, 2025):
        say(
            f"  {y}: contributions {comp.loc[y, 'contributions'] / tr[y]:.0%} of revenue, transfers from the rest of government "
            f"{comp.loc[y, 'transfers_in'] / tr[y]:.0%}; contributions minus benefits {m(comp.loc[y, 'contributions'] - comp.loc[y, 'benefits'])}."
        )
    own = decompose.own_balance(comp)
    say(f"Balance without net transfers from the rest of government: 2015 {m(own[2015])}, 2019 {m(own[2019])}, 2025 {m(own[2025])}.")
    for start in (2015, 2019):
        ch = decompose.change(comp, start, 2025)
        say(f"Change {start}-2025: balance {m(ch['balance'])} = " + " + ".join(f"{k} {m(v)}" for k, v in ch[decompose.COMPONENTS].items()))
        R[f"change_{start}"] = ch.to_dict()
    R["components"] = comp.round(1).to_dict("index")
    old_age = acc["D62PAY_GF1002"]
    say(f"Old-age cash benefits paid by social security: 2025 {m(old_age[2025])}, {old_age[2025] / comp.loc[2025, 'benefits']:.0%} of its benefits.")

    # 6 ---------------------------------------------------------------------------------------------
    section("6. Flows between central government and social security (EUR million)")
    cg = panel.accounts("PT", "S1311")
    for y in (2015, 2019, 2024, 2025):
        say(
            f"  {y}: current transfers from central government to social security {m(cg.loc[y, 'D7PAY_S1314'])} (social security records {m(acc.loc[y, 'D73REC'])} "
            f"received from all other subsectors); capital transfers {m(cg.loc[y, 'D9PAY_S1314'])}; property income paid by central government to social security "
            f"{m(cg.loc[y, 'D4PAY_S1314'])}; old-age cash benefits paid by central government {m(cg.loc[y, 'D62PAY_GF1002'])}"
        )
    say(
        f"Central government balance excluding its transfers to social security, 2025: {m(cg.loc[2025, 'B9'] + cg.loc[2025, 'D7PAY_S1314'] + cg.loc[2025, 'D9PAY_S1314'])}."
    )
    gdp25 = panel.economy().loc[("PT", 2025), "B1GQ"]
    excl = cg.loc[2025, "B9"] + cg.loc[2025, "D7PAY_S1314"] + cg.loc[2025, "D9PAY_S1314"]
    say(
        f"As % of GDP, 2025: transfers to social security {cg.loc[2025, 'D7PAY_S1314'] / gdp25:.1%}, old-age benefits paid by central government "
        f"{cg.loc[2025, 'D62PAY_GF1002'] / gdp25:.1%}, central government balance excluding transfers to social security {excl / gdp25:.1%}."
    )
    R["flows"] = cg[["D7PAY_S1314", "D9PAY_S1314", "D4PAY_S1314", "D62PAY_GF1002", "B9"]].round(1).to_dict("index")

    # 7 ---------------------------------------------------------------------------------------------
    section("7. What drove the surplus: contributions, the wage bill, benefits (Portugal)")
    eco = panel.economy().loc["PT"]
    rows = {
        "contributions": comp["contributions"],
        "benefits": comp["benefits"],
        "transfers from the rest of government": comp["transfers_in"],
        "compensation of employees, whole economy": eco["D1"],
        "GDP": eco["B1GQ"],
    }
    rates = {}
    for k, s in rows.items():
        rates[k] = scenario.cagr(s[2015], s[2025], 10)
        say(f"  {k}: 2015 {m(s[2015])}, 2025 {m(s[2025])}, growth {s[2025] / s[2015] - 1:+.0%}, {100 * rates[k]:.2f}% a year")
    ratio = comp["contributions"] / eco["D1"]
    say(
        f"Contributions to Social Security as a share of the economy's wage bill: 2015 {ratio[2015]:.1%}, 2019 {ratio[2019]:.1%}, 2025 {ratio[2025]:.1%}."
    )
    say(
        f"Benefits as a share of GDP: 2015 {comp.loc[2015, 'benefits'] / eco.loc[2015, 'B1GQ']:.1%}, 2025 {comp.loc[2025, 'benefits'] / eco.loc[2025, 'B1GQ']:.1%}; "
        f"contributions: {comp.loc[2015, 'contributions'] / eco.loc[2015, 'B1GQ']:.1%} and {comp.loc[2025, 'contributions'] / eco.loc[2025, 'B1GQ']:.1%}."
    )
    # Annual growth of contributions against the wage bill, 2016-2025
    gc = comp["contributions"].pct_change().loc[2016:2025]
    gw = eco["D1"].pct_change().loc[2016:2025]
    corr = np.corrcoef(gc, gw)[0, 1]
    slope = np.polyfit(gw, gc, 1)[0]
    say(f"Year-on-year growth of contributions against the wage bill, 2016-2025: correlation {corr:.2f}, slope {slope:.2f}.")
    say("  By year (contributions / wage bill growth): " + ", ".join(f"{int(y)} {100 * gc[y]:.1f}/{100 * gw[y]:.1f}" for y in gc.index))
    R["rates"] = rates
    R["ratio"] = ratio.loc[2010:2025].to_dict()
    R["indices"] = {k: (s.loc[2010:2025] / s[2015] * 100).round(2).to_dict() for k, s in rows.items()}

    # 8 ---------------------------------------------------------------------------------------------
    section("8. Scenarios from 2025: years until the social security surplus disappears (arithmetic, not a forecast)")
    c0, t0, s0 = comp.loc[2025, "contributions"], comp.loc[2025, "transfers_in"], comp.loc[2025, "benefits"]
    r0 = comp.loc[2025, "balance"] - c0 - t0 + s0
    rest_2025 = e.loc[2025, "rest"]
    say(
        f"Start 2025: contributions {m(c0)}, transfers in {m(t0)}, benefits {m(s0)}, everything else {m(r0)}; balance {m(comp.loc[2025, 'balance'])}. "
        f"Rest of government {m(rest_2025)}."
    )
    g_t = rates["transfers from the rest of government"]
    grid = {
        "contributions at their 2015-2025 pace": rates["contributions"],
        "contributions at the 2015-2025 pace of the wage bill": rates["compensation of employees, whole economy"],
        "contributions at the 2015-2025 pace of GDP": rates["GDP"],
        "contributions at 4% a year": 0.04,
        "contributions at 3% a year": 0.03,
    }
    benefit_rates = {"benefits at their 2015-2025 pace": rates["benefits"], "benefits at 4% a year": 0.04}
    sc = []
    for bl, gb in benefit_rates.items():
        for cl, gc_ in grid.items():
            y0 = scenario.years_to_zero(c0, t0, s0, r0, gc_, g_t, gb)
            yh = scenario.years_to_zero(c0, t0, s0, r0, gc_, g_t, gb, threshold=-rest_2025)
            p2030 = scenario.path(c0, t0, s0, r0, gc_, g_t, gb, 5)[-1]
            sc.append({"contributions": cl, "g_c": gc_, "benefits": bl, "g_b": gb, "zero": y0, "headline": yh, "b2030": p2030})
            z0 = f"{2025 + y0}" if y0 is not None else "not within 60 years"
            zh = f"{2025 + yh}" if yh is not None else "not within 60 years"
            say(
                f"  {cl} ({100 * gc_:.2f}%), {bl} ({100 * gb:.2f}%): balance 2030 {m(p2030)}; below zero from {z0}; "
                f"below what the rest of government needs for a headline balance from {zh}"
            )
    say(
        f"Transfers from the rest of government grow at their 2015-2025 pace ({100 * g_t:.2f}%) in every scenario; the rest of government stays at its 2025 level in euros."
    )
    for bl, gb in benefit_rates.items():
        g_star = (s0 * gb - t0 * g_t) / c0
        say(f"  Contribution growth that keeps the 2025 surplus constant in euros, {bl} ({100 * gb:.2f}%): {100 * g_star:.2f}% a year.")
        R[f"break_even_{gb:.4f}"] = g_star
    R["scenarios"] = sc

    # 9 ---------------------------------------------------------------------------------------------
    section("9. Quarterly: the in-year pattern (EUR million, not seasonally adjusted)")
    q = panel.quarterly().loc["PT"].copy()
    q = q[q["S1314"].notna()]
    q["rest"] = q["S13"] - q["S1314"]
    say(f"Quarters with subsector data: {q.index.min()} to {q.index.max()} ({len(q)}).")
    say(
        f"Social security in surplus in {(q['S1314'] > 0).sum()} of {len(q)} quarters since {q.index.min()}; since 2015-Q1: "
        f"{(q.loc['2015-Q1':, 'S1314'] > 0).sum()} of {len(q.loc['2015-Q1':])}."
    )
    h1 = q.loc[["2026-Q1", "2026-Q2"]].sum()
    say(f"First half of 2026: general government {m(h1['S13'])}, social security {m(h1['S1314'])}, without social security {m(h1['rest'])}.")
    roll = q[["S13", "S1314", "rest"]].rolling(4).sum().dropna()
    four = roll[(roll["S13"] >= 0) & (roll["rest"] < 0)]
    say(
        f"Four-quarter windows with a general government surplus but a deficit without social security: {len(four)} of {len(roll)}; "
        f"all with a surplus: {(roll['S13'] >= 0).sum()}."
    )
    R["quarterly"] = q.loc["2015-Q1":].round(1).to_dict("index")

    (RESULTS / "results.json").write_text(json.dumps(R, indent=1, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
