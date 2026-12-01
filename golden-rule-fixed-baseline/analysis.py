"""Print every number in the article (output.txt) and write results/results.json for the figures.

    python analysis.py > output.txt

Sections:
 1. data coverage
 2. what the 2010-2014 consolidations cut, in euros, as a share of 2010 GDP
 3. cumulative net public investment, 2011-2020 and 2021-2025
 4. the incentive: how much an investment cut buys under each design, and the 2014 replay
 5. allowed deficits in 2025 under the four designs
 6. debt each design converges to
 7. the perimeter: balances with and without social security funds
 8. Germany, 2019-2025
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from panel import EU27, NAMES, PERIPHERY, build
from rules import DESIGNS, LABELS, allowed, investment_credit, steady_state_debt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OTHERS = [c for c in EU27 if c not in PERIPHERY]


def weighted(df: pd.DataFrame, col: str, weight: str = "gdp_meur") -> float:
    d = df[[col, weight]].dropna()
    return float((d[col] * d[weight]).sum() / d[weight].sum())


def section(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def consolidation(panel: pd.DataFrame, start: int = 2010, end: int = 2014) -> pd.DataFrame:
    """Change in each budget component between two years, in euros, as % of start-year GDP.

    Improvement in the balance = revenue (without capital transfers received) - other primary spending
    - investment - interest - net capital transfers paid; the identity holds exactly.
    """
    rows = []
    for geo, g in panel.groupby("geo"):
        a = g[g.year == start].iloc[0]
        b = g[g.year == end].iloc[0]
        if any(pd.isna(x[c]) for x in (a, b) for c in ("TR", "TE", "P51G", "D41PAY", "D9PAY", "D9REC", "gdp_meur")):
            continue

        def lvl(row, expr):
            return expr(row) * row["gdp_meur"] / 100

        comps = {
            "revenue": lambda r: r["TR"] - r["D9REC"],
            "other_primary": lambda r: r["TE"] - r["P51G"] - r["D41PAY"] - r["D9PAY"],
            "investment": lambda r: r["P51G"],
            "interest": lambda r: r["D41PAY"],
            "net_cap_transfers": lambda r: r["D9PAY"] - r["D9REC"],
        }
        base = a["gdp_meur"]
        ch = {k: (lvl(b, f) - lvl(a, f)) / base * 100 for k, f in comps.items()}
        improvement = ch["revenue"] - ch["other_primary"] - ch["investment"] - ch["interest"] - ch["net_cap_transfers"]
        direct = ((b["B9"] * b["gdp_meur"]) - (a["B9"] * a["gdp_meur"])) / 100 / base * 100
        spend_cut = -(ch["other_primary"] + ch["investment"])
        rows.append(
            {
                "geo": geo,
                "improvement": improvement,
                "identity_error": improvement - direct,
                **{f"d_{k}": v for k, v in ch.items()},
                "primary_spending_cut": spend_cut,
                "inv_share_of_cut": (-ch["investment"] / spend_cut) if spend_cut > 0 else np.nan,
                "inv_share_of_spending": a["P51G"] / (a["TE"] - a["D41PAY"] - a["D9PAY"]),
                "inv_change_pct": (lvl(b, comps["investment"]) / lvl(a, comps["investment"]) - 1) * 100,
                "other_change_pct": (lvl(b, comps["other_primary"]) / lvl(a, comps["other_primary"]) - 1) * 100,
                "gdp_change_pct": (b["gdp_meur"] / a["gdp_meur"] - 1) * 100,
                "gdp_start": base,
            }
        )
    return pd.DataFrame(rows).set_index("geo")


def group_consolidation(c: pd.DataFrame, members: list[str]) -> dict:
    s = c.loc[[m for m in members if m in c.index]]
    w = s["gdp_start"]
    agg = {k: float((s[k] * w).sum() / w.sum()) for k in s.columns if k.startswith("d_") or k in ("improvement", "primary_spending_cut")}
    agg["inv_share_of_cut"] = -agg["d_investment"] / agg["primary_spending_cut"] if agg["primary_spending_cut"] > 0 else float("nan")
    agg["inv_share_of_spending"] = float((s["inv_share_of_spending"] * w).sum() / w.sum())
    return agg


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    p = build()
    out: dict = {"names": NAMES, "periphery": PERIPHERY}

    section("1. Data coverage")
    print(f"Country-years: {len(p)} ({p.geo.nunique()} countries, {p.year.min()}-{p.year.max()})")
    for col in ["TR", "TE", "B9", "P51G", "P51C", "D41PAY", "D9PAY", "D9REC", "B9_S1314", "gdp_meur"]:
        print(f"  {col:9s} non-missing {p[col].notna().sum():4d} of {len(p)}")
    miss = p[p["B9"].isna()][["geo", "year"]]
    print(f"Missing balance cells: {', '.join(f'{r.geo} {r.year}' for r in miss.itertuples())}")

    section("2. What the 2010-2014 consolidations cut (changes in euros, % of 2010 GDP)")
    c = consolidation(p)
    print(f"Largest identity error (balance change vs sum of components): {c['identity_error'].abs().max():.2e} pp")
    groups = {"EU27": EU27, "Periphery": PERIPHERY, "Other 21": OTHERS}
    out["consolidation_groups"] = {}
    for name, members in groups.items():
        g = group_consolidation(c, members)
        out["consolidation_groups"][name] = g
        print(
            f"{name:10s} balance improved {g['improvement']:+.2f}; revenue {g['d_revenue']:+.2f}, other primary spending {-g['d_other_primary']:+.2f}, "
            f"investment {-g['d_investment']:+.2f}, interest {-g['d_interest']:+.2f}, net capital transfers {-g['d_net_cap_transfers']:+.2f} "
            f"| primary spending cut {g['primary_spending_cut']:+.2f}; investment share of that cut {g['inv_share_of_cut']:.1%} "
            f"vs share of primary spending in 2010 {g['inv_share_of_spending']:.1%}"
        )
    print()
    print("By country (sorted by investment share of the primary-spending cut):")
    cc = c.sort_values("inv_share_of_cut", ascending=False)
    for geo, r in cc.iterrows():
        share = "   n/a (spending rose)" if math.isnan(r.inv_share_of_cut) else f"{r.inv_share_of_cut:7.1%}"
        print(
            f"  {NAMES[geo]:12s} improvement {r.improvement:+6.2f}  investment {-r.d_investment:+5.2f}  other primary {-r.d_other_primary:+6.2f}  "
            f"revenue {r.d_revenue:+5.2f}  inv share of cut {share}  inv share of spending {r.inv_share_of_spending:5.1%}  "
            f"investment in euros {r.inv_change_pct:+6.1f}%  other primary in euros {r.other_change_pct:+6.1f}%  nominal GDP {r.gdp_change_pct:+5.1f}%"
        )
    gap = c["inv_change_pct"] - c["other_change_pct"]
    print(
        f"Investment grew less (or fell more) in euros than other primary spending in {(gap < 0).sum()} of {len(c)} countries; "
        f"median gap {gap.median():+.1f} percentage points; in the periphery {', '.join(f'{NAMES[g]} {gap[g]:+.0f}' for g in PERIPHERY)}"
    )
    lv = p[p.year.isin([2010, 2014])].assign(
        inv_eur=lambda d: d.P51G * d.gdp_meur / 100, oth_eur=lambda d: (d.TE - d.P51G - d.D41PAY - d.D9PAY) * d.gdp_meur / 100
    )
    for name, members in groups.items():
        s = lv[lv.geo.isin(members)].groupby("year")[["inv_eur", "oth_eur"]].sum()
        print(
            f"{name:10s} 2010-2014 in euros: investment {(s.loc[2014, 'inv_eur'] / s.loc[2010, 'inv_eur'] - 1):+.1%}, "
            f"other primary spending {(s.loc[2014, 'oth_eur'] / s.loc[2010, 'oth_eur'] - 1):+.1%}"
        )
    print("Robustness to the window (changes in euros):")
    for w0, w1 in [(2009, 2013), (2010, 2014), (2011, 2015), (2010, 2016), (2009, 2016)]:
        lw = p[p.year.isin([w0, w1])].assign(
            inv_eur=lambda d: d.P51G * d.gdp_meur / 100, oth_eur=lambda d: (d.TE - d.P51G - d.D41PAY - d.D9PAY) * d.gdp_meur / 100
        )
        parts = []
        for name, members in groups.items():
            s = lw[lw.geo.isin(members)].groupby("year")[["inv_eur", "oth_eur"]].sum()
            parts.append(
                f"{name} investment {(s.loc[w1, 'inv_eur'] / s.loc[w0, 'inv_eur'] - 1):+.1%} / other {(s.loc[w1, 'oth_eur'] / s.loc[w0, 'oth_eur'] - 1):+.1%}"
            )
        cw = consolidation(p, w0, w1)
        gw = cw["inv_change_pct"] - cw["other_change_pct"]
        print(f"  {w0}-{w1}: " + "; ".join(parts) + f"; investment behind other spending in {(gw < 0).sum()} of {len(cw)} countries")
    worst = c["identity_error"].abs().idxmax()
    print(
        f"(The largest identity gap, {c.loc[worst, 'identity_error']:+.2f} pp in {NAMES[worst]}, comes from rounding in the published percentages.)"
    )
    n_cut_inv = int((c["d_investment"] < 0).sum())
    n_spend_cut = int((c["primary_spending_cut"] > 0).sum())
    over = c[(c["primary_spending_cut"] > 0) & (c["inv_share_of_cut"] > c["inv_share_of_spending"])]
    print(f"Countries that cut investment in euros 2010-2014: {n_cut_inv} of {len(c)}")
    print(
        f"Countries whose primary spending fell: {n_spend_cut}; of these, investment's share of the cut exceeded its share of spending in {len(over)}"
    )
    out["consolidation"] = c.reset_index().to_dict(orient="records")

    section("3. Cumulative net public investment (sum of yearly P51G - P51C, % of GDP)")
    cum = p.assign(period=np.where(p.year.between(2011, 2020), "2011-2020", np.where(p.year >= 2021, "2021-2025", "other")))
    cum = cum[cum.period != "other"].groupby(["geo", "period"])["inet"].sum().unstack()
    cum = cum.sort_values("2011-2020")
    for geo, r in cum.iterrows():
        print(f"  {NAMES[geo]:12s} 2011-2020 {r['2011-2020']:+6.1f}   2021-2025 {r['2021-2025']:+5.1f}")
    neg = cum[cum["2011-2020"] < 0].index.tolist()
    print(f"Negative over 2011-2020 (public capital stock shrinking net of depreciation): {', '.join(NAMES[g] for g in neg)}")
    eu_inet = p.groupby("year").apply(lambda d: weighted(d, "inet"), include_groups=False)
    eu_gross = p.groupby("year").apply(lambda d: weighted(d, "P51G"), include_groups=False)
    for y in (1995, 2000, 2007, 2009, 2013, 2016, 2019, 2021, 2024, 2025):
        print(f"  EU27 GDP-weighted {y}: gross {eu_gross[y]:.2f}  net {eu_inet[y]:.2f}")
    print(
        f"  EU27 GDP-weighted net investment, mean of 2015-2019: {eu_inet.loc[2015:2019].mean():.2f}; depreciation, mean of 2015-2025: {(eu_gross - eu_inet).loc[2015:2025].mean():.2f}"
    )
    out["cumulative_inet"] = cum.reset_index().to_dict(orient="records")
    out["eu_series"] = {"year": eu_inet.index.tolist(), "net": eu_inet.round(4).tolist(), "gross": eu_gross.round(4).tolist()}
    per_series = {}
    for geo in PERIPHERY + ["DE"]:
        g = p[p.geo == geo]
        per_series[geo] = {"year": g.year.tolist(), "net": g.inet.round(4).tolist(), "gross": g.P51G.round(4).tolist()}
    out["country_series"] = per_series

    section("4. The incentive: what an investment cut buys under each design")
    for d in DESIGNS:
        print(f"  {LABELS[d]:32s} one point of investment cut improves the slack by {investment_credit(d):+.1f} points")
    print()
    print("Replay of 2014 with each country's 2000-2007 average net investment as the fixed baseline:")
    base07 = p[p.year.between(2000, 2007)].groupby("geo")["inet"].mean()
    y14 = p[p.year == 2014].set_index("geo")
    replay = []
    for geo in EU27:
        r = y14.loc[geo]
        bslack_ceiling = allowed("deficit_rule", r.P51G, r.inet) - r.deficit
        bslack_fixed = allowed("fixed_baseline", r.P51G, r.inet, base07[geo]) - r.deficit
        replay.append(
            {
                "geo": geo,
                "inet_2014": r.inet,
                "inet_base": base07[geo],
                "deficit_2014": r.deficit,
                "slack_ceiling": bslack_ceiling,
                "slack_fixed": bslack_fixed,
                "inv_cut_share": float(-c.loc[geo, "d_investment"] / c.loc[geo, "improvement"]) if c.loc[geo, "improvement"] > 0 else np.nan,
            }
        )
    replay = pd.DataFrame(replay).set_index("geo")
    for geo in PERIPHERY + ["DE", "FR", "NL", "AT"]:
        r = replay.loc[geo]
        share = "n/a" if math.isnan(r.inv_cut_share) else f"{r.inv_cut_share:.0%}"
        print(
            f"  {NAMES[geo]:12s} net investment 2014 {r.inet_2014:+.2f} vs 2000-07 baseline {r.inet_base:+.2f}; deficit {r.deficit_2014:.2f}; "
            f"slack under ceiling {r.slack_ceiling:+.2f}, under fixed baseline {r.slack_fixed:+.2f}; share of the 2010-14 improvement bought by investment cuts {share}"
        )
    per = group_consolidation(c, PERIPHERY)
    print(
        f"Periphery as a whole: of the {per['improvement']:.2f} points of balance improvement, investment cuts supplied {-per['d_investment']:.2f} "
        f"({-per['d_investment'] / per['improvement']:.0%}); under the ceiling those points counted as compliance, under the three golden-rule designs they count zero."
    )
    tighter = replay[replay.slack_fixed < replay.slack_ceiling]
    print(
        f"Countries where the fixed-baseline rule would have been tighter than the ceiling in 2014 (net investment below its 2000-07 average): {len(tighter)} of 27"
    )
    out["replay_2014"] = replay.reset_index().to_dict(orient="records")

    section("5. Allowed deficits in 2025 under the four designs (baseline: 2015-2019 average net investment)")
    y25 = p[p.year == 2025].set_index("geo")
    base19 = p[p.year.between(2015, 2019)].groupby("geo")["inet"].mean()
    base24 = p[p.year.between(2022, 2024)].groupby("geo")["inet"].mean()
    rows = []
    for geo in EU27:
        r = y25.loc[geo]
        row = {"geo": geo, "deficit": r.deficit, "P51G": r.P51G, "inet": r.inet, "base19": base19[geo], "base24": base24[geo]}
        for d in DESIGNS:
            row[d] = allowed(d, r.P51G, r.inet, base19[geo])
        row["fixed_baseline_24"] = allowed("fixed_baseline", r.P51G, r.inet, base24[geo])
        rows.append(row)
    a25 = pd.DataFrame(rows).set_index("geo")
    valid = a25.dropna(subset=["deficit"])
    print(f"Countries with a 2025 balance: {len(valid)} (Denmark's 2025 balance is not yet published)")
    for d in DESIGNS + ["fixed_baseline_24"]:
        breaches = valid[valid["deficit"] > valid[d] + 1e-9]
        print(
            f"  {d:18s} mean allowed {valid[d].mean():5.2f}  median {valid[d].median():5.2f}  breaches {len(breaches):2d}: {', '.join(NAMES[g] for g in breaches.index)}"
        )
    extra_gross = a25["golden_gross"] - a25["deficit_rule"]
    extra_net = a25["golden_net"] - a25["deficit_rule"]
    print(
        f"Room a gross golden rule adds over the ceiling on day one: mean {extra_gross.mean():+.2f}, min {extra_gross.min():+.2f} ({NAMES[extra_gross.idxmin()]}), max {extra_gross.max():+.2f} ({NAMES[extra_gross.idxmax()]}); positive in {(extra_gross > 0).sum()} of 27"
    )
    print(
        f"Room a net golden rule adds over the ceiling on day one: mean {extra_net.mean():+.2f}, positive in {(extra_net > 0).sum()} of 27 (a net golden rule is tighter than the ceiling almost everywhere)"
    )
    print(
        f"Fixed-baseline rule vs ceiling in 2025: mean difference {(a25['fixed_baseline'] - a25['deficit_rule']).mean():+.2f} (net investment in 2025 against 2015-19)"
    )
    gw = {d: weighted(y25.assign(**{d: a25[d]}).reset_index(), d) for d in DESIGNS}
    print("GDP-weighted allowed deficit: " + "; ".join(f"{LABELS[d]} {gw[d]:.2f}" for d in DESIGNS))
    print(
        f"EU27 GDP-weighted 2025: gross investment {weighted(y25.reset_index(), 'P51G'):.2f}, net {weighted(y25.reset_index(), 'inet'):.2f}, deficit {weighted(y25.reset_index(), 'deficit'):.2f}"
    )
    out["allowed_2025"] = a25.reset_index().to_dict(orient="records")

    section("6. Debt each design converges to if the allowed deficit is used every year")
    span = p[p.year.between(2015, 2025)]
    gbar = span.groupby("geo")["g_nom"].apply(lambda s: (np.prod(1 + s.dropna() / 100) ** (1 / s.notna().sum()) - 1) * 100)
    ibar = span.groupby("geo")[["P51G", "inet"]].mean()
    ss = []
    for geo in EU27:
        g = gbar[geo]
        row = {"geo": geo, "g": g}
        row["deficit_rule"] = steady_state_debt(3.0, g)
        row["golden_gross"] = steady_state_debt(ibar.loc[geo, "P51G"], g)
        row["golden_net"] = steady_state_debt(max(ibar.loc[geo, "inet"], 0.0), g)
        ss.append(row)
    ss = pd.DataFrame(ss).set_index("geo")
    eu_g = (np.prod(1 + span.groupby("year").apply(lambda d: d.gdp_meur.sum(), include_groups=False).pct_change().dropna()) ** (1 / 10) - 1) * 100
    eu_gross = weighted(span, "P51G")
    eu_net = weighted(span, "inet")
    print(f"EU27 aggregate nominal growth 2015-2025: {eu_g:.2f}% a year; mean gross investment {eu_gross:.2f}, net {eu_net:.2f} (GDP-weighted)")
    for lab, d in [("3% ceiling", 3.0), ("gross golden rule", eu_gross), ("net golden rule", eu_net)]:
        print(f"  {lab:18s} deficit {d:.2f} -> debt converges to {steady_state_debt(d, eu_g):6.1f}% of GDP")
    half = math.log(2) / math.log(1 + eu_g / 100)
    print(f"Half-life of the gap to the steady state at that growth: {half:.0f} years")
    for g_alt in (3.0, 4.0):
        print(
            f"  at {g_alt:.0f}% growth: ceiling {steady_state_debt(3.0, g_alt):.0f}, gross {steady_state_debt(eu_gross, g_alt):.0f}, net {steady_state_debt(eu_net, g_alt):.0f}"
        )
    print("Per country (growth, ceiling, gross, net):")
    for geo, r in ss.sort_values("golden_gross", ascending=False).iterrows():
        print(f"  {NAMES[geo]:12s} g {r.g:5.2f}  ceiling {r.deficit_rule:6.1f}  gross {r.golden_gross:6.1f}  net {r.golden_net:6.1f}")
    out["steady_state"] = ss.reset_index().to_dict(orient="records")
    out["steady_state_eu"] = {"g": eu_g, "gross": eu_gross, "net": eu_net}

    section("7. The perimeter: balances with and without social security funds, 2024-2025")
    per_rows = []
    for yr in (2024, 2025):
        yy = p[p.year == yr].set_index("geo")
        for geo in EU27:
            r = yy.loc[geo]
            if pd.isna(r.B9) or pd.isna(r.B9_S1314):
                continue
            per_rows.append({"geo": geo, "year": yr, "balance": r.B9, "ss_funds": r.B9_S1314, "without_ss": r.B9 - r.B9_S1314})
    perim = pd.DataFrame(per_rows)
    p25 = perim[perim.year == 2025].set_index("geo").sort_values("ss_funds", ascending=False)
    for geo, r in p25.head(10).iterrows():
        print(f"  {NAMES[geo]:12s} 2025 balance {r.balance:+5.1f}  social security funds {r.ss_funds:+4.1f}  rest of government {r.without_ss:+5.1f}")
    flips = p25[(p25.balance >= 0) & (p25.without_ss < 0)]
    print(f"2025 surplus that becomes a deficit without social security funds: {', '.join(NAMES[g] for g in flips.index) or 'none'}")
    flips3 = p25[(p25.balance >= -3) & (p25.without_ss < -3)]
    print(f"2025 deficit within 3% that exceeds 3% without social security funds: {', '.join(NAMES[g] for g in flips3.index) or 'none'}")
    pt = perim[perim.geo == "PT"]
    for r in pt.itertuples():
        print(f"  Portugal {r.year}: balance {r.balance:+.1f}, social security funds {r.ss_funds:+.1f}, rest {r.without_ss:+.1f}")
    print("Subsector balances are not consolidated with each other; the difference is an approximation of the rest of government.")
    out["perimeter"] = perim.to_dict(orient="records")

    section("8. Germany, 2019-2025")
    de = p[(p.geo == "DE") & (p.year >= 2019)]
    for r in de.itertuples():
        eur = r.P51G * r.gdp_meur / 100 / 1000
        print(
            f"  {r.year}: gross investment {r.P51G:.2f}% of GDP (EUR {eur:.1f} bn), depreciation {r.P51C:.2f}, net {r.inet:+.2f}, balance {r.B9:+.2f}"
        )
    d24, d25 = de[de.year == 2024].iloc[0], de[de.year == 2025].iloc[0]
    print(
        f"Change 2024-2025 in gross investment: EUR {(d25.P51G * d25.gdp_meur - d24.P51G * d24.gdp_meur) / 100 / 1000:+.1f} bn (all general government)"
    )

    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
