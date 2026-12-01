"""Every number in the article, printed in the order it appears, and saved to results/results.json.

    python fetch.py      # pinned inputs from the data registry
    python analysis.py   # about four minutes; prints what output.txt holds

Sections:
 1. Coverage and where the money goes (values, not counts)
 2. The 2018 cut in the direct-award limit, year by year
 3. The pile-up against the price shape of the old regime
 4. Robustness: a narrow window around the change and a local polynomial
 5. Who piles up below the limit
 6. Direct awards priced at or above the limit
 7. The cumulative cap of article 113(2)
 8. Repetition against the market
 9. What a bid is worth: price over base price by number of proposals
10. Direct awards without a value limit: material criteria
11. PPPs: the off-balance stock in the EU and the Portuguese charges
12. The 2026 regime so far
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import bunching
import panel
import prices
import repetition

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
R: dict = {}
LIMITS = {"goods_services": 20_000.0, "works": 30_000.0}
ANALYSIS_YEARS = range(2019, 2026)  # full calendar years under the 2018 regime


def say(text: str) -> None:
    print(text, flush=True)


def eur_m(x: float) -> str:
    return f"EUR {x / 1e6:,.0f} m"


def eur_bn(x: float) -> str:
    return f"EUR {x / 1e9:,.1f} bn"


def section(title: str) -> None:
    say("")
    say(f"== {title}")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = panel.contracts()
    n_all = len(df)
    priced_mask = df["price"].notna() & (df["price"] > 0)
    n_priced = int(priced_mask.sum())
    main_ = df[priced_mask & df["mainland"]].copy()
    del df

    # 1 ---------------------------------------------------------------------------------------------
    section("1. Coverage and where the money goes")
    say(f"Contracts in the extract (signed 2012 to November 2026): {n_all:,}; with a positive price: {n_priced:,}.")
    say(f"Under the mainland Public Contracts Code (no regional regime, no special decree): {len(main_):,} ({len(main_) / n_priced:.1%}).")
    by_regime = main_.groupby("regime").size()
    say(f"By regime: 2008 code {by_regime.get('2008', 0):,}; 2018 code {by_regime.get('2018', 0):,}; 2026 code {by_regime.get('2026', 0):,}.")
    y = main_[(main_["regime"] == "2018") & main_["year"].isin(ANALYSIS_YEARS)]
    total = y["price"].sum()
    say(f"2019-2025, 2018 code, mainland: {len(y):,} contracts worth {eur_bn(total)}.")
    shares = y.groupby("basis")["price"].agg(["size", "sum"])
    shares["count_share"] = shares["size"] / len(y)
    shares["value_share"] = shares["sum"] / total
    labels = {
        "value_direct": "direct award by value",
        "value_consultation": "prior consultation by value",
        "value_open_national": "open or restricted tender below EU thresholds",
        "value_open_eu": "open or restricted tender above EU thresholds",
        "material": "material criteria",
        "framework": "under a framework agreement",
        "other": "other legal bases",
    }
    for k in ["value_direct", "value_consultation", "value_open_national", "value_open_eu", "material", "framework", "other"]:
        s = shares.loc[k]
        say(f"  {labels[k]}: {s['count_share']:.1%} of contracts, {s['value_share']:.1%} of value ({eur_bn(s['sum'])}).")
    R["coverage"] = {
        "contracts": int(n_all),
        "mainland": int(len(main_)),
        "value_2019_2025": float(total),
        "shares": shares[["count_share", "value_share", "sum"]].to_dict("index"),
    }
    direct = y[y["procedure"] == "direct"]
    say(f"Direct awards of any basis, 2019-2025: {len(direct) / len(y):.1%} of contracts, {direct['price'].sum() / total:.1%} of value.")
    say(
        f"Of direct awards, by value: material criteria {direct.loc[direct['basis'] == 'material', 'price'].sum() / direct['price'].sum():.1%}, "
        f"value-based {direct.loc[direct['basis'] == 'value_direct', 'price'].sum() / direct['price'].sum():.1%}."
    )
    yearly = main_.groupby("year")["price"].sum()
    say(f"Contract value per year, mainland code: 2018 {eur_bn(yearly[2018])}, 2025 {eur_bn(yearly[2025])}.")

    goods = main_[main_["family"] == "goods_services"]
    works = main_[main_["family"] == "works"]

    # 2 ---------------------------------------------------------------------------------------------
    section("2. The 2018 cut in the direct-award limit, year by year")
    say("Contracts just below / just above each limit, by signing year (all procedures).")
    event = []
    for yr in range(2012, 2027):
        g = goods[goods["year"] == yr]["price"].to_numpy()
        w = works[works["year"] == yr]["price"].to_numpy()
        row = {"year": yr}
        for name, v, z, band in (("g20", g, 20_000, 500), ("g75", g, 75_000, 1_000), ("w30", w, 30_000, 500), ("w150", w, 150_000, 2_500)):
            a, b = bunching.below_above(v, z, band)
            row[name] = a / b if b else float("nan")
            row[name + "_n"] = (a, b)
        event.append(row)
        say(
            f"  {yr}: goods 20k {row['g20']:.2f} ({row['g20_n'][0]}/{row['g20_n'][1]}); goods 75k {row['g75']:.2f}; "
            f"works 30k {row['w30']:.2f} ({row['w30_n'][0]}/{row['w30_n'][1]}); works 150k {row['w150']:.2f}"
        )
    ev = pd.DataFrame(event)
    g17 = goods[goods["year"] == 2017]["price"]
    say(
        f"2017, goods and services: {int((g17 == 20_000).sum())} of the {int(((g17 >= 20_000) & (g17 < 20_500)).sum())} contracts "
        f"in EUR 20,000-20,500 are priced at exactly EUR 20,000."
    )
    pre, post = ev[ev["year"].between(2012, 2017)], ev[ev["year"].between(2019, 2025)]
    say(
        f"Goods and services at EUR 20,000: ratio {pre['g20'].min():.2f}-{pre['g20'].max():.2f} in 2012-2017, "
        f"{post['g20'].min():.2f}-{post['g20'].max():.2f} in 2019-2025."
    )
    say(f"Works at EUR 30,000: {pre['w30'].min():.2f}-{pre['w30'].max():.2f} before, {post['w30'].min():.2f}-{post['w30'].max():.2f} after.")
    say(
        f"Goods at EUR 75,000 (a limit in both regimes): {pre['g75'].min():.2f}-{pre['g75'].max():.2f} before, "
        f"{post['g75'].min():.2f}-{post['g75'].max():.2f} after."
    )
    R["event"] = ev.drop(columns=[c for c in ev.columns if c.endswith("_n")]).to_dict("records")

    # 3 ---------------------------------------------------------------------------------------------
    section("3. The pile-up against the price shape of the old regime")
    specs = {
        "goods": (goods, (5_000, 15_000), [(15_000, 19_000), (19_000, 20_000), (20_000, 25_000), (25_000, 50_000), (50_000, 75_000)]),
        "works": (works, (5_000, 20_000), [(20_000, 29_000), (29_000, 30_000), (30_000, 40_000), (40_000, 150_000)]),
    }
    R["shift"] = {}
    for name, (frame, ref, bands) in specs.items():
        t = frame[frame["regime"] == "2018"]["price"].to_numpy()
        c = frame[frame["regime"] == "2008"]["price"].to_numpy()
        s = bunching.against_reference(t, c, ref, bands)
        say(f"{name}: 2018-code contracts {len(t):,}; 2008-code contracts {len(c):,}; scaled on EUR {ref[0]:,}-{ref[1]:,}.")
        rows = []
        for (a, b), o, cf, lo, hi in zip(s.bands, s.observed, s.counterfactual, s.lo95, s.hi95, strict=True):
            mid_value = frame[(frame["regime"] == "2018") & (frame["price"] >= a) & (frame["price"] < b)]["price"].mean()
            say(
                f"  EUR {a:,}-{b:,}: observed {o:,.0f}, old shape {cf:,.0f}, ratio {o / cf:.2f}, difference {o - cf:+,.0f} "
                f"(95% {lo:+,.0f} to {hi:+,.0f}); at the band's mean price {eur_m((o - cf) * mid_value)}"
            )
            rows.append({"band": [a, b], "observed": o, "counterfactual": cf, "lo": lo, "hi": hi, "mean_price": mid_value})
        R["shift"][name] = rows
    g = R["shift"]["goods"]
    excess = g[0]["observed"] - g[0]["counterfactual"] + g[1]["observed"] - g[1]["counterfactual"]
    deficit = sum(r["observed"] - r["counterfactual"] for r in g[2:4])
    say(
        f"Goods: {excess:,.0f} more contracts between EUR 15,000 and 20,000 than the old shape predicts; "
        f"{-deficit:,.0f} fewer between EUR 20,000 and 50,000; ratio of the two {excess / -deficit:.1f}."
    )
    full = goods[(goods["regime"] == "2018") & goods["year"].isin(ANALYSIS_YEARS)]
    s7 = bunching.against_reference(
        full["price"].to_numpy(), goods[goods["regime"] == "2008"]["price"].to_numpy(), (5_000, 15_000), [(19_000, 20_000)]
    )
    per_year = (s7.observed[0] - s7.counterfactual[0]) / len(ANALYSIS_YEARS)
    say(
        f"Goods, full years 2019-2025 only: {s7.observed[0]:,.0f} contracts at EUR 19,000-20,000 against {s7.counterfactual[0]:,.0f}; "
        f"about {per_year:,.0f} extra contracts a year."
    )
    R["per_year_excess"] = per_year

    # 4 ---------------------------------------------------------------------------------------------
    section("4. Robustness")
    narrow_t = goods[(goods["regime"] == "2018") & goods["signed"].dt.year.isin([2018, 2019])]["price"].to_numpy()
    narrow_c = goods[(goods["regime"] == "2008") & goods["signed"].dt.year.isin([2016, 2017])]["price"].to_numpy()
    s = bunching.against_reference(narrow_t, narrow_c, (5_000, 15_000), [(19_000, 20_000), (20_000, 25_000)])
    say(
        f"Goods, 2016-2017 under the old code against 2018-2019 under the new: EUR 19,000-20,000 ratio "
        f"{s.observed[0] / s.counterfactual[0]:.2f}; EUR 20,000-25,000 ratio {s.observed[1] / s.counterfactual[1]:.2f}."
    )
    R["narrow"] = {"pile": float(s.observed[0] / s.counterfactual[0]), "above": float(s.observed[1] / s.counterfactual[1])}
    for reg in ("2008", "2018"):
        v = goods[goods["regime"] == reg]["price"].to_numpy()
        est = bunching.estimate(v, 20_000, width=250, lo=8_000, hi=32_000, z_lo=18_500, z_hi=24_000, degree=3, reps=200)
        say(
            f"Local polynomial at EUR 20,000, {reg} code: excess {est.excess:,.0f} (s.e. {est.se_excess:,.0f}), "
            f"{est.excess_ratio:.2f} of the counterfactual in EUR 18,500-20,000; missing above {est.missing:,.0f}."
        )
        R[f"poly_{reg}"] = {"excess": est.excess, "se": est.se_excess, "ratio": est.excess_ratio, "missing": est.missing}
    wv = works[works["regime"] == "2018"]["price"].to_numpy()
    est = bunching.estimate(wv, 30_000, width=500, lo=10_000, hi=50_000, z_lo=28_000, z_hi=35_000, degree=3, reps=200)
    say(f"Local polynomial at EUR 30,000, works, 2018 code: excess {est.excess:,.0f} (s.e. {est.se_excess:,.0f}), ratio {est.excess_ratio:.2f}.")
    in_pile = goods[(goods["regime"] == "2018") & (goods["price"] >= 19_000) & (goods["price"] < 20_000)]
    above = goods[(goods["regime"] == "2018") & (goods["price"] >= 20_000) & (goods["price"] < 21_000)]
    say(
        f"Legal basis of goods contracts at EUR 19,000-20,000: value-based direct award {(in_pile['basis'] == 'value_direct').mean():.1%}; "
        f"at EUR 20,000-21,000: {(above['basis'] == 'value_direct').mean():.1%}, prior consultation {(above['basis'] == 'value_consultation').mean():.1%}."
    )

    # 5 ---------------------------------------------------------------------------------------------
    section("5. Who piles up below the limit (goods and services)")
    gg = goods.copy()
    gg["band"] = gg["municipality_population"].map(lambda p: panel.size_band(p) if p == p else "")
    gg["group"] = np.where(gg["buyer_kind"] == "municipality", "municipality " + gg["band"], gg["buyer_kind"].astype(str))
    order = [
        "municipality under 10k",
        "municipality 10k-25k",
        "municipality 25k-100k",
        "municipality 100k+",
        "parish",
        "municipal_other",
        "education",
        "health",
        "other",
    ]
    groups = []
    for grp in order:
        s_ = gg[gg["group"] == grp]
        t = s_[s_["regime"] == "2018"]
        c = s_[s_["regime"] == "2008"]
        sh = bunching.against_reference(t["price"].to_numpy(), c["price"].to_numpy(), (5_000, 15_000), [(19_000, 20_000), (20_000, 25_000)], reps=200)
        a, b = bunching.below_above(t["price"].to_numpy(), 20_000, 500)
        ty = t[t["year"].isin(ANALYSIS_YEARS)]
        ad_count = (ty["basis"] == "value_direct").mean()
        ad_value = ty.loc[ty["basis"] == "value_direct", "price"].sum() / ty["price"].sum()
        row = {
            "group": grp,
            "n": int(len(t)),
            "pile": float(sh.observed[0] / sh.counterfactual[0]),
            "pile_lo": float((sh.lo95[0] + sh.counterfactual[0]) / sh.counterfactual[0]),
            "pile_hi": float((sh.hi95[0] + sh.counterfactual[0]) / sh.counterfactual[0]),
            "above": float(sh.observed[1] / sh.counterfactual[1]),
            "below_above": a / b,
            "excess": float(sh.observed[0] - sh.counterfactual[0]),
            "ad_count": float(ad_count),
            "ad_value": float(ad_value),
        }
        groups.append(row)
        say(
            f"  {grp}: {len(t):,} contracts; EUR 19-20k vs old shape {row['pile']:.2f} ({row['pile_lo']:.2f}-{row['pile_hi']:.2f}); "
            f"EUR 20-25k {row['above']:.2f}; last-500/first-500 {row['below_above']:.2f}; value-based direct awards "
            f"{ad_count:.0%} of contracts and {ad_value:.0%} of value (2019-2025)"
        )
    R["groups"] = groups
    hy = gg[(gg["buyer_kind"] == "health") & (gg["regime"] == "2018") & gg["year"].isin(ANALYSIS_YEARS)]
    say(
        f"Health bodies, goods and services 2019-2025: framework agreements {hy.loc[hy['basis'] == 'framework', 'price'].sum() / hy['price'].sum():.1%} "
        f"of value, material criteria {hy.loc[hy['basis'] == 'material', 'price'].sum() / hy['price'].sum():.1%}."
    )
    muni = gg[(gg["buyer_kind"] == "municipality") & (gg["regime"] == "2018")]
    say(f"Mainland municipalities matched to INE population: {muni['municipality_code'].nunique()} of 278.")

    # 6 ---------------------------------------------------------------------------------------------
    section("6. Value-based direct awards at or above the limit (2018 code)")
    vd = main_[(main_["regime"] == "2018") & (main_["basis"] == "value_direct") & main_["family"].isin(LIMITS)]
    over = vd[vd["price"] >= vd["family"].map(LIMITS)]
    say(
        f"{len(over):,} of {len(vd):,} ({len(over) / len(vd):.1%}) are priced at or above their limit; "
        f"they total {eur_m(over['price'].sum())}; median price {over['price'].median():,.0f}."
    )
    R["over_limit"] = {"n": int(len(over)), "of": int(len(vd)), "value": float(over["price"].sum())}

    # 7 ---------------------------------------------------------------------------------------------
    section("7. The cumulative cap of article 113(2)")
    base = main_[
        (main_["regime"] == "2018") & main_["family"].isin(LIMITS) & main_["signed"].notna() & (main_["supplier_code"] != "") & (main_["cpv"] != "")
    ].copy()
    base["buyer"], base["supplier"] = base["buyer_nif"].astype(str), base["supplier_code"]
    base["family"] = base["family"].astype(str)
    base["cpv"] = base["cpv"].astype(str)
    base["value_direct"] = base["basis"] == "value_direct"
    cap = {}
    for k in (2, 3, 4, 5):
        out = repetition.cap_flags(base, limit_of=LIMITS, cpv_digits=k)
        o = out[out["signed"].dt.year.between(2020, 2025)]
        cap[k] = {
            "n": int(len(o)),
            "share": float(o["over_cap"].mean()),
            "value": float(o.loc[o["over_cap"], "price"].sum()),
            "value_share": float(o.loc[o["over_cap"], "price"].sum() / o["price"].sum()),
        }
        say(
            f"  'same type' = first {k} CPV digits: {cap[k]['share']:.1%} of {cap[k]['n']:,} value-based direct awards "
            f"(2020-2025) went to a supplier already at the cap; {eur_m(cap[k]['value'])} ({cap[k]['value_share']:.1%} of their value)"
        )
    out = repetition.cap_flags(base, limit_of=LIMITS, cpv_digits=3)
    o = out[out["signed"].dt.year.between(2020, 2025)]
    by_year = o.groupby(o["signed"].dt.year)["over_cap"].mean()
    say("  By year (3 digits): " + ", ".join(f"{int(k)} {v:.1%}" for k, v in by_year.items()))
    by_kind = o.groupby("buyer_kind")["over_cap"].agg(["mean", "size"])
    say("  By buyer: " + ", ".join(f"{k} {r['mean']:.1%} (n={int(r['size']):,})" for k, r in by_kind.iterrows()))
    om = o[o["buyer_kind"] == "municipality"].copy()
    om["band"] = om["municipality_population"].map(lambda p: panel.size_band(p) if p == p else "")
    by_band = om.groupby("band")["over_cap"].mean()
    say("  Municipalities by population: " + ", ".join(f"{k} {v:.1%}" for k, v in by_band.items() if k))
    splits = repetition.same_day_splits(base, limit_of=LIMITS, cpv_digits=3)
    splits = splits[splits["day"].dt.year.between(2020, 2025)]
    say(
        f"  Same pair, same type, same day, each below the limit but together at or above it: {len(splits):,} groups, "
        f"{int(splits['n'].sum()):,} contracts, {eur_m(splits['total'].sum())}."
    )
    R["cap"] = {
        "by_digits": cap,
        "by_year": by_year.to_dict(),
        "by_kind": by_kind["mean"].to_dict(),
        "by_band": by_band.to_dict(),
        "splits": {"groups": int(len(splits)), "contracts": int(splits["n"].sum()), "value": float(splits["total"].sum())},
    }

    # 8 ---------------------------------------------------------------------------------------------
    section("8. Repetition against the market")
    rep = base[base["district"].notna()].copy()
    rep["market"] = rep["division"].astype(str) + "|" + rep["district"].astype(str)
    out = repetition.repetition_vs_market(rep[["buyer", "supplier", "market", "signed"]])
    rep["repeat"], rep["expected"], rep["has_history"] = out["repeat"].to_numpy(), out["expected"].to_numpy(), out["has_history"].to_numpy()
    h = rep[rep["has_history"] & rep["year"].isin(ANALYSIS_YEARS)]
    R["repetition"] = {}
    for lab, mask in (
        ("direct award by value", h["basis"] == "value_direct"),
        ("prior consultation by value", h["basis"] == "value_consultation"),
        ("tender (open or restricted)", h["basis"].isin(["value_open_national", "value_open_eu"])),
        ("material criteria", h["basis"] == "material"),
    ):
        s_ = h[mask]
        R["repetition"][lab] = {"n": int(len(s_)), "observed": float(s_["repeat"].mean()), "expected": float(s_["expected"].mean())}
        say(
            f"  {lab}: {len(s_):,} contracts with a prior contract of the buyer in the market; same supplier again "
            f"{s_['repeat'].mean():.1%}; expected from other buyers' choices {s_['expected'].mean():.1%}; "
            f"ratio {s_['repeat'].mean() / s_['expected'].mean():.1f}"
        )

    # 9 ---------------------------------------------------------------------------------------------
    section("9. What a bid is worth")
    p = main_[(main_["regime"] == "2018") & main_["family"].isin(LIMITS) & (main_["n_lots"] == 1) & (main_["base_price"] > 0)].copy()
    p["ratio"] = p["price"] / p["base_price"]
    comp = p[p["basis"].isin(["value_consultation", "value_open_national", "value_open_eu"])]
    kept = comp[(comp["ratio"] > 0.2) & (comp["ratio"] <= 1.0001) & (comp["proposals"] >= 1)].copy()
    say(f"Competitive procedures, single lot, base price recorded: {len(comp):,}; kept (1+ proposal, price 20-100% of base): {len(kept):,}.")
    kept["y"] = np.log(kept["ratio"])
    kept = kept.join(prices.bidder_dummies(kept["proposals"].astype(int), top=6))
    kept["cell"] = kept["family"].astype(str) + "|" + kept["division"].astype(str) + "|" + kept["year"].astype(str)
    names = ["b2", "b3", "b4", "b5", "b6plus"]
    R["prices"] = {}
    for fam in ("goods_services", "works"):
        res = prices.fit(kept[kept["family"] == fam], "y", names, ["buyer_nif", "cell"], "buyer_nif")
        gaps = prices.gap_vs_single(res)
        R["prices"][fam] = {k: list(v) for k, v in gaps.items()} | {"n": res.n, "clusters": res.clusters}
        say(
            f"  {fam}: n={res.n:,}, {res.clusters:,} buyers. Price relative to one proposal: "
            + ", ".join(f"{k.replace('b', '').replace('plus', '+')} proposals {v[0]:+.1f}% (+/-{v[1]:.1f})" for k, v in gaps.items())
        )
    cp = p[(p["basis"] == "value_consultation") & p["year"].isin(ANALYSIS_YEARS)]
    dist = cp["proposals"].clip(upper=6).value_counts(normalize=True).sort_index()
    say("  Prior consultations 2019-2025, proposals recorded: " + ", ".join(f"{int(k)}{'+' if k == 6 else ''}: {v:.1%}" for k, v in dist.items()))
    pos = cp[cp["proposals"] >= 1]["proposals"].clip(upper=6).value_counts(normalize=True).sort_index()
    gmap = {1: 0.0} | {k: R["prices"]["goods_services"][f"b{k}" if k < 6 else "b6plus"][0] for k in range(2, 7)}
    expected_gap = sum(pos.get(k, 0) * gmap[k] for k in range(1, 7))
    say(
        f"  If a value-based direct award drew the proposals a prior consultation draws (when it records any), its price would be "
        f"{expected_gap:+.1f}% (goods and services)."
    )
    vd_y = vd[vd["year"].isin(ANALYSIS_YEARS) & (vd["family"] == "goods_services")]["price"].sum()
    say(
        f"  Value-based direct awards for goods and services, 2019-2025: {eur_bn(vd_y)}; at that gap, {eur_m(-expected_gap / 100 * vd_y)} "
        f"(about {eur_m(-expected_gap / 100 * vd_y / 7)} a year)."
    )
    pile_value = R["shift"]["goods"][1]
    say(
        f"  The excess contracts in EUR 19,000-20,000 add up to {eur_m((pile_value['observed'] - pile_value['counterfactual']) * pile_value['mean_price'])}; "
        f"at the three-proposal gap ({gmap[3]:+.1f}%) that is {eur_m(-(pile_value['observed'] - pile_value['counterfactual']) * pile_value['mean_price'] * gmap[3] / 100)}."
    )
    R["prices"]["cp_distribution"] = dist.to_dict()
    R["prices"]["expected_gap"] = expected_gap

    # 10 --------------------------------------------------------------------------------------------
    section("10. Direct awards without a value limit: material criteria")
    mat = main_[(main_["regime"] == "2018") & (main_["basis"] == "material")]
    by_year = mat.groupby("year")["price"].sum()
    urgent = mat[mat["legal_basis"].str.contains("24.º, n.º 1, alínea c)", regex=False)]
    exclusive = mat[mat["legal_basis"].str.contains("24.º, n.º 1, alínea e)", regex=False)]
    say("  Material-criteria awards, value by year: " + ", ".join(f"{int(k)} {eur_m(v)}" for k, v in by_year.items() if 2019 <= k <= 2025))
    uy = urgent.groupby("year")["price"].sum()
    say("  Of which urgency, art. 24(1)(c): " + ", ".join(f"{int(k)} {eur_m(v)}" for k, v in uy.items() if 2019 <= k <= 2025))
    ey = exclusive.groupby("year")["price"].sum()
    say("  Of which a single possible supplier, art. 24(1)(e): " + ", ".join(f"{int(k)} {eur_m(v)}" for k, v in ey.items() if 2019 <= k <= 2025))
    m7 = mat[mat["year"].isin(ANALYSIS_YEARS)]
    say(f"  Share of material-criteria contracts 2019-2025 that are direct awards: {(m7['procedure'] == 'direct').mean():.1%}.")
    say(
        f"  2019-2025: material criteria {eur_bn(m7['price'].sum())} against value-based direct awards {eur_bn(vd[vd['year'].isin(ANALYSIS_YEARS)]['price'].sum())}; "
        f"median contract {m7['price'].median():,.0f} against {vd[vd['year'].isin(ANALYSIS_YEARS)]['price'].median():,.0f}."
    )
    R["material"] = {"by_year": by_year.to_dict(), "urgent": uy.to_dict(), "exclusive": ey.to_dict()}
    R["vd_by_year"] = vd.groupby("year")["price"].sum().to_dict()
    say("  Value-based direct awards, value by year: " + ", ".join(f"{int(k)} {eur_m(v)}" for k, v in R["vd_by_year"].items() if 2019 <= k <= 2025))

    # 11 --------------------------------------------------------------------------------------------
    section("11. PPPs off the balance sheet (Eurostat gov_cl_ppp, % of GDP, general government)")
    ppp = panel.ppp_off_balance()
    last = ppp.loc[ppp.index.max()].dropna().sort_values(ascending=False)
    say(f"  {ppp.index.max()}: " + ", ".join(f"{panel.NAMES[k]} {v:.2f}" for k, v in last.items() if v > 0))
    first_year = 2010
    say(
        f"  Portugal {first_year} {ppp.loc[first_year, 'PT']:.2f}, peak {ppp['PT'].max():.2f} in {int(ppp['PT'].idxmax())}, "
        f"{ppp.index.max()} {ppp.loc[ppp.index.max(), 'PT']:.2f}."
    )
    top = ppp.loc[first_year].dropna().sort_values(ascending=False)
    say(f"  {first_year} ranking: " + ", ".join(f"{panel.NAMES[k]} {v:.2f}" for k, v in top.head(4).items()))
    rank_years = [int(yr) for yr in ppp.index if ppp.loc[yr].dropna().idxmax() == "PT"]
    say(f"  Portugal had the largest off-balance stock in the EU in {len(rank_years)} of {len(ppp)} years ({min(rank_years)}-{max(rank_years)}).")
    zeros = [panel.NAMES[k] for k in panel.EU27 if k not in ppp.columns or ppp[k].fillna(0).max() == 0]
    say(f"  Countries reporting none in any year: {len(zeros)} ({', '.join(zeros)}).")
    R["ppp"] = {str(k): v for k, v in ppp.round(3).to_dict("index").items()}

    # 12 --------------------------------------------------------------------------------------------
    section("12. The 2026 code so far")
    n26 = main_[main_["regime"] == "2026"]
    vd26 = n26[(n26["basis"] == "value_direct") & (n26["family"] == "goods_services")]
    say(
        f"  Contracts registered under Decreto-Lei 177/2026 by 29 November 2026: {len(n26):,}; value-based direct awards for goods "
        f"and services {len(vd26):,}, of which at EUR 20,000-75,000: {int(((vd26['price'] >= 20_000) & (vd26['price'] < 75_000)).sum()):,}."
    )
    R["regime_2026"] = {"n": int(len(n26)), "vd_goods": int(len(vd26))}

    (RESULTS / "results.json").write_text(json.dumps(R, indent=1, default=float) + "\n", encoding="utf-8")
    groups_frame = pd.DataFrame(groups)
    groups_frame.to_csv(RESULTS / "groups.csv", index=False)
    ev.to_csv(RESULTS / "event.csv", index=False)


if __name__ == "__main__":
    main()
