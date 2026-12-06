"""Every number in the article: the winner's curse in German onshore wind tenders, US offshore wind lease sales and
New York's renewable energy contracts, read with the order statistics of the selected bids.

    python fetch.py build && python auction_numbers.py > output.txt

Writes results/results.json for figures.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import selection as sel

HERE = Path(__file__).resolve().parent
DERIVED = HERE / "derived"
RESULTS = HERE / "results"
SEED = 20261206
OVERSUBSCRIBED = 1.0  # rounds with more bid volume than tendered volume: the lowest bids were selected
GONE = ("Cancelled", "Relinquished")


def head(title: str) -> None:
    print(f"\n== {title}")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- order statistics


def theory(out: dict) -> None:
    head("Order statistics: how far the selected bids sit from the average")
    shares = [0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1]
    for s in shares:
        print(
            f"lowest share s = {s:.1f}: mean shortfall h(s) = {sel.h(s):.3f} sigma,"
            f" spread of the selected {sel.tail_sd(s):.3f} sigma, ratio {sel.h(s) / sel.tail_sd(s):.2f}"
        )
    out["theory"] = {
        "s": np.linspace(0.02, 1.0, 99).round(4).tolist(),
        "h": sel.h(np.linspace(0.02, 1.0, 99)).round(5).tolist(),
    }
    for n in (2, 5, 10, 14):
        e = -sel.expected_order_stat(1, n)
        sim = sel.simulate_winners(n, 1, 1.0, 200_000, SEED).mean()
        print(f"highest of {n:2d} estimates: E = {e:.3f} sigma by integration, {sim:.3f} by simulation")
    # the 2022 New York Bight sale: 14 bidders, 6 leases
    k, n = 6, 14
    e = np.mean([-sel.expected_order_stat(j, n) for j in range(1, k + 1)])
    sim = sel.simulate_winners(n, k, 1.0, 200_000, SEED).mean()
    print(f"mean of the {k} highest of {n}: {e:.3f} sigma by integration, {sim:.3f} by simulation")
    out["ny_bight_selection"] = e
    # a sample drawn for the first figure: 2,000 estimates, the lowest 40% selected
    rng = np.random.default_rng(SEED)
    draws = rng.normal(0.0, 1.0, 2000)
    cut = np.quantile(draws, 0.4)
    out["theory_draws"] = draws.round(4).tolist()
    print(
        f"illustration: 2,000 normal draws, lowest 40% selected: selected mean {draws[draws <= cut].mean():.3f},"
        f" all {draws.mean():.3f}, h(0.4) = {sel.h(0.4):.3f}"
    )


# ---------------------------------------------------------------- Germany


def germany(out: dict) -> None:
    d = pd.read_csv(
        DERIVED / "de_rounds.csv", parse_dates=["date", "announced", "deadline_no_penalty", "deadline_final"]
    )
    head("Germany: onshore wind tenders, Bundesnetzagentur")
    full = d[d["source"] == "workbook"].copy()
    print(
        f"{len(d)} bidding dates, {d['date'].min():%B %Y} to {d['date'].max():%B %Y};"
        f" {len(full)} with the workbook's bid statistics (to {full['date'].max():%B %Y})"
    )
    d["comp"] = d["bid_kw"] / d["volume_kw"]
    d["s"] = (d["award_kw"] / d["bid_kw"]).clip(upper=1.0)
    d["h"] = sel.h(d["s"].clip(upper=0.999))
    d["gap"] = d["bid_mean"] - d["award_mean"]
    over = d["comp"] > 1
    print(f"rounds with more bid volume than tendered volume: {int(over.sum())} of {len(d)}")
    print(f"tendered volume: {d['volume_kw'].sum() / 1e6:.1f} GW, awarded {d['award_kw'].sum() / 1e6:.1f} GW")

    def row(r: pd.Series) -> str:
        bm = "  n/a" if pd.isna(r["bid_mean"]) else f"{r['bid_mean']:.2f}"
        gap = "  n/a" if pd.isna(r["gap"]) else f"{r['gap']:+.3f}"
        real = "" if pd.isna(r["realisation"]) else f", realised {r['realisation']:.1f}%"
        return (
            f"{r['date']:%Y-%m}: ceiling {r['ceiling']:.2f}, bid/tendered {r['comp']:.2f}, awarded share of bids"
            f" {r['s']:.3f}, h {r['h']:.3f}, mean bid {bm}, mean award {r['award_mean']:.2f}, gap {gap}{real}"
        )

    print("round by round (ct/kWh):")
    for _, r in d.iterrows():
        print("  " + row(r))

    # selection where it bites
    sel_rows = d[(d["comp"] > OVERSUBSCRIBED) & d["gap"].notna()].copy()
    sel_rows["sigma_gap"] = [
        sel.sigma_from_gap(a, b, s) for a, b, s in sel_rows[["bid_mean", "award_mean", "s"]].values
    ]
    sel_rows["sigma_cut"] = [
        sel.sigma_from_cutoff(a, c, s) for a, c, s in sel_rows[["bid_mean", "award_bid_max", "s"]].values
    ]
    head("Germany: rounds with more volume bid than tendered")
    for _, r in sel_rows.iterrows():
        print(
            f"  {r['date']:%Y-%m}: s {r['s']:.3f}, h {r['h']:.3f}, gap {r['gap']:.3f} ct, sigma from the gap"
            f" {r['sigma_gap']:.3f}, from the highest award {r['sigma_cut']:.3f}"
        )
    periods = {
        "2017 (citizens' privileges)": sel_rows["date"].dt.year == 2017,
        "Feb 2018 to Aug 2024": sel_rows["date"].between("2018-01-01", "2024-10-31"),
        "Nov 2024 to Aug 2026": sel_rows["date"] >= "2024-11-01",
    }
    fit = {}
    for name, m in periods.items():
        g = sel_rows[m]
        slope = float((g["gap"] * g["h"]).sum() / (g["h"] ** 2).sum())
        fit[name] = slope
        print(
            f"  {name}: {len(g)} rounds, mean h {g['h'].mean():.3f}, mean gap {g['gap'].mean():.3f} ct,"
            f" sigma through the origin {slope:.3f} ct/kWh"
        )
    agree = sel_rows[sel_rows["date"].between("2024-11-01", "2026-02-01")]
    print(
        "  agreement of the two sigma estimates, Nov 2024 to Feb 2026: ratio cutoff/gap"
        f" {(agree['sigma_cut'] / agree['sigma_gap']).min():.2f} to"
        f" {(agree['sigma_cut'] / agree['sigma_gap']).max():.2f}"
    )
    aug = sel_rows[sel_rows["date"] == "2026-08-01"].iloc[0]
    print(
        f"  Aug 2026: highest winning bid {aug['award_bid_max']:.2f}, mean bid {aug['bid_mean']:.2f},"
        f" highest bid {aug['bid_max']:.2f}, ceiling {aug['ceiling']:.2f} ct/kWh"
    )
    late = sel_rows[sel_rows["date"] >= "2026-05-01"]
    print(
        "  May and Aug 2026: ratio cutoff/gap "
        + ", ".join(f"{r['date']:%b %Y} {r['sigma_cut'] / r['sigma_gap']:.2f}" for _, r in late.iterrows())
    )

    head("Germany: award values, the common movement")
    y17 = d[d["date"].dt.year == 2017]
    print(
        f"2017: mean award {y17['award_mean'].iloc[0]:.2f} (May) to {y17['award_mean'].iloc[-1]:.2f} (Nov),"
        f" change {y17['award_mean'].iloc[-1] - y17['award_mean'].iloc[0]:+.2f} ct;"
        f" bid/tendered {y17['comp'].min():.2f} to {y17['comp'].max():.2f};"
        f" citizens' share of awarded volume {(y17['award_beg_kw'] / y17['award_kw']).min():.1%} to"
        f" {(y17['award_beg_kw'] / y17['award_kw']).max():.1%}"
    )
    ceil = d[d["date"].between("2023-02-01", "2024-08-01")]
    print(
        f"Feb 2023 to Aug 2024 (ceiling 7.35): bid/tendered {ceil['comp'].min():.2f} to {ceil['comp'].max():.2f},"
        f" mean award {ceil['award_mean'].min():.2f} to {ceil['award_mean'].max():.2f}"
    )
    n24 = d[d["date"] == "2024-11-01"].iloc[0]
    a26 = d[d["date"] == "2026-08-01"].iloc[0]
    n26 = d[d["date"] == "2026-11-01"].iloc[0]
    print(
        f"Nov 2024 to Nov 2026: mean award {n24['award_mean']:.2f} to {n26['award_mean']:.2f}"
        f" ({n26['award_mean'] / n24['award_mean'] - 1:+.1%}); mean bid {n24['bid_mean']:.2f} (Nov 2024) to"
        f" {a26['bid_mean']:.2f} (Aug 2026), change {a26['bid_mean'] - n24['bid_mean']:+.2f} ct"
    )
    print(
        f"Aug 2026: selection gap {a26['gap']:.2f} ct is {a26['gap'] / (n24['bid_mean'] - a26['bid_mean']):.1%} of"
        f" the fall in the mean bid since Nov 2024 and {a26['gap'] / a26['award_mean']:.1%} of the mean award"
    )
    recent = d[d["date"] >= "2025-11-01"]
    print(
        f"Nov 2025 to Nov 2026: bid/tendered {recent['comp'].min():.2f} to {recent['comp'].max():.2f},"
        f" awarded share {recent['s'].min():.3f} to {recent['s'].max():.3f}, h {recent['h'].min():.3f} to"
        f" {recent['h'].max():.3f}; bids per round {int(recent['n_bids'].min())} to {int(recent['n_bids'].max())}"
    )
    print(
        f"2017 rounds: h {y17['h'].min():.3f} to {y17['h'].max():.3f}, gap {y17['gap'].min():.3f} to"
        f" {y17['gap'].max():.3f} ct"
    )

    head("Germany: realisation of the awards (rounds of 2017 to 2021)")
    r = d[d["realisation"].notna()].copy()
    groups = {
        "2017, citizens' privileges": r["date"].dt.year == 2017,
        "Feb 2018": r["date"] == "2018-02-01",
        "May 2018 to Sep 2021, oversubscribed": (r["date"] > "2018-02-01") & (r["comp"] > OVERSUBSCRIBED),
        "May 2018 to Sep 2021, not oversubscribed": (r["date"] > "2018-02-01") & (r["comp"] <= OVERSUBSCRIBED),
    }
    for name, m in groups.items():
        g = r[m]
        print(
            f"  {name}: {len(g)} rounds, realisation mean {g['realisation'].mean():.1f}%,"
            f" range {g['realisation'].min():.1f} to {g['realisation'].max():.1f}; mean h {g['h'].mean():.3f}"
        )
    post = r[r["date"] >= "2018-02-01"]
    rho_h = stats.spearmanr(post["h"], post["realisation"])
    rho_g = stats.spearmanr(post["gap"], post["realisation"])
    print(
        f"  Feb 2018 to Sep 2021 ({len(post)} rounds): Spearman rho realisation vs h {rho_h.statistic:.2f}"
        f" (p {rho_h.pvalue:.2f}), vs gap {rho_g.statistic:.2f} (p {rho_g.pvalue:.2f})"
    )
    later = r[r["date"] > "2018-02-01"]
    print(f"  May 2018 to Sep 2021: mean realisation {later['realisation'].mean():.1f}% over {len(later)} rounds")
    low = r[r["realisation"] < 70]
    print("  rounds below 70%: " + ", ".join(f"{x:%b %Y} {v:.1f}%" for x, v in low[["date", "realisation"]].values))
    sep20 = r[r["date"] == "2020-09-01"].iloc[0]
    print(
        f"  Sep 2020: awarded share {sep20['s']:.3f}, mean award {sep20['award_mean']:.2f},"
        f" ceiling {sep20['ceiling']:.2f}"
    )

    head("Germany: when the rounds of 2024 to 2026 must be built")
    fut = d[(d["date"] >= "2024-11-01") & d["deadline_no_penalty"].notna()]
    for _, x in fut.iterrows():
        m1 = (x["deadline_no_penalty"] - x["announced"]).days / 30.44
        m2 = (x["deadline_final"] - x["announced"]).days / 30.44
        print(
            f"  {x['date']:%Y-%m}: results {x['announced']:%Y-%m-%d}, commissioning without penalty by"
            f" {x['deadline_no_penalty']:%Y-%m-%d} ({m1:.0f} months), final deadline {x['deadline_final']:%Y-%m-%d}"
            f" ({m2:.0f} months)"
        )
    out["de"] = {
        "date": d["date"].dt.strftime("%Y-%m-%d").tolist(),
        "comp": d["comp"].round(4).tolist(),
        "s": d["s"].round(4).tolist(),
        "h": d["h"].round(4).tolist(),
        "ceiling": d["ceiling"].tolist(),
        "award_mean": d["award_mean"].round(4).tolist(),
        "bid_mean": d["bid_mean"].round(4).where(d["bid_mean"].notna(), None).tolist(),
        "gap": d["gap"].round(4).where(d["gap"].notna(), None).tolist(),
        "realisation": d["realisation"].where(d["realisation"].notna(), None).tolist(),
        "fit": fit,
    }


# ---------------------------------------------------------------- United States: lease sales


def us_leases(out: dict) -> None:
    lz = pd.read_csv(DERIVED / "us_leases.csv", parse_dates=["date"])
    rd = pd.read_csv(DERIVED / "us_rounds.csv")
    head("United States: BOEM offshore wind lease sales")
    sold = lz[lz["issued"]].copy()
    print(
        f"{lz['sale'].nunique()} sales, {len(lz)} areas offered, {len(sold)} leased,"
        f" {lz['date'].min():%Y} to {lz['date'].max():%Y}"
    )
    sold["per_acre"] = sold["high"] / sold["leased"]
    sold["gone"] = sold["status"].isin(GONE)
    recent = sold[sold["date"] >= "2018-01-01"].copy()
    print(
        f"sales from 2018 to 2024: {recent['sale'].nunique()}, {len(recent)} leases, winning bids"
        f" ${recent['high'].sum() / 1e9:.2f} billion; cancelled or relinquished today {int(recent['gone'].sum())}"
        f" ({recent.loc[recent['gone'], 'status'].value_counts().to_dict()})"
    )
    vint = {
        "2018": recent["date"].dt.year == 2018,
        "2022": recent["date"].dt.year == 2022,
        "2023-2024": recent["date"].dt.year >= 2023,
    }
    for name, m in vint.items():
        g = recent[m]
        print(
            f"  sold in {name}: {len(g)} leases, ${g['high'].sum() / 1e6:,.0f} million,"
            f" median ${g['per_acre'].median():,.0f}"
            f" per acre, gone {int(g['gone'].sum())} of {len(g)}"
        )
    for sale, g in recent.groupby("sale", sort=False):
        print(
            f"  {sale} ({g['date'].iloc[0]:%b %Y}, {g['state'].iloc[0]}): {len(g)} leases,"
            f" ${g['high'].sum() / 1e6:,.1f}"
            f" million, ${g['per_acre'].min():,.0f} to ${g['per_acre'].max():,.0f} per acre;"
            f" status {g['status'].value_counts().to_dict()}"
        )
    for _, x in recent.sort_values("date").iterrows():
        print(
            f"    {x['lease']}: ${x['high'] / 1e6:,.1f} million, ${x['per_acre']:,.0f} per acre, {x['status']},"
            f" {x['lessee']}"
        )
    bight = recent[recent["sale"] == "ATLW-8"]
    print(
        f"New York Bight: per acre, gone {bight.loc[bight['gone'], 'per_acre'].mean():,.0f} on average,"
        f" still active {bight.loc[~bight['gone'], 'per_acre'].mean():,.0f}"
    )
    a22 = recent[recent["sale"].isin(["ATLW-8", "ATLW-9"])]
    a24 = recent[recent["sale"] == "ATLW-10"]
    print(
        f"fixed-bottom Atlantic leases: 2022 (New York Bight, Carolina Long Bay) ${a22['per_acre'].min():,.0f} to"
        f" ${a22['per_acre'].max():,.0f} per acre; 2024 (Central Atlantic) ${a24['per_acre'].min():,.0f} to"
        f" ${a24['per_acre'].max():,.0f}"
    )
    gone = recent[recent["gone"]]
    print(
        f"winning bids on the leases now cancelled or relinquished: ${gone['high'].sum() / 1e9:.2f} billion,"
        f" {gone['high'].sum() / recent['high'].sum():.1%} of the 2018-2024 total; cash part (winning bid less"
        f" bidding credits) ${gone['cash'].sum() / 1e9:.2f} billion of ${recent['cash'].sum() / 1e9:.2f} billion"
    )
    credit = recent[recent["cash"] < recent["high"]]
    print(
        f"leases whose winning bid included non-cash bidding credits: {len(credit)}, sales"
        f" {', '.join(credit['sale'].unique())}; credits {(1 - credit['cash'] / credit['high']).min():.1%} to"
        f" {(1 - credit['cash'] / credit['high']).max():.1%} of the bid"
    )

    head("United States: the clock auctions, round by round")
    summary = []
    for sale, g in rd.groupby("sale", sort=False):
        per_bidder = g.groupby("bidder").agg(last=("round", "max"), top=("price", "max"))
        won = recent[recent["sale"] == sale]
        win_prices = won["high"].to_numpy()
        # the winner of a lease placed the highest bid on it in the last round it drew bids
        last = g[g["round"] == g.groupby("lease")["round"].transform("max")]
        winners_b = set(last.loc[last.groupby("lease")["price"].idxmax(), "bidder"])
        if len(winners_b) != len(won):
            raise ValueError(f"{sale}: {len(winners_b)} winners for {len(won)} leases")
        losers = per_bidder.drop(index=[b for b in winners_b if b in per_bidder.index])
        top_loser = losers["top"].max() if len(losers) else np.nan
        print(
            f"  {sale}: {g['round'].max()} rounds, {g['bidder'].nunique()} bidders for {len(won)} leases;"
            f" winning bids ${win_prices.min() / 1e6:,.1f} to ${win_prices.max() / 1e6:,.1f} million;"
            + (
                f" highest bid of a bidder that won nothing ${top_loser / 1e6:,.1f} million,"
                f" above {int((win_prices < top_loser).sum())} of {len(win_prices)} winning bids"
                if len(losers)
                else " every bidder won a lease"
            )
        )
        summary.append({"sale": sale, "bidders": int(g["bidder"].nunique()), "leases": len(won)})
        if sale == "ATLW-8":
            acres = recent.set_index("lease")["leased"]
            top_bid = g.loc[g.groupby("bidder")["price"].idxmax(), ["bidder", "lease", "price"]].set_index("bidder")
            order = per_bidder.sort_values("top", ascending=False)
            for b, x in order.iterrows():
                tag = "won" if b in winners_b else "lost"
                lease = top_bid.loc[b, "lease"]
                print(
                    f"    {b}: last round {int(x['last'])}, highest bid ${x['top'] / 1e6:,.1f} million on {lease}"
                    f" (${x['top'] / acres[lease]:,.0f} per acre, {tag})"
                )
            g2 = g.assign(per_acre=g["price"] / g["lease"].map(acres))
            top_pa = g2.loc[g2.groupby("bidder")["per_acre"].idxmax(), ["bidder", "lease", "per_acre"]]
            paid = won.assign(per_acre=won["high"] / won["leased"]).set_index("lease")["per_acre"]
            win_lease = last.loc[last.groupby("lease")["price"].idxmax(), ["bidder", "lease"]].set_index("bidder")
            out["bight_bidders"] = [
                {
                    "bidder": x["bidder"],
                    "lease": x["lease"],
                    "top_per_acre": round(float(x["per_acre"]), 1),
                    "won": x["bidder"] in winners_b,
                    "paid_per_acre": round(float(paid[win_lease.loc[x["bidder"], "lease"]]), 1)
                    if x["bidder"] in winners_b
                    else None,
                }
                for _, x in top_pa.iterrows()
            ]
            tops = top_pa.set_index("bidder")["per_acre"]
            top_lease = top_pa.set_index("bidder")["lease"]
            lost_pa = tops[~tops.index.isin(winners_b)].sort_values(ascending=False)
            print(
                f"    highest bid per acre on any lease: the best bidder that won nothing ${lost_pa.iloc[0]:,.0f}"
                f" ({lost_pa.index[0]}, {top_lease[lost_pa.index[0]]}), second ${lost_pa.iloc[1]:,.0f}"
                f" ({lost_pa.index[1]}, {top_lease[lost_pa.index[1]]}), third ${lost_pa.iloc[2]:,.0f}"
                f" ({lost_pa.index[2]}, {top_lease[lost_pa.index[2]]});"
                f" winning bids ${paid.min():,.0f} to ${paid.max():,.0f} per acre,"
                f" {int((paid < lost_pa.iloc[0]).sum())} of {len(paid)} below the best losing offer"
            )
            lose4 = order[~order.index.isin(winners_b)]["top"].iloc[:4]
            print(
                f"    median winning bid ${np.median(win_prices) / 1e6:,.1f} million; median of the four highest"
                f" bids of bidders that won nothing ${lose4.median() / 1e6:,.1f} million"
            )
            active = g.groupby("round")["bidder"].nunique()
            print(
                f"    bidders still bidding: {int(active.iloc[0])} in round 1, {int(active.loc[20])} in round 20,"
                f" {int(active.loc[40])} in round 40, {int(active.loc[50])} in round 50,"
                f" {int(active.iloc[-1])} at the end"
            )
            paths = {
                b: {
                    "round": gg.groupby("round")["price"].max().index.tolist(),
                    "price": (gg.groupby("round")["price"].max() / 1e6).round(3).tolist(),
                    "won": b in winners_b,
                }
                for b, gg in g.groupby("bidder")
            }
            out["bight_paths"] = paths
    out["us_sales"] = summary
    out["us_leases"] = {
        "sale": recent["sale"].tolist(),
        "date": recent["date"].dt.strftime("%Y-%m-%d").tolist(),
        "lease": recent["lease"].tolist(),
        "per_acre": recent["per_acre"].round(2).tolist(),
        "high": recent["high"].tolist(),
        "status": recent["status"].tolist(),
    }


# ---------------------------------------------------------------- New York: contracts


def new_york(out: dict) -> None:
    c = pd.read_csv(DERIVED / "ny_contracts.csv")
    head("New York: NYSERDA's contracts from competitive solicitations")
    res = c[c["program"] == "RES"].copy()
    orec = c[(c["program"] == "OREC") & (c["technology"] == "Offshore Wind")].copy()
    print(
        f"land-based (Tier 1) contracts: {len(res)} in {res['solicitation'].nunique()} solicitations"
        f" ({res['year'].min()} to {res['year'].max()}), cancelled {int(res['cancelled'].sum())}"
    )
    by = res.groupby("year").agg(n=("cancelled", "size"), cancelled=("cancelled", "sum"))
    for y, x in by.iterrows():
        print(
            f"  RESRFP{str(y)[2:]}-1: {int(x['n'])} contracts, cancelled {int(x['cancelled'])}"
            f" ({pct(x['cancelled'] / x['n'])})"
        )
    early = res[res["year"].between(2017, 2021)]
    later = res[res["year"].between(2023, 2025)]
    print(
        f"  awarded 2017-2021: cancelled {int(early['cancelled'].sum())} of {len(early)}"
        f" ({pct(early['cancelled'].mean())});"
        f" 2023-2025: {int(later['cancelled'].sum())} of {len(later)} ({pct(later['cancelled'].mean())})"
    )
    print(f"offshore wind (OREC) contracts: {len(orec)}")
    for _, x in orec.sort_values(["year", "project"]).iterrows():
        price = "" if pd.isna(x["price"]) else f", index OREC strike ${x['price']:.2f}/MWh"
        print(f"  {x['solicitation']} {x['project']}: {x['status']}, {x['bid_mw']:.0f} MW{price}")
    out["ny_vintage"] = {
        "year": by.index.tolist(),
        "n": by["n"].astype(int).tolist(),
        "cancelled": by["cancelled"].astype(int).tolist(),
    }

    head("New York: does a lower bid within a solicitation predict cancellation?")
    p = res[res["price"].notna() & res["price_type"].isin(["index", "fixed"])].copy()
    p["cell"] = p["solicitation"] + "|" + p["price_type"] + "|" + p["technology"].fillna("")
    p["lp"] = np.log(p["price"])
    p["rel"] = p["lp"] - p.groupby("cell")["lp"].transform("mean")
    p["n_cell"] = p.groupby("cell")["lp"].transform("size")
    q = p[p["n_cell"] >= 2].copy()
    print(
        f"contracts with a published price: {len(p)}; in a solicitation-technology-price-type cell with another:"
        f" {len(q)} in {q['cell'].nunique()} cells"
    )
    fit = sel.lpm_within(q["cancelled"].astype(float).to_numpy(), q[["rel"]].to_numpy(), q["cell"].to_numpy(), ["rel"])
    b, se = fit.get("rel")
    print(
        f"linear probability, cancelled on log price relative to the cell mean, cell effects, HC1: {b:+.3f}"
        f" (se {se:.3f}, 95% CI {b - 1.96 * se:+.3f} to {b + 1.96 * se:+.3f}, p {2 * stats.norm.sf(abs(b / se)):.2f});"
        f" a bid 10% below its cell changes the"
        f" cancellation probability by {-0.1 * b * 100:+.1f} points (CI {-0.1 * (b + 1.96 * se) * 100:+.1f} to"
        f" {-0.1 * (b - 1.96 * se) * 100:+.1f})"
    )
    q["rank"] = q.groupby("cell")["price"].rank(pct=True, method="average")
    q["lower_half"] = (q["rank"] <= 0.5).astype(float)
    y = q["cancelled"].astype(float).to_numpy()
    fit_r = sel.lpm_within(y, q[["rank"]].to_numpy(), q["cell"].to_numpy(), ["rank"])
    br, ser = fit_r.get("rank")
    print(
        f"on the price rank within the cell (0 cheapest, 1 dearest): {br * 100:+.1f} points from cheapest to dearest"
        f" (se {ser * 100:.1f}, p {2 * stats.norm.sf(abs(br / ser)):.2f})"
    )
    fit2 = sel.lpm_within(y, q[["lower_half"]].to_numpy(), q["cell"].to_numpy(), ["lower_half"])
    b2, se2 = fit2.get("lower_half")
    raw = q.groupby("lower_half")["cancelled"].mean()
    print(
        f"cheaper half of its cell: cancelled {pct(raw.loc[1.0])}, dearer half {pct(raw.loc[0.0])};"
        f" within cells {b2 * 100:+.1f} points (se {se2 * 100:.1f}, p {2 * stats.norm.sf(abs(b2 / se2)):.2f})"
    )
    fate = q.groupby("cell")["cancelled"].agg(["size", "mean"])
    uniform = fate[(fate["mean"] == 0) | (fate["mean"] == 1)]
    cell_mean = q.groupby("cell")["cancelled"].transform("mean")
    r2 = 1 - ((q["cancelled"] - cell_mean) ** 2).sum() / ((q["cancelled"] - q["cancelled"].mean()) ** 2).sum()
    print(
        f"cells where every contract shared one fate (all cancelled or none): {len(uniform)} of {len(fate)},"
        f" {int(uniform['size'].sum())} of {len(q)} contracts; the cells alone explain {r2:.1%} of the variance"
        " of cancellation"
    )
    sd = p.groupby("cell")["lp"].agg(["size", "std"])
    sd = sd[sd["size"] >= 4]
    print(
        f"spread of the winning prices within a cell (cells of 4 or more): standard deviation of log price"
        f" {sd['std'].min():.3f} to {sd['std'].max():.3f}, median {sd['std'].median():.3f}"
    )
    out["ny_rel"] = {"rel": q["rel"].round(4).tolist(), "cancelled": q["cancelled"].astype(int).tolist()}

    head("New York: the same projects bid again")
    idx = res[res["price"].notna() & (res["price_type"] == "index")]
    pairs = []
    for name, g in idx.groupby("project"):
        if g["year"].nunique() >= 2:
            g = g.sort_values("year")
            a, z = g.iloc[0], g.iloc[-1]
            pairs.append(
                {
                    "project": name,
                    "first": a["solicitation"],
                    "p0": float(a["price"]),
                    "second": z["solicitation"],
                    "p1": float(z["price"]),
                    "status1": z["status"],
                    "technology": a["technology"],
                }
            )
    pr = pd.DataFrame(pairs)
    pr["ratio"] = pr["p1"] / pr["p0"]
    for _, x in pr.iterrows():
        print(
            f"  {x['project']} ({x['technology']}): ${x['p0']:.2f} in {x['first']} (cancelled), ${x['p1']:.2f} in"
            f" {x['second']} ({x['ratio'] - 1:+.1%}), now {x['status1']}"
        )
    print(
        f"  {len(pr)} projects: second strike price {pr['ratio'].min() - 1:+.1%} to {pr['ratio'].max() - 1:+.1%}"
        f" above the first, median {pr['ratio'].median() - 1:+.1%} (log {np.log(pr['ratio']).median():.3f});"
        f" cancelled again {int(pr['status1'].str.startswith('Cancel').sum())} of {len(pr)}"
    )
    s_lo, s_hi = 0.2, 0.5
    med_sd = float(sd["std"].median())
    print(
        f"  if winners were the lowest {s_lo:.0%} to {s_hi:.0%} of normal bids, a winners' spread of {med_sd:.3f}"
        f" implies a selection shift of {med_sd * sel.h(s_hi) / sel.tail_sd(s_hi):.3f} to"
        f" {med_sd * sel.h(s_lo) / sel.tail_sd(s_lo):.3f} in log price"
    )
    out["ny_pairs"] = pr.to_dict(orient="list")


def main() -> None:
    out: dict = {}
    theory(out)
    germany(out)
    us_leases(out)
    new_york(out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
