"""Pioneers and followers in 21 product categories: who took the lead, and was it the richer firm?

    python analysis.py > output.txt

Prints every number used in the article, in twelve sections, and writes results/results.json for
figures.py. Run fetch.py first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import methods as M
import panel

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 20261208
BOOT = 2000
HORIZONS = (5, 10, 20)

# Golder and Tellis (1993), Journal of Marketing Research 30(2), 158-170: 500 brands in 50 categories,
# read from historical records rather than from survivor databases.
GOLDER_TELLIS = {
    "pioneer_failure_rate": 0.47,
    "early_leader_failure_rate": 0.08,
    "early_leader_entry_lag_years": 13,
}

# Alternative codes named in the contested notes, applied together in one sensitivity run.
ALTERNATIVES: dict[str, dict[str, object]] = {
    "royalcrown-dietrite": {"lost_lead_year": 1965},
    "cocacola-tab-dietcoke": {"leader_year": 1965},
    "netflix-streaming": {"lost_lead_year": 2022},
    "disney-plus": {"leader_year": 2022},
    "bn-nook": {"leader_year": 2010},
    "amazon-kindle": {"leader_year": 2008},
    "microsoft-msn-bing": {"leader_year": 2002},
    "boeing-707": {"assets": 1},
    "microsoft-zune": {"assets": 1},
    "dec-altavista": {"assets": 1},
    "myspace": {"assets": 1},
}


def rule(title: str) -> None:
    print()
    print(f"== {title} ==")


def pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:.0f}%"


def led_table(f: pd.DataFrame, by: str) -> dict[int, dict[str, int]]:
    """Counts of followers that led, left without leading, or are still in the race, by a 0/1 code."""
    out = {}
    for v in (1, 0):
        g = f[f[by] == v]
        out[v] = {
            "n": len(g),
            "led": int((g["cause"] == 1).sum()),
            "left": int((g["cause"] == 2).sum()),
            "racing": int((g["cause"] == 0).sum()),
        }
    return out


def fisher_led(tab: dict[int, dict[str, int]]) -> float:
    a, b = tab[1]["led"], tab[1]["n"] - tab[1]["led"]
    c, d = tab[0]["led"], tab[0]["n"] - tab[0]["led"]
    return M.fisher_exact(a, b, c, d)


def cif10_diff(f: pd.DataFrame, by: str, horizon: float = 10) -> float:
    g1, g0 = f[f[by] == 1], f[f[by] == 0]
    if g1.empty or g0.empty:
        raise ValueError("empty group")
    c1 = M.aalen_johansen(g1["time"].to_numpy(), g1["cause"].to_numpy())
    c0 = M.aalen_johansen(g0["time"].to_numpy(), g0["cause"].to_numpy())
    return M.cif_at(c1, horizon) - M.cif_at(c0, horizon)


def standardized_diff(f: pd.DataFrame, by: str, within: str) -> float:
    """Difference in the share that led (by=1 minus by=0), averaged over strata of ``within`` weighted by size.

    Strata where one of the two groups is empty are left out.
    """
    num = den = 0.0
    for _, g in f.groupby(within):
        g1, g0 = g[g[by] == 1], g[g[by] == 0]
        if g1.empty or g0.empty:
            continue
        w = len(g)
        num += w * ((g1["cause"] == 1).mean() - (g0["cause"] == 1).mean())
        den += w
    if den == 0:
        raise ValueError("no stratum with both groups")
    return num / den


def mh_led(f: pd.DataFrame, by: str, within: str) -> float:
    tables = []
    for _, g in f.groupby(within):
        g1, g0 = g[g[by] == 1], g[g[by] == 0]
        a, b = int((g1["cause"] == 1).sum()), int((g1["cause"] != 1).sum())
        c, d = int((g0["cause"] == 1).sum()), int((g0["cause"] != 1).sum())
        tables.append((a, b, c, d))
    return M.mantel_haenszel_or(tables)


def curves(f: pd.DataFrame, by: str) -> dict[str, list[dict]]:
    out = {}
    for v in (1, 0):
        g = f[f[by] == v]
        out[str(v)] = M.aalen_johansen(g["time"].to_numpy(), g["cause"].to_numpy()).to_dict("records")
    return out


def summary_run(df: pd.DataFrame, label: str, keep: pd.Series | None = None) -> dict:
    """Money and assets comparisons among followers with both codes known, restricted to the rows ``keep`` selects."""
    f = panel.follower_outcomes(df)
    if keep is not None:
        f = f[f["entry_id"].isin(df.loc[keep, "entry_id"])]
    f = f[f["money"].notna() & f["assets"].notna()].copy()
    f["money"] = f["money"].astype(int)
    f["assets"] = f["assets"].astype(int)
    tm, ta = led_table(f, "money"), led_table(f, "assets")
    return {
        "label": label,
        "n": len(f),
        "money": tm,
        "assets": ta,
        "p_money": fisher_led(tm),
        "p_assets": fisher_led(ta),
        "mh_money_given_assets": mh_led(f, "money", "assets"),
        "mh_assets_given_money": mh_led(f, "assets", "money"),
    }


def print_run(r: dict) -> None:
    m1, m0, a1, a0 = r["money"][1], r["money"][0], r["assets"][1], r["assets"][0]
    print(
        f"{r['label']}: {r['n']} followers | richer led {m1['led']}/{m1['n']} ({pct(m1['led'] / max(m1['n'], 1))}) vs "
        f"not richer {m0['led']}/{m0['n']} ({pct(m0['led'] / max(m0['n'], 1))}), Fisher p = {r['p_money']:.3f}, "
        f"MH odds ratio given assets {r['mh_money_given_assets']:.2f} | with assets {a1['led']}/{a1['n']} "
        f"({pct(a1['led'] / max(a1['n'], 1))}) vs without {a0['led']}/{a0['n']} ({pct(a0['led'] / max(a0['n'], 1))}), "
        f"Fisher p = {r['p_assets']:.3f}, MH odds ratio given money {r['mh_assets_given_money']:.2f}"
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    panel.check_keys()
    df = panel.entrants()
    res: dict = {"seed": SEED, "boot": BOOT}

    # 1 ----------------------------------------------------------------------------------------------
    rule("1. Data")
    cats = df.groupby("category_id")["domain"].first()
    print(
        f"{len(df)} entries in {len(cats)} categories: {int((cats == 'classic').sum())} classic (first seller before 1990), {int((cats == 'tech').sum())} tech"
    )
    print(
        f"{int((df['role'] == 'pioneer').sum())} pioneers and {int((df['role'] == 'follower').sum())} followers; {int(df['contested'].sum())} rows carry a contested year or code"
    )
    first, last = int(df["entry_year"].min()), int(df["observed_until"].max())
    print(f"Entries from {first} to {int(df['entry_year'].max())}; statuses confirmed up to {last}")
    fol = df[df["role"] == "follower"]
    basis = fol["money_basis"].value_counts()
    print(
        "Money codes among followers: "
        + ", ".join(f"{k} {int(basis.get(k, 0))}" for k in ("fortune500", "fortune500_one_listed", "cited", "judged", "none"))
    )
    checks = []
    for _, r in fol.iterrows():
        got = panel.f500_money(int(r["entry_year"]), r["f500_entrant"], r["f500_incumbent"])
        if got is None:
            continue
        checks.append({"entry_id": r["entry_id"], "coded": int(r["money"]), **got})
    chk = pd.DataFrame(checks)
    agree = int((chk["coded"] == chk["money"]).sum())
    print(f"Fortune 500 check: {len(chk)} follower codes recomputed from the lists, {agree} agree with the coded value")
    for _, r in chk.iterrows():
        e = "absent" if r["entrant_revenue"] is None or pd.isna(r["entrant_revenue"]) else f"${r['entrant_revenue']:,.0f}M"
        i = "absent" if r["incumbent_revenue"] is None or pd.isna(r["incumbent_revenue"]) else f"${r['incumbent_revenue']:,.0f}M"
        print(f"  {r['entry_id']}: list {r['list_year']}, entrant {e}, incumbent {i} (500th firm ${r['cutoff_revenue']:,.0f}M) -> {r['money']}")
    res["fortune_check"] = chk.to_dict("records")

    # 2 ----------------------------------------------------------------------------------------------
    rule("2. How long pioneers kept the lead (Kaplan-Meier)")
    p = panel.pioneer_tenures(df)
    km = M.kaplan_meier(p["tenure"].to_numpy(), p["lost"].to_numpy())
    print(f"{len(p)} pioneers; {int(p['lost'].sum())} lost the lead, {int((~p['lost']).sum())} still led when last observed (censored)")
    print(f"Median tenure as leader: {M.km_median(km):.0f} years")
    for h in HORIZONS:
        row = km[km["time"] <= h]
        lo = hi = float("nan")
        if not row.empty:
            lo, hi = float(row["lower"].iloc[-1]), float(row["upper"].iloc[-1])
        print(f"Still leading after {h} years: {pct(M.km_survival_at(km, h))} (95% interval {pct(lo)} to {pct(hi)})")
    s4 = M.km_survival_at(km, 4)
    at_risk_4 = int((p["tenure"] > 4).sum())
    print(
        f"Pioneers still leading after 4 years: {at_risk_4}; of those, still leading after 6 years {pct(M.km_survival_at(km, 6) / s4)}, "
        f"after 10 years {pct(M.km_survival_at(km, 10) / s4)}, after 20 years {pct(M.km_survival_at(km, 20) / s4)} (conditional Kaplan-Meier)"
    )
    left = p["exit_year"].notna()
    print(
        f"Pioneers that left their category by the last observation: {int(left.sum())} of {len(p)} ({pct(left.mean())}); "
        f"Golder and Tellis report {pct(GOLDER_TELLIS['pioneer_failure_rate'])} for 50 categories"
    )
    never = p[~p["lost"]].sort_values("entry_year")
    print(
        "Pioneers never displaced: "
        + "; ".join(f"{r['firm']} ({r['category']}, observed {int(r['entry_year'])}-{int(r['observed_until'])})" for _, r in never.iterrows())
    )
    lr = M.logrank(p["tenure"].to_numpy(), p["lost"].to_numpy(), (p["assets"] == 1).to_numpy())
    pa = p[p["assets"] == 1]
    print(
        f"Pioneers with assets at entry: {len(pa)} ({', '.join(pa['firm'])}); {int(pa['lost'].sum())} lost the lead, "
        f"expected {lr['expected_1']:.1f} if assets made no difference; log-rank chi2 = {lr['chi2']:.2f}, p = {lr['p']:.3f}"
    )
    for d in ("classic", "tech"):
        q = p[p["domain"] == d]
        k = M.kaplan_meier(q["tenure"].to_numpy(), q["lost"].to_numpy())
        print(f"  {d}: {len(q)} pioneers, {int(q['lost'].sum())} lost the lead, median tenure {M.km_median(k):.0f} years")
    res["pioneers"] = p[["entry_id", "category", "domain", "firm", "entry_year", "tenure", "lost", "assets"]].to_dict("records")
    res["pioneer_km"] = km.to_dict("records")

    # 3 ----------------------------------------------------------------------------------------------
    rule("3. Who displaced the pioneer")
    dsp = panel.displacements(df)
    print(f"{len(dsp)} categories in which a follower took the lead from the pioneer or after the pioneer left")
    no_inc = dsp["money"].isna()
    rich = int((dsp["money"] == 1).sum())
    poor = int((dsp["money"] == 0).sum())
    print(
        f"Displacer's parent richer than the leader it entered against: {rich}; not richer: {poor}; no leader to compare (pioneer already gone) or unknown: {int(no_inc.sum())}"
    )
    print(f"Displacer already owned a channel, default or catalogue reaching the buyers (assets): {int((dsp['assets'] == 1).sum())} of {len(dsp)}")
    print(f"Richer and with assets: {int(((dsp['money'] == 1) & (dsp['assets'] == 1)).sum())}")
    lag_entry = dsp["entry_year"] - dsp["pioneer_entry"]
    lag_lead = dsp["leader_year"] - dsp["pioneer_entry"]
    print(
        f"Years from the pioneer's entry to the displacer's entry: median {lag_entry.median():.1f}, mean {lag_entry.mean():.1f} "
        f"(Golder and Tellis: early leaders entered {GOLDER_TELLIS['early_leader_entry_lag_years']} years after pioneers on average)"
    )
    print(f"Years from the pioneer's entry to the change of leader: median {lag_lead.median():.1f}, range {lag_lead.min()} to {lag_lead.max()}")
    print(f"Years from the displacer's entry to its lead: median {(dsp['leader_year'] - dsp['entry_year']).median():.1f}")
    for _, r in dsp.sort_values("pioneer_entry").iterrows():
        m = "n/a" if pd.isna(r["money"]) else int(r["money"])
        print(
            f"  {r['category']}: {r['pioneer']} ({r['pioneer_entry']}) -> {r['displacer']} (entered {r['entry_year']}, led {r['leader_year']}); "
            f"money {m} [{r['money_basis']}], assets {int(r['assets'])}"
        )
    res["displacements"] = dsp.astype(object).where(dsp.notna(), None).to_dict("records")

    # 4 ----------------------------------------------------------------------------------------------
    rule("4. Followers: leading, leaving, still in the race (competing risks)")
    f = panel.follower_outcomes(df)
    print(
        f"{len(f)} followers: {int((f['cause'] == 1).sum())} led, {int((f['cause'] == 2).sum())} left without leading, {int((f['cause'] == 0).sum())} still in the race when last observed"
    )
    aj = M.aalen_johansen(f["time"].to_numpy(), f["cause"].to_numpy())
    for h in HORIZONS:
        print(f"Within {h} years of entry: led {pct(M.cif_at(aj, h))}, left without leading {pct(M.cif_at(aj, h, 'cif_2'))}")
    t_led = f.loc[f["cause"] == 1, "time"]
    print(f"Followers that led took a median of {t_led.median():.0f} years from entry (range {t_led.min():.0f} to {t_led.max():.0f})")
    lead_new = f[f["cause"] == 1]
    print(
        "All follower leads by money of the new leader against the leader it entered against: "
        f"richer {int((lead_new['money'] == 1).sum())}, not richer {int((lead_new['money'] == 0).sum())}, no comparison {int(lead_new['money'].isna().sum())}"
    )
    cols = [
        "entry_id",
        "category",
        "domain",
        "firm",
        "entrant",
        "entry_year",
        "time",
        "cause",
        "money",
        "assets",
        "contested",
        "against_pioneer",
        "years_after_pioneer",
    ]
    res["followers"] = f[cols].astype(object).where(f[cols].notna(), None).to_dict("records")
    res["follower_aj"] = aj.to_dict("records")

    # 5 ----------------------------------------------------------------------------------------------
    rule("5. Money: richer than the leader at entry")
    fk = f[f["money"].notna()].copy()
    fk["money"] = fk["money"].astype(int)
    tm = led_table(fk, "money")
    for v, name in ((1, "Richer"), (0, "Not richer")):
        t = tm[v]
        print(
            f"{name}: {t['n']} followers; led {t['led']} ({pct(t['led'] / t['n'])}), left without leading {t['left']} ({pct(t['left'] / t['n'])}), still racing {t['racing']}"
        )
    print(f"Fisher exact test, led or not by money: p = {fisher_led(tm):.3f}")
    print(f"Followers with no money code (no leader at entry, or no comparable figures): {int(f['money'].isna().sum())}")
    d10 = cif10_diff(fk, "money")
    boot = M.bootstrap_clusters(fk, "category_id", lambda s: cif10_diff(s, "money"), BOOT, rng)
    lo, hi, ok = M.percentile_interval(boot)
    for v in (1, 0):
        g = fk[fk["money"] == v]
        c = M.aalen_johansen(g["time"].to_numpy(), g["cause"].to_numpy())
        print(f"  money {v}: led within 10 years {pct(M.cif_at(c, 10))}, left without leading within 10 years {pct(M.cif_at(c, 10, 'cif_2'))}")
    print(
        f"Difference in the share leading within 10 years (richer minus not): {100 * d10:+.0f} points, 95% category bootstrap {100 * lo:+.0f} to {100 * hi:+.0f} ({ok} of {BOOT} replicates)"
    )
    res["money_curves"] = curves(fk, "money")

    # 6 ----------------------------------------------------------------------------------------------
    rule("6. Assets: a channel, default position or catalogue reaching the buyers")
    ta = led_table(f.assign(assets=f["assets"].astype(int)), "assets")
    for v, name in ((1, "With assets"), (0, "Without")):
        t = ta[v]
        print(
            f"{name}: {t['n']} followers; led {t['led']} ({pct(t['led'] / t['n'])}), left without leading {t['left']} ({pct(t['left'] / t['n'])}), still racing {t['racing']}"
        )
    print(f"Fisher exact test, led or not by assets: p = {fisher_led(ta):.3f}")
    fa = f.assign(assets=f["assets"].astype(int))
    d10a = cif10_diff(fa, "assets")
    boot = M.bootstrap_clusters(fa, "category_id", lambda s: cif10_diff(s, "assets"), BOOT, rng)
    lo, hi, ok = M.percentile_interval(boot)
    for v in (1, 0):
        g = fa[fa["assets"] == v]
        c = M.aalen_johansen(g["time"].to_numpy(), g["cause"].to_numpy())
        print(f"  assets {v}: led within 10 years {pct(M.cif_at(c, 10))}, left without leading within 10 years {pct(M.cif_at(c, 10, 'cif_2'))}")
    print(
        f"Difference in the share leading within 10 years (assets minus none): {100 * d10a:+.0f} points, 95% category bootstrap {100 * lo:+.0f} to {100 * hi:+.0f} ({ok} of {BOOT} replicates)"
    )
    res["assets_curves"] = curves(fa, "assets")

    # 7 ----------------------------------------------------------------------------------------------
    rule("7. Money and assets together")
    fb = fk.assign(assets=fk["assets"].astype(int))
    cells = []
    for m in (1, 0):
        for a in (1, 0):
            g = fb[(fb["money"] == m) & (fb["assets"] == a)]
            cell = {
                "money": m,
                "assets": a,
                "n": len(g),
                "led": int((g["cause"] == 1).sum()),
                "left": int((g["cause"] == 2).sum()),
                "racing": int((g["cause"] == 0).sum()),
                "members": list(g["entry_id"]),
            }
            cells.append(cell)
            print(f"money {m}, assets {a}: {cell['n']} followers, led {cell['led']}, left {cell['left']}, racing {cell['racing']}")
    print(f"Mantel-Haenszel odds ratio of leading, richer vs not, within assets strata: {mh_led(fb, 'money', 'assets'):.2f}")
    print(f"Mantel-Haenszel odds ratio of leading, assets vs none, within money strata: {mh_led(fb, 'assets', 'money'):.2f}")
    sd_m = standardized_diff(fb, "money", "assets")
    sd_a = standardized_diff(fb, "assets", "money")
    bm = M.bootstrap_clusters(fb, "category_id", lambda s: standardized_diff(s, "money", "assets"), BOOT, rng)
    ba = M.bootstrap_clusters(fb, "category_id", lambda s: standardized_diff(s, "assets", "money"), BOOT, rng)
    lm, hm, om = M.percentile_interval(bm)
    la, ha, oa = M.percentile_interval(ba)
    print(
        f"Share that led, richer minus not, standardized over assets: {100 * sd_m:+.0f} points (95% category bootstrap {100 * lm:+.0f} to {100 * hm:+.0f}, {om} replicates)"
    )
    print(
        f"Share that led, assets minus none, standardized over money: {100 * sd_a:+.0f} points (95% category bootstrap {100 * la:+.0f} to {100 * ha:+.0f}, {oa} replicates)"
    )
    res["cells"] = cells

    # 8 ----------------------------------------------------------------------------------------------
    rule("8. Whom they entered against: the pioneer, or a follower that already led")
    for v, name in ((True, "Entered while the pioneer led"), (False, "Entered after a follower took over or the pioneer left")):
        g = f[f["against_pioneer"] == v]
        print(
            f"{name}: {len(g)} followers; led {int((g['cause'] == 1).sum())} ({pct((g['cause'] == 1).mean())}), left without leading {int((g['cause'] == 2).sum())}, still racing {int((g['cause'] == 0).sum())}"
        )
        for m in (1, 0):
            h = g[g["money"] == m]
            if len(h):
                print(
                    f"  money {m}: {len(h)} followers, led {int((h['cause'] == 1).sum())}, left {int((h['cause'] == 2).sum())}, racing {int((h['cause'] == 0).sum())}"
                )
    ap = f[f["against_pioneer"]]
    tab = led_table(ap[ap["money"].notna()].assign(money=lambda x: x["money"].astype(int)), "money")
    print(f"Against the pioneer, richer vs not: Fisher p = {fisher_led(tab):.3f}")
    held = p[~p["lost"]]
    attackers = f[f["category_id"].isin(held["category_id"])]
    print(
        f"The {len(held)} pioneers never displaced faced {len(attackers)} followers, {int((attackers['money'] == 1).sum())} of them richer; "
        f"{int((attackers['cause'] == 2).sum())} of those followers have left"
    )
    early = f["years_after_pioneer"] <= 5
    for v, name in ((True, "Entered within 5 years of the pioneer"), (False, "Entered later")):
        g = f[early == v]
        print(
            f"{name}: {len(g)} followers, led {int((g['cause'] == 1).sum())} ({pct((g['cause'] == 1).mean())}), left without leading {int((g['cause'] == 2).sum())}"
        )
    print(
        f"Median entry {f['years_after_pioneer'].median():.0f} years after the pioneer; richer followers {f.loc[f['money'] == 1, 'years_after_pioneer'].median():.0f}, not richer {f.loc[f['money'] == 0, 'years_after_pioneer'].median():.0f}"
    )

    # 9 ----------------------------------------------------------------------------------------------
    rule("9. Rich followers that did not lead")
    rf = fk[(fk["money"] == 1) & (fk["cause"] != 1)].sort_values("entry_year")
    gone = rf[rf["cause"] == 2]
    print(f"{len(rf)} richer followers never led; {len(gone)} of them left the category")
    for _, r in rf.iterrows():
        how = f"left after {int(r['time'])} years" if r["cause"] == 2 else f"still in, {int(r['time'])} years after entry"
        print(f"  {r['firm']} - {r['entrant']} ({r['category']}, {int(r['entry_year'])}): {how}; assets {int(r['assets'])}")

    # 10 ---------------------------------------------------------------------------------------------
    rule("10. Followers that led without being richer")
    pw = f[(f["cause"] == 1) & (f["money"] != 1)].sort_values("entry_year")
    for _, r in pw.iterrows():
        m = "no comparison" if pd.isna(r["money"]) else "not richer"
        print(
            f"  {r['firm']} - {r['entrant']} ({r['category']}, entered {int(r['entry_year'])}, led after {int(r['time'])} years): {m}, assets {int(r['assets'])}"
        )

    # 11 ---------------------------------------------------------------------------------------------
    rule("11. Sensitivity")
    runs = [summary_run(df, "Baseline")]
    runs.append(summary_run(df, "Without judged money codes", df["money_basis"] != "judged"))
    runs.append(summary_run(df, "Fortune 500 money codes only", df["money_basis"].isin(["fortune500", "fortune500_one_listed"])))
    runs.append(summary_run(df, "Uncontested rows only", df["contested"] == 0))
    alt = df.copy()
    for eid, change in ALTERNATIVES.items():
        for col, val in change.items():
            alt.loc[alt["entry_id"] == eid, col] = val
    runs.append(summary_run(alt, "Alternative codes"))
    runs.append(summary_run(df, "Classic categories", df["domain"] == "classic"))
    runs.append(summary_run(df, "Tech categories", df["domain"] == "tech"))
    for r in runs:
        print_run(r)
    pa_alt = panel.pioneer_tenures(alt)
    km_alt = M.kaplan_meier(pa_alt["tenure"].to_numpy(), pa_alt["lost"].to_numpy())
    print(f"Pioneer median tenure with the alternative codes: {M.km_median(km_alt):.0f} years")
    res["sensitivity"] = runs

    # 12 ---------------------------------------------------------------------------------------------
    rule("12. What the data can and cannot say")
    n_known = int(f["money"].notna().sum())
    print(
        f"Money is coded for {n_known} of {len(f)} followers; {int((f['money_basis'] == 'judged').sum())} of those codes are judgements without a cited figure"
    )
    print(
        "The categories were chosen because their histories are documented; the sample leans towards changes of leader and says nothing about how often pioneers lose in general"
    )
    print(
        f"Leader years for {int(df['contested'].sum())} rows are uncertain; the alternative codes in section 11 move the conclusions by the amounts shown there"
    )

    RESULTS.mkdir(exist_ok=True)
    res["entrants"] = df.astype(object).where(df.notna(), None).to_dict("records")
    (RESULTS / "results.json").write_text(
        json.dumps(res, indent=1, default=lambda o: None if pd.isna(o) else int(o) if isinstance(o, np.integer) else float(o))
    )


if __name__ == "__main__":
    main()
