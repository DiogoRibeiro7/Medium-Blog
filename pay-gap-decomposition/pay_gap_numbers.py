"""Every number in the article, printed in the order the article uses them, and the tables the figures read.

    python pay_gap_numbers.py > output.txt

Reads data/ (run fetch.py first). Writes results/*.csv. Log changes are natural-log points (100 x Δln), so terms
add up exactly; a change of x log points is a ratio of exp(x / 100).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import decompose as dc
import sources

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 20261207
REPS = 2000
AMECO_WINDOW = (2000, 2025)
PWT_WINDOW = (2000, 2016)
MAX_INFLATION = 0.15  # average CPI inflation per year above which a country leaves the broad panel
FOUR = list(dc.TERMS[:4])
THREE = ["labour_share", "output_prices", "index_choice"]


def low(label: str) -> str:
    """A label inside a sentence: first letter lower case unless the first word is an acronym (CPI)."""
    first = label.split()[0]
    return label if first.isupper() else label[0].lower() + label[1:]


def lp(x: float) -> str:
    """Natural-log points with one decimal."""
    return f"{100 * x:+.1f}"


def pct(x: float) -> str:
    """A log change as a percentage change."""
    return f"{100 * (np.exp(x) - 1):+.1f}%"


def share(x: float) -> str:
    return f"{100 * x:.0f}%"


def header(title: str) -> None:
    print()
    print(f"== {title}")


A = sources.ameco()
MM = sources.median_to_mean()
W = sources.wdi()
P = sources.pwt()


def ameco_factors(c: str) -> pd.DataFrame:
    iso = sources.AMECO_TO_ISO.get(c, c)
    years = A["ls"].columns
    m = MM.xs(iso, level="iso").reindex(years) if iso in MM.index.get_level_values("iso") else None
    n = 1 - A["ukct"].loc[c] / A["gdp"].loc[c]
    return dc.factors(A["prod"].loc[c], A["ls"].loc[c], n, A["py"].loc[c], A["pc"].loc[c], A["cpi"].loc[c], m)


def pwt_factors(iso: str) -> pd.DataFrame:
    g = P[P["isocode"] == iso].set_index("year")
    years = g.index
    one = pd.Series(1.0, index=years)
    return dc.factors(
        g["rgdpna"] / g["emp"],
        g["labsh"],
        one,
        W["py"].loc[iso].reindex(years),
        W["pc"].loc[iso].reindex(years),
        W["cpi"].loc[iso].reindex(years),
    )


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Rank correlation without SciPy: Pearson correlation of average ranks."""
    return float(a.rank().corr(b.rank()))


# In the broad panel the labour share is the Penn World Table's share of GDP, with no split for depreciation.
GROSS = {**dc.LABELS, "labour_share": "Labour share of GDP"}


def terms_line(r, terms: list[str], labels: dict[str, str] = dc.LABELS) -> str:
    return ", ".join(f"{low(labels[t])} {lp(r[t])}" for t in terms)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    print("Productivity-pay gap decomposition. Natural-log points (100 x change in ln); terms add up exactly.")
    print("A positive term widens the gap between output per worker and real pay.")

    # ------------------------------------------------------------------ inputs
    header("Inputs")
    print(
        f"AMECO autumn 2026 (re-issue of 27 November 2026), outturns to {sources.LAST_OUTTURN}; series {', '.join(c for c, _ in sources.AMECO_SERIES.values())}."
    )
    print(
        f"OECD MIN2AVE: median-to-mean ratio for {MM.index.get_level_values('iso').nunique()} countries, {MM.index.get_level_values('year').min()}-{MM.index.get_level_values('year').max()}."
    )
    print(
        f"WDI: {len(sources.WDI_CODES)} indicators, {W['py'].shape[0]} economies with an ISO3 code. PWT 10.01: {P['isocode'].nunique()} countries, {P['year'].min()}-{P['year'].max()}."
    )

    # Identity check on AMECO: ln RWCDC - ln RVGDE - ln ALCD0 - ln(PVGD/PCPH) is a constant per country.
    devs, agg_devs = [], []
    for c in A["rwc"].index:
        if c not in A["prod"].index or c not in A["ls"].index:
            continue
        k = np.log(A["rwc"].loc[c]) - np.log(A["prod"].loc[c]) - np.log(A["ls"].loc[c]) - np.log(A["py"].loc[c] / A["pc"].loc[c])
        k = k.loc[2000:2025].dropna()
        if len(k) > 1:
            (devs if len(c) == 3 and c != "D_W" else agg_devs).append(k.max() - k.min())
    print(
        f"AMECO identity check (real compensation per employee = productivity x wage share x GDP/consumption deflator), 2000-2025: largest range of the constant across {len(devs)} countries {max(devs):.1e} log units; across {len(agg_devs)} aggregates {max(agg_devs):.1e} (aggregates chain each series separately)."
    )

    # ------------------------------------------------------------------ United States
    header("United States, AMECO total economy and OECD median-to-mean ratio")
    us = ameco_factors("USA")
    ls_us = A["ls"].loc["USA"]
    print(
        f"Adjusted wage share of GDP: 1973 {100 * ls_us[1973]:.1f}%, 2000 {100 * ls_us[2000]:.1f}%, 2025 {100 * ls_us[2025]:.1f}% (minimum {100 * ls_us.loc[1960:2025].min():.1f}% in {int(ls_us.loc[1960:2025].idxmin())})."
    )
    print(
        f"Same share of net domestic product: 1973 {100 * us.at[1973, 's_net']:.1f}%, 2000 {100 * us.at[2000, 's_net']:.1f}%, 2025 {100 * us.at[2025, 's_net']:.1f}%."
    )
    print(
        f"Depreciation (consumption of fixed capital) as a share of GDP: 1973 {100 * (1 - us.at[1973, 'n']):.1f}%, 2000 {100 * (1 - us.at[2000, 'n']):.1f}%, 2025 {100 * (1 - us.at[2025, 'n']):.1f}%."
    )
    cpi_us, pc_us = A["cpi"].loc["USA"], A["pc"].loc["USA"]
    print(
        f"Consumer prices in 1980: national CPI {pct(np.log(cpi_us[1980] / cpi_us[1979]))}, consumption deflator {pct(np.log(pc_us[1980] / pc_us[1979]))} "
        f"(the CPI is the official CPI-U, not the research series); average gap 1973-2025 {100 * (np.log(cpi_us[2025] / cpi_us[1973]) - np.log(pc_us[2025] / pc_us[1973])) / 52:.2f} log points a year."
    )
    m = MM.xs("USA", level="iso")
    print(
        f"Median-to-mean earnings of full-time employees: 1973 {m[1973]:.3f}, 1993 {m[1993]:.3f}, 1994 {m[1994]:.3f}, 2000 {m[2000]:.3f}, 2025 {m[2025]:.3f}."
    )
    print(
        f"  The 1993-1994 step (CPS redesign year) is {lp(np.log(m[1994] / m[1993]))} log points of the 1973-2025 change of {lp(np.log(m[2025] / m[1973]))}."
    )
    us_rows = []
    for t0, t1 in [(1973, 2025), (1973, 1995), (1995, 2025), (2000, 2025), (2015, 2025)]:
        r = dc.decompose(us, t0, t1)
        r.update({"t0": t0, "t1": t1})
        us_rows.append(r)
        print(
            f"{t0}-{t1}: productivity {lp(r['productivity'])} ({pct(r['productivity'])}); real median pay in CPI prices {lp(r['pay_median_cpi'])} ({pct(r['pay_median_cpi'])}); gap {lp(r['gap'])}."
        )
        print(f"  terms: {terms_line(r, list(dc.TERMS))}.")
        shares = ", ".join(f"{low(dc.LABELS[t])} {share(r[t] / r['gap'])}" for t in dc.TERMS)
        print(f"  shares of the gap: {shares}.")
        print(
            f"  gap per year {100 * r['gap'] / (t1 - t0):.2f} log points; real mean pay in CPI prices {lp(r['pay_mean_cpi'])}; gap to mean pay {lp(r['gap_mean'])}."
        )
    pd.DataFrame(us_rows).to_csv(RESULTS / "us_periods.csv", index=False)

    cum = dc.cumulative(us.loc[1973:2025], 1973)
    cum.to_csv(RESULTS / "us_cumulative.csv")
    paths = pd.DataFrame(
        {
            "productivity": us["q"],
            "pay_mean_gdp_deflator": us["q"] * us["s_net"] * us["n"],
            "pay_mean_consumption_deflator": us["q"] * us["s_net"] * us["n"] * us["py_pc"],
            "pay_mean_cpi": us["q"] * us["s_net"] * us["n"] * us["py_pc"] * us["pc_cpi"],
            "pay_median_cpi": us["q"] * us["s_net"] * us["n"] * us["py_pc"] * us["pc_cpi"] * us["m"],
        }
    ).loc[1973:2025]
    paths = 100 * paths / paths.loc[1973]
    paths.to_csv(RESULTS / "us_paths.csv")
    print(
        "Index 1973 = 100 in 2025: productivity {:.0f}; mean pay in GDP prices {:.0f}; in consumption prices {:.0f}; in CPI prices {:.0f}; median pay in CPI prices {:.0f}.".format(
            *paths.loc[2025].to_numpy()
        )
    )
    yr_max = int(cum["labour_share"].idxmax())
    print(
        f"Cumulative labour-share term since 1973: {lp(cum.at[2000, 'labour_share'])} by 2000, {lp(cum.at[2014, 'labour_share'])} by 2014, peak {lp(cum['labour_share'].max())} in {yr_max}, {lp(cum.at[2025, 'labour_share'])} by 2025."
    )

    roll = []
    for t0 in range(1973, 2016):
        r = dc.decompose(us, t0, t0 + 10)
        roll.append({"t0": t0, "t1": t0 + 10, "gap": r["gap"], "labour_share": r["labour_share"], "share": r["labour_share"] / r["gap"]})
    roll = pd.DataFrame(roll)
    roll.to_csv(RESULTS / "us_rolling_10y.csv", index=False)
    pos = roll[roll["gap"] > 0.02]
    print(
        f"Ten-year windows 1973-1983 to 2015-2025 (gap above 2 log points: {len(pos)} of {len(roll)}): labour-share term as a share of the gap from {share(pos['share'].min())} to {share(pos['share'].max())}; median {share(pos['share'].median())}."
    )
    for t0 in (1973, 1985, 1995, 2005, 2015):
        rr = roll[roll["t0"] == t0].iloc[0]
        print(f"  {t0}-{t0 + 10}: gap {lp(rr['gap'])}, labour-share term {lp(rr['labour_share'])} ({share(rr['share'])}).")

    spec_rows = []
    for t0, t1 in [(1973, 2025), (2000, 2025)]:
        sg = dc.specification_gaps(us, t0, t1)
        sg["window"] = f"{t0}-{t1}"
        spec_rows.append(sg)
        lo, hi = sg.loc[sg["gap"].idxmin()], sg.loc[sg["gap"].idxmax()]
        print(
            f"Twelve specifications {t0}-{t1}: gap from {lp(lo['gap'])} ({lo['productivity']}, {lo['deflator']}, {lo['pay']}) to {lp(hi['gap'])} ({hi['productivity']}, {hi['deflator']}, {hi['pay']})."
        )
        for _, row in sg.iterrows():
            print(f"  {row['productivity']:5s} productivity, {row['deflator']:20s}, {row['pay']:6s} pay: {lp(row['gap'])}")
    pd.concat(spec_rows).to_csv(RESULTS / "us_specifications.csv", index=False)
    r = dc.decompose(us, 1973, 2025)
    print(
        f"Net productivity, CPI, median pay (the circulating chart's choices) 1973-2025: gap {lp(r['gap'] - r['depreciation'])}, of which labour share {lp(r['labour_share'])} ({share(r['labour_share'] / (r['gap'] - r['depreciation']))})."
    )
    wc = A["wsh"].loc["USA"] / A["wch"].loc["USA"]
    print(
        f"Wages and salaries over compensation (households, AMECO, last outturn {int(wc.dropna().index.max())}): 1973 {wc[1973]:.3f}, 2021 {wc[2021]:.3f}; using wages instead of compensation would add {lp(-np.log(wc[2021] / wc[1973]))} log points to the 1973-2021 gap."
    )

    # ------------------------------------------------------------------ AMECO panel
    t0, t1 = AMECO_WINDOW
    header(f"AMECO panel {t0}-{t1}: gap to mean pay in CPI prices, four terms; dispersion where the OECD has it")
    rows, missing = [], []
    for c in sorted(A["ls"].index):
        if len(c) != 3 or c == "D_W":
            continue
        if any(c not in A[k].index for k in ("prod", "ls", "py", "pc", "cpi", "ukct", "gdp")):
            missing.append(c)
            continue
        f = ameco_factors(c)
        need = ["q", "s_net", "n", "py_pc", "pc_cpi"]
        if f.loc[[t0, t1], need].isna().any().any():
            missing.append(c)
            continue
        r = dc.decompose(f, t0, t1)
        r["country"] = sources.AMECO_TO_ISO.get(c, c)
        rows.append(r)
    panel = pd.DataFrame(rows).set_index("country")
    panel.to_csv(RESULTS / f"ameco_panel_{t0}_{t1}.csv")
    print(f"{len(panel)} countries with complete data at both ends; left out for missing data: {', '.join(missing)}.")
    print(
        f"Median productivity growth {lp(panel['productivity'].median())}; median gap to mean pay {lp(panel['gap_mean'].median())}; gap negative (pay grew faster than productivity) in {int((panel['gap_mean'] < 0).sum())} of {len(panel)}."
    )
    print(f"Median terms: {', '.join(f'{low(dc.LABELS[t])} {lp(panel[t].median())}' for t in FOUR)}.")
    lead = panel[FOUR].abs().idxmax(axis=1)
    print("Largest term in absolute value: " + ", ".join(f"{low(dc.LABELS[t])} {int((lead == t).sum())}" for t in FOUR) + ".")
    print(f"Labour share of net output fell (term > 0) in {int((panel['labour_share'] > 0).sum())} of {len(panel)}.")
    vs = dc.variance_shares(panel, FOUR)
    bs = dc.bootstrap_shares(panel, FOUR, REPS, SEED)
    print(
        f"Cross-country variance of the gap to mean pay owed to each term (Cov(term, gap) / Var(gap), {REPS} bootstrap draws over countries, 90% interval):"
    )
    for t in FOUR:
        print(f"  {low(dc.LABELS[t])}: {share(vs[t])} [{share(bs.at[t, 'p05'])}, {share(bs.at[t, 'p95'])}]")
    corr = panel["gap_mean"].corr(panel["labour_share"])
    print(f"Correlation of the gap with the labour-share term {corr:.2f} (R squared {corr**2:.2f}).")
    rank_gap = panel["gap_mean"].rank(ascending=False)
    rank_ls = panel["labour_share"].rank(ascending=False)
    print(f"Spearman rank correlation of the gap and the labour-share term {spearman(panel['gap_mean'], panel['labour_share']):.2f}.")
    top_gap = list(rank_gap.sort_values().index[:5])
    top_ls = list(rank_ls.sort_values().index[:5])
    print(f"Five largest gaps: {', '.join(top_gap)}. Five largest falls in the net labour share: {', '.join(top_ls)}.")
    for c in ["USA", "JPN", "DEU", "FRA", "ITA", "ESP", "PRT", "GBR", "IRL", "POL", "ROU", "BGR", "EST", "LUX", "NLD", "SWE"]:
        if c in panel.index:
            r = panel.loc[c]
            disp = f", dispersion {lp(r['dispersion'])}, gap to median {lp(r['gap'])}" if not np.isnan(r["dispersion"]) else ""
            print(f"  {c}: productivity {lp(r['productivity'])}, gap to mean {lp(r['gap_mean'])} = {terms_line(r, FOUR)}{disp}.")
    sub = panel.dropna(subset=["dispersion"])
    vs5 = dc.variance_shares(sub, list(dc.TERMS))
    bs5 = dc.bootstrap_shares(sub, list(dc.TERMS), REPS, SEED)
    print(f"Countries with the median-to-mean ratio at both ends: {len(sub)} ({', '.join(sub.index)}). Variance of the gap to median pay:")
    for t in dc.TERMS:
        print(f"  {low(dc.LABELS[t])}: {share(vs5[t])} [{share(bs5.at[t, 'p05'])}, {share(bs5.at[t, 'p95'])}]")
    print(
        f"  median dispersion term {lp(sub['dispersion'].median())}; median pay fell behind mean pay (term > 0) in {int((sub['dispersion'] > 0).sum())} of {len(sub)}."
    )
    rows24 = []
    for c in sorted(A["ls"].index):
        if len(c) != 3 or c == "D_W" or any(c not in A[k].index for k in ("prod", "ls", "py", "pc", "cpi", "ukct", "gdp")):
            continue
        f = ameco_factors(c)
        if f.loc[[t0, 2024], ["q", "s_net", "n", "py_pc", "pc_cpi"]].isna().any().any():
            continue
        r = dc.decompose(f, t0, 2024)
        r["country"] = c
        rows24.append(r)
    p24 = pd.DataFrame(rows24).set_index("country")
    v24 = dc.variance_shares(p24, FOUR)
    added = sorted(set(p24.index) - set(A["ls"].index[A["ls"].index.isin(panel.index)]) - {"ROM"})
    print(
        f"Robustness {t0}-2024 ({len(p24)} countries, adds {', '.join(added)}): variance shares "
        + ", ".join(f"{low(dc.LABELS[t])} {share(v24[t])}" for t in FOUR)
        + "."
    )
    agg = {}
    for c, name in sources.AMECO_AGGREGATES.items():
        r = dc.decompose(ameco_factors(c), t0, t1)
        agg[c] = r
        print(f"{name}: productivity {lp(r['productivity'])}, gap to mean pay {lp(r['gap_mean'])} = {terms_line(r, FOUR)}.")
    pd.DataFrame(agg).T.to_csv(RESULTS / f"ameco_aggregates_{t0}_{t1}.csv")
    for c in ("ROM", "IRL"):
        ls_c = A["ls"].loc[c]
        emp_share = A["employees"].loc[c] / A["employment"].loc[c]
        print(
            f"{sources.AMECO_TO_ISO.get(c, c)}: adjusted wage share {100 * ls_c[t0]:.1f}% ({t0}) and {100 * ls_c[t1]:.1f}% ({t1}); "
            f"employees as a share of persons employed {100 * emp_share[t0]:.0f}% and {100 * emp_share[t1]:.0f}%."
        )
    jp = ameco_factors("JPN")
    print(
        f"Japan adjusted wage share: 2000 {100 * jp.at[2000, 's_net'] * jp.at[2000, 'n']:.1f}%, 2025 {100 * jp.at[2025, 's_net'] * jp.at[2025, 'n']:.1f}%."
    )
    kr = A["ls"].loc["KOR"].dropna()
    print(
        f"Korea in AMECO: adjusted wage share only {int(kr.index.min())}-{int(kr.index.max())} ({100 * kr.iloc[0]:.1f}% to {100 * kr.iloc[-1]:.1f}%), so it is not in the 2000-2025 panel."
    )

    # ------------------------------------------------------------------ broad panel
    t0, t1 = PWT_WINDOW
    header(f"Broad panel {t0}-{t1}: PWT 10.01 labour share and output per worker, WDI deflators and CPI (three terms, gross labour share)")
    rows, why = (
        [],
        {
            "no labour share at both ends": [],
            "labour share carried forward before the end year": [],
            "labour share nearly constant (imputed)": [],
            "missing prices or output": [],
            "inflation above 15% a year": [],
        },
    )
    for iso, g in P.groupby("isocode"):
        g = g.set_index("year")
        if pd.isna(g["labsh"].get(t0)) or pd.isna(g["labsh"].get(t1)):
            why["no labour share at both ends"].append(iso)
            continue
        if (dc.last_changed_year(g["labsh"]) or 0) < t1:
            why["labour share carried forward before the end year"].append(iso)
            continue
        if g.loc[t0:t1, "labsh"].nunique() < 5:
            why["labour share nearly constant (imputed)"].append(iso)
            continue
        if iso not in W["py"].index:
            why["missing prices or output"].append(iso)
            continue
        f = pwt_factors(iso)
        if f.loc[[t0, t1], ["q", "s_net", "py_pc", "pc_cpi"]].isna().any().any():
            why["missing prices or output"].append(iso)
            continue
        infl = np.log(W["cpi"].at[iso, t1] / W["cpi"].at[iso, t0]) / (t1 - t0)
        if np.exp(infl) - 1 > MAX_INFLATION:
            why["inflation above 15% a year"].append(iso)
            continue
        r = dc.decompose(f, t0, t1)
        r["country"] = iso
        r["name"] = g["country"].iloc[0]
        r["cpi_inflation"] = float(np.exp(infl) - 1)
        rows.append(r)
    broad = pd.DataFrame(rows).set_index("country")
    broad.to_csv(RESULTS / f"broad_panel_{t0}_{t1}.csv")
    print(f"{len(broad)} countries. Left out: " + "; ".join(f"{k} {len(v)}" for k, v in why.items()) + ".")
    print(f"  Inflation above 15%: {', '.join(why['inflation above 15% a year']) or 'none'}.")
    print(
        f"Median productivity growth {lp(broad['productivity'].median())}; median gap to mean pay {lp(broad['gap_mean'].median())}; gap negative in {int((broad['gap_mean'] < 0).sum())} of {len(broad)}."
    )
    print(
        f"Labour share fell (term > 0) in {int((broad['labour_share'] > 0).sum())} of {len(broad)}. Median terms: {', '.join(f'{low(GROSS[t])} {lp(broad[t].median())}' for t in THREE)}."
    )
    vsb = dc.variance_shares(broad, THREE)
    bsb = dc.bootstrap_shares(broad, THREE, REPS, SEED)
    print("Cross-country variance of the gap to mean pay owed to each term (90% bootstrap interval):")
    for t in THREE:
        print(f"  {low(GROSS[t])}: {share(vsb[t])} [{share(bsb.at[t, 'p05'])}, {share(bsb.at[t, 'p95'])}]")
    corr = broad["gap_mean"].corr(broad["labour_share"])
    print(
        f"Correlation of the gap with the labour-share term {corr:.2f} (R squared {corr**2:.2f}); Spearman {spearman(broad['gap_mean'], broad['labour_share']):.2f}."
    )
    opposite = broad[np.sign(broad["gap_mean"]) != np.sign(broad["labour_share"])]
    print(f"Gap and labour-share term of opposite sign in {len(opposite)} of {len(broad)} countries.")
    lead = broad[THREE].abs().idxmax(axis=1)
    print("Largest term in absolute value: " + ", ".join(f"{low(GROSS[t])} {int((lead == t).sum())}" for t in THREE) + ".")
    for iso in ["CHN", "IND", "KOR", "USA", "JPN", "DEU", "GBR", "FRA", "BRA", "MEX", "IDN", "ZAF", "TUR", "RUS", "VNM", "THA"]:
        if iso in broad.index:
            r = broad.loc[iso]
            print(f"  {iso}: productivity {lp(r['productivity'])}, gap to mean {lp(r['gap_mean'])} = {terms_line(r, THREE, GROSS)}.")
    # Robustness: other windows and no inflation cut.
    for a, b in [(1995, 2016), (2000, 2014)]:
        rows2 = []
        for iso, g in P.groupby("isocode"):
            g = g.set_index("year")
            if pd.isna(g["labsh"].get(a)) or pd.isna(g["labsh"].get(b)) or (dc.last_changed_year(g["labsh"]) or 0) < b:
                continue
            if g.loc[a:b, "labsh"].nunique() < 5 or iso not in W["py"].index:
                continue
            f = pwt_factors(iso)
            if f.loc[[a, b], ["q", "s_net", "py_pc", "pc_cpi"]].isna().any().any():
                continue
            if np.exp(np.log(W["cpi"].at[iso, b] / W["cpi"].at[iso, a]) / (b - a)) - 1 > MAX_INFLATION:
                continue
            rows2.append(dc.decompose(f, a, b))
        d2 = pd.DataFrame(rows2)
        v2 = dc.variance_shares(d2, THREE)
        print(f"Robustness {a}-{b}: {len(d2)} countries; variance shares " + ", ".join(f"{low(GROSS[t])} {share(v2[t])}" for t in THREE) + ".")
    us_pwt = broad.loc["USA", "labour_share"]
    us_am = -np.log(A["ls"].at["USA", t1] / A["ls"].at["USA", t0])
    print(f"Cross-check, United States {t0}-{t1}: labour-share term {lp(us_pwt)} in PWT, {lp(us_am)} with the AMECO gross adjusted wage share.")

    # ------------------------------------------------------------------ China
    header("China: PWT 10.01 labour share and output per worker, WDI prices; WDI extension to 2024")
    cn = P[P["isocode"] == "CHN"].set_index("year")
    ls = cn["labsh"]
    print(
        f"PWT labour share: 1995 {100 * ls[1995]:.1f}%, minimum {100 * ls.loc[1995:2016].min():.1f}% in {int(ls.loc[1995:2016].idxmin())}, 2016 {100 * ls[2016]:.1f}%; last year it changes {dc.last_changed_year(ls)} (2017-2019 repeat 2016)."
    )
    fc = pwt_factors("CHN")
    china_rows = []
    for a, b in [(1995, 2016), (1995, 2010), (2010, 2016)]:
        r = dc.decompose(fc, a, b)
        r.update({"t0": a, "t1": b})
        china_rows.append(r)
        print(
            f"{a}-{b}: productivity {lp(r['productivity'])} ({pct(r['productivity'])}); implied real mean pay in CPI prices {lp(r['pay_mean_cpi'])} ({pct(r['pay_mean_cpi'])}); gap {lp(r['gap_mean'])} = {terms_line(r, THREE, GROSS)}."
        )
    pd.DataFrame(china_rows).to_csv(RESULTS / "china_periods.csv", index=False)
    years = range(1995, 2025)
    ext = pd.DataFrame(
        {
            "prod_ppp": W["prod_ppp"].loc["CHN"].reindex(years),
            "py_pc": (W["py"].loc["CHN"] / W["pc"].loc["CHN"]).reindex(years),
            "pc_cpi": (W["pc"].loc["CHN"] / W["cpi"].loc["CHN"]).reindex(years),
            "labsh_pwt": ls.reindex(years).where(pd.Series(years, index=years) <= 2016),
            "q_pwt": (cn["rgdpna"] / cn["emp"]).reindex(years).where(pd.Series(years, index=years) <= 2016),
        }
    )
    ext.to_csv(RESULTS / "china_series.csv")
    r_idx = 100 * ext["py_pc"] / ext.at[1995, "py_pc"]
    print(
        f"GDP deflator / consumption deflator, 1995 = 100: 1999 {r_idx[1999]:.1f}, 2011 {r_idx[2011]:.1f}, 2016 {r_idx[2016]:.1f}, 2024 {r_idx[2024]:.1f}; "
        f"1999-2011 {pct(np.log(r_idx[2011] / r_idx[1999]))}. Index 2016 (1995 = 100): output per worker {100 * np.exp(np.log(ext.at[2016, 'q_pwt'] / ext.at[1995, 'q_pwt'])):.0f}."
    )
    g_pwt = np.log(ext.at[2016, "q_pwt"] / ext.at[1995, "q_pwt"])
    g_wdi = np.log(ext.at[2016, "prod_ppp"] / ext.at[1995, "prod_ppp"])
    print(f"Output per worker 1995-2016: PWT {lp(g_pwt)}, WDI (ILO employment) {lp(g_wdi)}.")
    print(
        f"WDI 2016-2024: output per worker {lp(np.log(ext.at[2024, 'prod_ppp'] / ext.at[2016, 'prod_ppp']))}; output-vs-consumer-price term {lp(-np.log(ext.at[2024, 'py_pc'] / ext.at[2016, 'py_pc']))}; CPI-vs-deflator term {lp(-np.log(ext.at[2024, 'pc_cpi'] / ext.at[2016, 'pc_cpi']))}."
    )
    print(
        f"WDI 2021-2024: output-vs-consumer-price term {lp(-np.log(ext.at[2024, 'py_pc'] / ext.at[2021, 'py_pc']))} (GDP deflator {pct(np.log(W['py'].at['CHN', 2024] / W['py'].at['CHN', 2021]))}, consumption deflator {pct(np.log(W['pc'].at['CHN', 2024] / W['pc'].at['CHN', 2021]))})."
    )

    # ------------------------------------------------------------------ Korea and India in the broad panel
    header("Korea and India, PWT and WDI")
    kf = pwt_factors("KOR")
    for a, b in [(2000, 2016), (1995, 2016)]:
        r = dc.decompose(kf, a, b)
        print(
            f"Korea {a}-{b}: productivity {lp(r['productivity'])}, gap to mean pay {lp(r['gap_mean'])} = {terms_line(r, THREE, GROSS)}; output-price term as a share of the gap {share(r['output_prices'] / r['gap_mean'])}."
        )
    r = dc.decompose(pwt_factors("IND"), 2000, 2016)
    print(f"India 2000-2016: productivity {lp(r['productivity'])}, gap to mean pay {lp(r['gap_mean'])} = {terms_line(r, THREE, GROSS)}.")


if __name__ == "__main__":
    main()
