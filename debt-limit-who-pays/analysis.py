"""Who paid when debt reached its limit: euro programme countries against countries with their own currency, 2008-2015.

    python fetch.py      # once: download and verify the pinned registry files
    python analysis.py   # prints every number the article quotes (output.txt is the reference run)

Sections: (1) size of the shock, (2) pay in euros, (3) price or quantity, (4) the cross-section of 39 countries,
(5) who lost jobs, (6) income by decile, (7) poverty and deprivation, (8) emigration, (9) debt arithmetic,
(10) real interest rates. The figures (figures.py) are drawn from the same functions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import measures as m
import panel as p

BASE, END = 2007, 2013  # the year before the crisis and the year euro programme countries were near their low point
DEBT_END = 2014  # 2015 is left out: Irish GDP jumped 25% that year as multinationals moved assets, which would
# show up as a large "real growth" reduction in the Irish debt ratio


def name(geo: str) -> str:
    return p.EIGHT[geo][1]


def iso(geo: str) -> str:
    return p.EIGHT[geo][0]


# (1) Size of the shock -------------------------------------------------------------------------------------------
def shock_table() -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        c = iso(g)
        y = p.ameco(c, "gdp_real")
        u = p.ameco(c, "unemp")
        ca = p.ameco(c, "ca")
        debt = p.ameco(c, "debt")
        xne = p.ameco(c, "xne")
        ty, tv = m.trough(y, 2008, 2016)
        uy, uv = m.peak(u, 2008, 2016)
        rows.append({
            "geo": g, "debt_2007": debt[2007], "debt_2013": debt[2013], "debt_2015": debt[2015],
            "ca_low": ca.loc[2006:2008].min(), "ca_2013": ca[2013],
            "gdp_trough_year": ty, "gdp_trough": m.pct_change(y, BASE, ty), "gdp_back": m.first_year_at_or_above(y, y[BASE], ty),
            "gdp_2013": m.pct_change(y, BASE, 2013), "gdp_2019": m.pct_change(y, BASE, 2019), "gdp_2025": m.pct_change(y, BASE, 2025),
            "u_2007": u[2007], "u_peak_year": uy, "u_peak": uv, "u_2019": u[2019],
            "xne_2007_2009": m.pct_change(xne, 2007, 2009),
        })  # fmt: skip
    out = pd.DataFrame(rows).set_index("geo")
    return out.astype({"gdp_trough_year": int, "u_peak_year": int, "gdp_back": "Int64"})


# (2) Pay in euros ----------------------------------------------------------------------------------------------------
def pay_index(currency: str = "eur", base: int = BASE) -> pd.DataFrame:
    """Compensation per employee, index base = 100, in euros or national currency."""
    col = "pay_eur" if currency == "eur" else "pay_nac"
    out = {}
    for g in p.EIGHT:
        s = p.ameco(iso(g), col)
        out[g] = 100 * s / s[base]
    return pd.DataFrame(out)


def pay_table() -> pd.DataFrame:
    eur = pay_index("eur")
    nac = pay_index("nac")
    rows = []
    for g in p.EIGHT:
        real = p.ameco(iso(g), "pay_real")
        rows.append({"geo": g, "eur_2009": eur.loc[2009, g], "eur_2010": eur.loc[2010, g], "eur_2013": eur.loc[2013, g],
                     "nac_2013": nac.loc[2013, g], "real_2010": m.pct_change(real, BASE, 2010), "real_2013": m.pct_change(real, BASE, 2013)})  # fmt: skip
    return pd.DataFrame(rows).set_index("geo")


# (3) Price or quantity -----------------------------------------------------------------------------------------------
def wage_bill_table(a: int = BASE, b: int = END) -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        c = iso(g)
        rows.append({"geo": g, **m.wage_bill_split(p.ameco(c, "pay_real"), p.ameco(c, "employees"), a, b)})
    return pd.DataFrame(rows).set_index("geo")


# (4) Cross-section ---------------------------------------------------------------------------------------------------
def cross_section() -> pd.DataFrame:
    """One row per country: the largest current-account deficit of 2006-2008 (the borrowing that had to stop) and the
    adjustment that followed."""
    rows = []
    for c in p.CROSS:
        ca = p.ameco(c, "ca")
        u = p.ameco(c, "unemp")
        y = p.ameco(c, "gdp_real")
        pay = p.ameco(c, "pay_eur")
        rows.append({
            "iso": c, "peg": c in p.HARD_PEG, "soft_peg": c in p.SOFT_PEG,
            "ca_low": ca.loc[2006:2008].min(), "ca_change": ca[2013] - ca.loc[2006:2008].min(),
            "u_rise": u.loc[2008:2015].max() - u[2007], "u_rise_2013": u[2013] - u[2007],
            "gdp_trough": 100 * np.log(y.loc[2008:2015].min() / y[2007]),
            "pay_eur_2010": m.log_change(pay, 2007, 2010),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("iso")


def fit(t: pd.DataFrame, outcome: str, peg_col: str = "peg", interaction: bool = False, draws: int = 20000) -> dict:
    t = t.dropna(subset=[outcome, "ca_low"])
    y = t[outcome].to_numpy(float)
    peg = t[peg_col].to_numpy(float)
    cols = [np.ones(len(t)), peg, t["ca_low"].to_numpy(float)]
    if interaction:
        cols.append(peg * t["ca_low"].to_numpy(float))
    X = np.column_stack(cols)
    b, se = m.ols(y, X)
    loo = m.leave_one_out(y, X, 1)
    return {"n": len(t), "b": b, "se": se, "p_perm": m.permutation_pvalue(y, X, 1, draws=draws), "loo_min": loo.min(),
            "loo_max": loo.max(), "loo_argmin": t.index[loo.argmin()], "loo_argmax": t.index[loo.argmax()],
            "r2": 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()}  # fmt: skip


def group_slopes(t: pd.DataFrame, outcome: str = "u_rise") -> dict[str, tuple[float, float]]:
    """Separate line (intercept, slope on the current-account low) for each group, as drawn in figure 4."""
    out = {}
    for label, sub in (("peg", t[t["peg"]]), ("own", t[~t["peg"]])):
        sub = sub.dropna(subset=[outcome, "ca_low"])
        X = np.column_stack([np.ones(len(sub)), sub["ca_low"]])
        out[label] = tuple(np.linalg.lstsq(X, sub[outcome], rcond=None)[0])
    return out


# (5) Who lost jobs ---------------------------------------------------------------------------------------------------
GROUPS = {"youth": ("Y15-24", "TOTAL"), "low_ed": ("Y25-64", "ED0-2"), "mid_ed": ("Y25-64", "ED3_4"), "high_ed": ("Y25-64", "ED5-8"),
          "all": ("Y15-74", "TOTAL")}  # fmt: skip


def jobs_table(a: int = 2008, b: int = END) -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        row = {"geo": g}
        for k, (age, ed) in GROUPS.items():
            s = p.unemployment(g, age, ed)
            row[f"{k}_{a}"] = s.get(a, np.nan)
            row[f"{k}_{b}"] = s.get(b, np.nan)
        lt = p.long_term_share(g)
        row[f"ltu_{a}"] = lt.get(a, np.nan)
        row[f"ltu_{b}"] = lt.get(b, np.nan)
        row["ltu_peak_year"], row["ltu_peak"] = m.peak(lt, 2009, 2016)
        row["ltu_peak_year"] = int(row["ltu_peak_year"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("geo")


# (6) Income by decile ------------------------------------------------------------------------------------------------
SILC_BASE = 2008  # survey year 2008, income of 2007


def silc_last_clean(g: str) -> int:
    """Last survey year that can be compared with 2008 without crossing a break in series."""
    later = [y for y in p.silc_breaks(g) if y > SILC_BASE]
    return (min(later) - 1) if later else 2016


def decile_change(g: str, end: int | None = None) -> tuple[int, pd.Series]:
    """Real change (%) in each decile's mean income from the 2008 survey to ``end`` (default: the survey year with the
    lowest real mean income, 2009-2016, not crossing a break)."""
    r = p.real_decile_means(g)
    if end is None:
        last = min(2016, silc_last_clean(g))
        end = int(r.loc[2009:last, "mean"].idxmin())
    return end, 100 * (r.loc[end] / r.loc[SILC_BASE] - 1)


# (7) Poverty and deprivation -----------------------------------------------------------------------------------------
def poverty_table() -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        s = p.anchored_poverty(g)
        py, pv = m.peak(s, 2009, min(2016, silc_last_clean(g)))
        row = {"geo": g, "pov_2008": s[2008], "pov_peak_year": py, "pov_peak": pv, "pov_2013": s.get(2013, np.nan),
               "pov_2018": s.get(2018, np.nan)}  # fmt: skip
        for age in ("Y_LT18", "Y18-64", "Y_GE65"):
            a = p.anchored_poverty(g, age)
            row[f"{age}_2008"], row[f"{age}_peak"] = a[2008], a[py]
        d = p.deprivation(g)
        row["dep_2008"], row["dep_2013"] = d.get(2008, np.nan), d.get(min(END, silc_last_clean(g)), np.nan)
        row["gini_end"] = min(END, silc_last_clean(g))
        row["gini_2008"], row["gini_last"] = p.gini(g).get(2008, np.nan), p.gini(g).get(row["gini_end"], np.nan)
        rows.append(row)
    return pd.DataFrame(rows).set_index("geo").astype({"pov_peak_year": int, "gini_end": int})


# (8) Emigration ------------------------------------------------------------------------------------------------------
def emigration_table() -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        nat = p.emigration(g, "NAT")
        pop = p.ameco(iso(g), "population") * 1000
        young = sum(p.emigration(g, "NAT", a) for a in ("Y20-24", "Y25-29", "Y30-34"))
        py, pv = m.peak(nat, 2009, 2016)
        window = nat.loc[2009:2015]
        base = nat.get(2008, np.nan)
        rows.append({"geo": g, "nat_2008": base, "nat_peak_year": int(py), "nat_peak": pv,
                     "rate_2008": 1000 * base / pop[2008], "rate_peak": 1000 * pv / pop[py],
                     "years_2009_2015": len(window), "cum_2009_2015_pct": 100 * window.sum() / pop[2008],
                     "excess_2009_2015": window.sum() - len(window) * base, "excess_pct": 100 * (window.sum() - len(window) * base) / pop[2008],
                     "young_share_peak": 100 * young.get(py, np.nan) / pv if py in young.index else np.nan})  # fmt: skip
    return pd.DataFrame(rows).set_index("geo")


def emigration_rates() -> pd.DataFrame:
    out = {}
    for g in p.EIGHT:
        pop = p.ameco(iso(g), "population") * 1000
        nat = p.emigration(g, "NAT")
        out[g] = 1000 * nat / pop.reindex(nat.index)
    return pd.DataFrame(out)


# (9) Debt arithmetic -------------------------------------------------------------------------------------------------
PARTS = ["primary_deficit", "interest", "real_growth", "inflation", "stock_flow"]


def debt_parts(g: str, a: int = BASE, b: int = DEBT_END) -> pd.DataFrame:
    c = iso(g)
    return m.debt_decomposition(p.ameco(c, "debt"), p.ameco(c, "primary"), p.ameco(c, "interest"), p.ameco(c, "gdp_real"),
                                p.ameco(c, "gdp_nom"), a, b)  # fmt: skip


def debt_table() -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        d = debt_parts(g)
        rows.append({"geo": g, "change": d["change"].sum(), **d[PARTS].sum().to_dict()})
    return pd.DataFrame(rows).set_index("geo")


# (10) Real interest rates --------------------------------------------------------------------------------------------
def rates_table(a: int = 2009, b: int = 2015) -> pd.DataFrame:
    rows = []
    for g in p.EIGHT:
        c = iso(g)
        h = p.hicp(g)
        infl = 100 * (h.loc[a:b] / h.shift(1).loc[a:b] - 1)
        rows.append({"geo": g, "long_real": p.ameco(c, "long_real").loc[a:b].mean(), "short_real": p.ameco(c, "short_real").loc[a:b].mean(),
                     "long_nom": p.ameco(c, "long_nom").loc[a:b].mean(), "inflation": infl.mean(),
                     "short_real_negative_years": int((p.ameco(c, "short_real").loc[a:b] < 0).sum())})  # fmt: skip
    return pd.DataFrame(rows).set_index("geo")


# Printing ------------------------------------------------------------------------------------------------------------
def f1(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.1f}"


def group_mean(t: pd.DataFrame, col: str, group: list[str]) -> float:
    return float(t.loc[group, col].mean())


def main() -> None:
    pd.set_option("display.width", 200)
    EG, OG = p.EURO_GROUP, p.OWN_GROUP
    print("WHO PAYS WHEN DEBT REACHES ITS LIMIT: EURO PROGRAMME COUNTRIES AND OWN-CURRENCY COUNTRIES, 2008-2015")
    print("Euro group: " + ", ".join(name(g) for g in EG) + ". Own-currency group: " + ", ".join(name(g) for g in OG) + ".")

    print("\n(1) SIZE OF THE SHOCK")
    s = shock_table()
    for g, r in s.iterrows():
        print(
            f"{name(g)}: debt {r.debt_2007:.1f}% of GDP (2007) -> {r.debt_2013:.1f}% (2013) -> {r.debt_2015:.1f}% (2015); "
            f"current account low 2006-08 {r.ca_low:.1f}% of GDP, 2013 {r.ca_2013:.1f}%; real GDP trough {r.gdp_trough:.1f}% vs 2007 in {r.gdp_trough_year:.0f}, "
            f"2013 {r.gdp_2013:.1f}%, 2019 {r.gdp_2019:.1f}%, 2025 {r.gdp_2025:.1f}%, back to the 2007 level in {'no year up to 2025' if pd.isna(r.gdp_back) else f'{r.gdp_back:.0f}'}; unemployment {r.u_2007:.1f}% (2007), "
            f"peak {r.u_peak:.1f}% ({r.u_peak_year:.0f}), {r.u_2019:.1f}% (2019); currency units per euro 2007->2009 {r.xne_2007_2009:+.1f}%"
        )
    print(
        "Current account swing, 2006-08 low to 2013, points of GDP: " + ", ".join(f"{name(g)} {r.ca_2013 - r.ca_low:+.1f}" for g, r in s.iterrows())
    )
    for label, grp in (("euro group", EG), ("own-currency group", OG)):
        print(
            f"Mean, {label}: real GDP trough {group_mean(s, 'gdp_trough', grp):.1f}%, 2013 {group_mean(s, 'gdp_2013', grp):.1f}%, "
            f"unemployment peak minus 2007 {group_mean(s, 'u_peak', grp) - group_mean(s, 'u_2007', grp):.1f} points, "
            f"current account swing to 2013 {group_mean(s, 'ca_2013', grp) - group_mean(s, 'ca_low', grp):.1f} points"
        )

    print("\n(2) PAY IN EUROS (compensation per employee, 2007 = 100)")
    pt = pay_table()
    for g, r in pt.iterrows():
        print(
            f"{name(g)}: in euros {r.eur_2009:.1f} (2009), {r.eur_2010:.1f} (2010), {r.eur_2013:.1f} (2013); in national currency {r.nac_2013:.1f} (2013); "
            f"real (consumption deflator) {r.real_2010:+.1f}% to 2010, {r.real_2013:+.1f}% to 2013"
        )

    eur = pay_index("eur")
    for g in p.EIGHT:
        print(f"  {name(g)}, in euros by year 2008-2016: " + ", ".join(f"{y} {eur.loc[y, g]:.1f}" for y in range(2008, 2017)))

    print(f"\n(3) PRICE OR QUANTITY: real wage bill {BASE}->{END}, log points (pay per employee + employees = total)")
    for a, b in ((BASE, END), (BASE, 2010)):
        w = wage_bill_table(a, b)
        print(f"Window {a}->{b}:")
        for g, r in w.iterrows():
            print(f"  {name(g)}: pay {r.pay:+.1f}, jobs {r.jobs:+.1f}, total {r.total:+.1f}")
        for label, grp in (("euro group", EG), ("own-currency group", OG)):
            print(
                f"  Mean, {label}: pay {group_mean(w, 'pay', grp):+.1f}, jobs {group_mean(w, 'jobs', grp):+.1f}, total {group_mean(w, 'total', grp):+.1f}"
            )

    print("\n(4) CROSS-SECTION: every EU member and OECD country in AMECO")
    t = cross_section()
    t_ok = t.dropna(subset=["u_rise", "ca_low"])
    print(
        f"Countries with data: {len(t_ok)} of {len(t)} (missing: {', '.join(p.NAMES3[c] for c in t.index.difference(t_ok.index))}); "
        f"no currency of their own: {int(t_ok['peg'].sum())}, own currency: {int((~t_ok['peg']).sum())}"
    )
    print("Peg group: " + ", ".join(p.NAMES3[c] for c in t_ok.index[t_ok["peg"]]))
    print(
        f"Mean unemployment rise (peak 2008-15 minus 2007): pegs {t_ok.loc[t_ok['peg'], 'u_rise'].mean():.1f} points, own currency {t_ok.loc[~t_ok['peg'], 'u_rise'].mean():.1f}; "
        f"mean current-account low: pegs {t_ok.loc[t_ok['peg'], 'ca_low'].mean():.1f}%, own currency {t_ok.loc[~t_ok['peg'], 'ca_low'].mean():.1f}%"
    )
    r = fit(t, "u_rise")
    print(
        f"u_rise = a + b*peg + c*ca_low: b = {r['b'][1]:.2f} points (HC3 s.e. {r['se'][1]:.2f}), c = {r['b'][2]:.3f} (s.e. {r['se'][2]:.3f}), "
        f"n = {r['n']}, R2 = {r['r2']:.2f}; permutation p (20,000 draws) = {r['p_perm']:.4f}; leave-one-out b from {r['loo_min']:.2f} "
        f"(without {p.NAMES3[r['loo_argmin']]}) to {r['loo_max']:.2f} (without {p.NAMES3[r['loo_argmax']]})"
    )
    ri = fit(t, "u_rise", interaction=True)
    gs = group_slopes(t)
    print(
        f"With interaction: peg {ri['b'][1]:.2f} (s.e. {ri['se'][1]:.2f}), ca_low {ri['b'][2]:.3f} (s.e. {ri['se'][2]:.3f}), "
        f"peg x ca_low {ri['b'][3]:.3f} (s.e. {ri['se'][3]:.3f}); separate lines: pegs slope {gs['peg'][1]:.3f}, own currency slope {gs['own'][1]:.3f} "
        f"(points of unemployment per point of current-account deficit, negative = larger deficit, larger rise)"
    )
    print(f"  Ratio of the two slopes (pegs over own currency): {gs['peg'][1] / gs['own'][1]:.1f}")
    for x in (-15.0, -5.0):
        print(
            f"  Fitted rise at a current-account low of {x:.0f}%: pegs {gs['peg'][0] + gs['peg'][1] * x:.1f} points, own currency {gs['own'][0] + gs['own'][1] * x:.1f}"
        )
    print("Robustness of b (peg):")
    t2 = t.copy()
    t2["peg_wide"] = t2["peg"] | t2["soft_peg"]
    checks = [
        ("unemployment in 2013 instead of the peak", fit(t, "u_rise_2013", draws=5000)),
        ("Denmark and Croatia counted as pegs", fit(t2, "u_rise", peg_col="peg_wide", draws=5000)),
        ("without the currency boards and Latvia", fit(t.drop(["BGR", "EST", "LTU", "LVA"]), "u_rise", draws=5000)),
        ("without Greece, Spain and Cyprus", fit(t.drop(["GRC", "ESP", "CYP"]), "u_rise", draws=5000)),
        ("without Iceland", fit(t.drop(["ISL"]), "u_rise", draws=5000)),
        ("EU members only", fit(t[t.index.isin(["AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GRC", "HRV", "HUN", "IRL",
                                                "ITA", "LTU", "LUX", "LVA", "MLT", "NLD", "POL", "PRT", "ROM", "SVK", "SVN", "SWE", "GBR"])], "u_rise", draws=5000)),
    ]  # fmt: skip
    for label, rr in checks:
        print(f"  {label}: b = {rr['b'][1]:.2f} (s.e. {rr['se'][1]:.2f}), permutation p = {rr['p_perm']:.4f}, n = {rr['n']}")
    for outcome, label in (
        ("gdp_trough", "real GDP trough 2008-15 vs 2007, log points"),
        ("pay_eur_2010", "pay per employee in euros 2007->2010, log points"),
    ):
        rr = fit(t, outcome, draws=5000)
        print(
            f"Other outcome, {label}: b(peg) = {rr['b'][1]:.2f} (s.e. {rr['se'][1]:.2f}), c(ca_low) = {rr['b'][2]:.3f}, permutation p = {rr['p_perm']:.4f}, n = {rr['n']}"
        )

    print(f"\n(5) WHO LOST JOBS: LFS unemployment rate, 2008 and {END}, and long-term share of the unemployed")
    j = jobs_table()
    for g, r in j.iterrows():
        print(
            f"{name(g)}: ages 15-24 {f1(r.youth_2008)} -> {f1(r[f'youth_{END}'])}; 25-64 at most lower secondary {f1(r.low_ed_2008)} -> {f1(r[f'low_ed_{END}'])}, "
            f"upper secondary {f1(r.mid_ed_2008)} -> {f1(r[f'mid_ed_{END}'])}, tertiary {f1(r.high_ed_2008)} -> {f1(r[f'high_ed_{END}'])}; all 15-74 {f1(r.all_2008)} -> {f1(r[f'all_{END}'])}; "
            f"out of work 12 months or more {f1(r.ltu_2008)}% -> {f1(r[f'ltu_{END}'])}% of the unemployed (peak {r.ltu_peak:.1f}% in {r.ltu_peak_year:.0f})"
        )
    for label, grp in (("euro group", EG), ("own-currency group", OG)):
        rise = {k: group_mean(j, f"{k}_{END}", grp) - group_mean(j, f"{k}_2008", grp) for k in GROUPS}
        print(
            f"Mean rise, {label}: youth {rise['youth']:+.1f}, low-educated {rise['low_ed']:+.1f}, upper secondary {rise['mid_ed']:+.1f}, tertiary {rise['high_ed']:+.1f}, all {rise['all']:+.1f} points"
        )

    print("\n(6) INCOME BY DECILE: real equivalised disposable income, survey 2008 (income 2007) to the low point, HICP-deflated")
    for g in p.EIGHT:
        end, ch = decile_change(g)
        breaks = [y for y in p.silc_breaks(g) if y > SILC_BASE]
        print(
            f"{name(g)}: low point survey {end} (income {end - 1}); D1 {ch['D1']:+.1f}%, D2 {ch['D2']:+.1f}%, D5 {ch['D5']:+.1f}%, D9 {ch['D9']:+.1f}%, D10 {ch['D10']:+.1f}%, "
            f"mean {ch['mean']:+.1f}%; bottom-to-top gap (D1 minus D10) {ch['D1'] - ch['D10']:+.1f} points; poorest tenth's change over the mean change {ch['D1'] / ch['mean']:.2f}; later breaks in series: {breaks or 'none'}"
        )
        if silc_last_clean(g) >= END:
            _, c13 = decile_change(g, END)
            print(f"  fixed window 2008->{END}: D1 {c13['D1']:+.1f}%, D10 {c13['D10']:+.1f}%, mean {c13['mean']:+.1f}%")

    print("\n(7) POVERTY AND DEPRIVATION: poverty rate against the 2008 line held fixed in real terms")
    pv = poverty_table()
    for g, r in pv.iterrows():
        print(
            f"{name(g)}: {r.pov_2008:.1f}% (2008) -> peak {r.pov_peak:.1f}% ({r.pov_peak_year:.0f}, {r.pov_peak - r.pov_2008:+.1f} points) -> {f1(r.pov_2013)}% (2013) -> {f1(r.pov_2018)}% (2018); "
            f"at the peak, children {r['Y_LT18_2008']:.1f} -> {r['Y_LT18_peak']:.1f}, 18-64 {r['Y18-64_2008']:.1f} -> {r['Y18-64_peak']:.1f}, 65+ {r['Y_GE65_2008']:.1f} -> {r['Y_GE65_peak']:.1f}; "
            f"severe material deprivation {f1(r.dep_2008)}% -> {f1(r.dep_2013)}% and Gini {f1(r.gini_2008)} -> {f1(r.gini_last)} ({r.gini_end:.0f})"
        )

    print("\n(8) EMIGRATION OF NATIONALS")
    em = emigration_table()
    for g, r in em.iterrows():
        if pd.isna(r.nat_2008):
            print(
                f"{name(g)}: no 2008 figure and a break in 2009 (fewer than 300 a year reported before 2012), left out; peak {r.nat_peak:,.0f} ({r.nat_peak_year:.0f})"
            )
            continue
        young = "n/a" if pd.isna(r.young_share_peak) else f"{r.young_share_peak:.0f}%"
        print(
            f"{name(g)}: {r.nat_2008:,.0f} (2008) -> peak {r.nat_peak:,.0f} ({r.nat_peak_year:.0f}); per 1,000 residents {r.rate_2008:.1f} -> {r.rate_peak:.1f}; "
            f"2009-2015 total {r.cum_2009_2015_pct:.1f}% of the 2008 population, above the 2008 pace {r.excess_2009_2015:+,.0f} people ({r.excess_pct:+.1f}% of the 2008 population); "
            f"aged 20-34 at the peak {young}"
        )

    print(f"\n(9) DEBT ARITHMETIC {BASE}->{DEBT_END}: change in the debt ratio, points of GDP")
    dt = debt_table()
    for g, r in dt.iterrows():
        print(
            f"{name(g)}: change {r.change:+.1f} = primary deficits {r.primary_deficit:+.1f} + interest {r.interest:+.1f} + real growth {r.real_growth:+.1f} "
            f"+ inflation {r.inflation:+.1f} + stock-flow {r.stock_flow:+.1f}"
        )
    gr = debt_parts("EL")
    ie = debt_parts("IE")
    isl = debt_parts("IS")
    print(
        f"Greece 2012: stock-flow {gr.loc[2012, 'stock_flow']:+.1f} points (the private-sector exchange of March 2012), debt ratio change {gr.loc[2012, 'change']:+.1f}"
    )
    print(f"Ireland 2010: primary deficit {ie.loc[2010, 'primary_deficit']:+.1f} points (bank capital injections recorded as spending)")
    print(f"Iceland 2008: stock-flow {isl.loc[2008, 'stock_flow']:+.1f} points (capital for the new banks and the central bank)")
    print(
        f"Iceland: interest {dt.loc['IS', 'interest']:+.1f} and inflation {dt.loc['IS', 'inflation']:+.1f}, net {dt.loc['IS', 'interest'] + dt.loc['IS', 'inflation']:+.1f} "
        "(indexation of CPI-linked debt is recorded as interest, so inflation raised the interest bill as it lowered the ratio)"
    )
    for label, grp in (("euro group", EG), ("own-currency group", OG)):
        print(
            f"Mean, {label}: change {group_mean(dt, 'change', grp):+.1f}, primary {group_mean(dt, 'primary_deficit', grp):+.1f}, interest {group_mean(dt, 'interest', grp):+.1f}, "
            f"real growth {group_mean(dt, 'real_growth', grp):+.1f}, inflation {group_mean(dt, 'inflation', grp):+.1f}, stock-flow {group_mean(dt, 'stock_flow', grp):+.1f}"
        )

    print("\n(10) REAL INTEREST RATES AND INFLATION, averages 2009-2015")
    rt = rates_table()
    for g, r in rt.iterrows():
        print(
            f"{name(g)}: long-term real {r.long_real:.1f}%, short-term real {r.short_real:.1f}% ({r.short_real_negative_years:.0f} of 7 years negative), "
            f"long-term nominal {r.long_nom:.1f}%, HICP inflation {r.inflation:.1f}%"
        )


if __name__ == "__main__":
    main()
