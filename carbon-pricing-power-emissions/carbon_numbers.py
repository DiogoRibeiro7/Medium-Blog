"""Every number of the article, printed in order. The committed output.txt is this script's output.

    python fetch.py && python carbon_numbers.py > output.txt

Effects are average gaps between the treated unit and its counterfactual, in log points, shown as percentage changes
(100 (e^g - 1)). Fitted quantities are rounded to three significant digits so that the output does not depend on the
last bits of the optimiser on a given machine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import analysis as A
import data as D
import methods as M
from methods import pct, sig

METHODS = ["DiD", "SC", "SDID"]


def head(title: str) -> None:
    print(f"\n== {title}")


def p(x: float) -> str:
    return sig(pct(x))


def weights(w: pd.Series, k: int = 6) -> str:
    top = w[w > 0.005].sort_values(ascending=False).head(k)
    return ", ".join(f"{i} {sig(v, 2)}" for i, v in top.items())


def window(fit: M.Fit, years: list[int]) -> float:
    base = float((fit.time_weights * fit.gap[fit.pre]).sum()) if fit.time_weights is not None else 0.0
    return float(fit.gap[years].mean() - base)


def at(series: pd.Series, years: tuple[int, ...]) -> str:
    return ", ".join(f"{y} {sig(series[y])}" for y in years)


def chg(series: pd.Series, a: int, b: int) -> str:
    return sig(100 * (series[b] / series[a] - 1))


def describe_data() -> None:
    head("Data")
    us = A.us_wide()
    rg = us[D.RGGI_ALWAYS].sum(axis=1)
    donors = A.us_donors()
    dn = us[donors].sum(axis=1)
    print(f"EIA state emissions: {us.index.min()}-{us.index.max()}, {us.shape[1]} geographies")
    print(f"US donor states: {len(donors)} ({', '.join(donors)})")
    print(f"US states dropped for emitting under {A.MIN_MT} Mt a year before 2009: {', '.join(A.us_small())}")
    print(
        f"RGGI-9 power-sector CO2, Mt: 1990 {sig(rg[1990])}, 2005 {sig(rg[2005])}, 2008 {sig(rg[2008])}, 2012 {sig(rg[2012])},"
        f" 2024 {sig(rg[2024])}"
    )
    print(
        f"RGGI-9 change: 2005-2008 {sig(100 * (rg[2008] / rg[2005] - 1))}%, 2008-2012 {sig(100 * (rg[2012] / rg[2008] - 1))}%,"
        f" 2008-2024 {sig(100 * (rg[2024] / rg[2008] - 1))}%"
    )
    print(
        f"Donor states' total change: 2005-2008 {chg(dn, 2005, 2008)}%, 2008-2012 {chg(dn, 2008, 2012)}%,"
        f" 2008-2024 {sig(100 * (dn[2024] / dn[2008] - 1))}%"
    )
    shares = (us.loc[A.US_PRE, D.RGGI_ALWAYS].mean() / us.loc[A.US_PRE, D.RGGI_ALWAYS].mean().sum()).sort_values(ascending=False)
    print("Share of the RGGI-9 pre-period emissions by state: " + ", ".join(f"{s} {sig(100 * v)}%" for s, v in shares.items()))
    eu = A.eu_wide()
    print(f"UK CO2 from 1.A.1.a (DESNZ), Mt: {at(eu['UK'], (1990, 2000, 2012, 2013, 2016, 2020, 2024))}")
    eud = A.eu_donors()
    tot = eu[eud].sum(axis=1)
    print(f"European donors: {len(eud)} ({', '.join(eud)}), dropped as too small: {', '.join(A.eu_small())}")
    print(
        f"Donors' total, Mt: 2012 {sig(tot[2012])}, 2016 {sig(tot[2016])}, 2020 {sig(tot[2020])};"
        f" change 2012-2016 {chg(tot, 2012, 2016)}%, UK {chg(eu['UK'], 2012, 2016)}%"
    )


def twfe_section() -> None:
    head("United States: two-way fixed effects, eight RGGI states (without Vermont) and the donor states")
    long = A.us_long()
    r = M.twfe(long, "ly", ["d"])
    b, se = r.coef["d"], r.se["d"]
    print(f"Observations {r.n}, states {r.clusters}, treated states {long.loc[long['treated'], 'unit'].nunique()}")
    print(
        f"TWFE coefficient {sig(b)} log points ({p(b)}%), cluster-robust SE {sig(se)},"
        f" 95% interval {p(b - 1.96 * se)}% to {p(b + 1.96 * se)}%"
    )
    rw = M.twfe(long, "ly", ["d"], weight="w")
    print(f"Weighted by pre-period emissions: {sig(rw.coef['d'])} ({p(rw.coef['d'])}%), SE {sig(rw.se['d'])}")
    units = sorted(long["unit"].unique())
    treated = sorted(long.loc[long["treated"], "unit"].unique())
    perm = M.permutation_twfe(long, "ly", treated, units, 2009, A.DRAWS, A.SEED)
    print(
        f"Randomization inference, {A.DRAWS} random sets of {len(treated)} states (seed {A.SEED}):"
        f" share with |coefficient| >= observed {sig(float((np.abs(perm) >= abs(b) - 1e-12).mean()), 2)},"
        f" 2.5-97.5 percentiles {sig(np.percentile(perm, 2.5))} to {sig(np.percentile(perm, 97.5))}"
    )
    d, names = M.event_dummies(long, 2009, "treated", -10, 10)
    es = M.twfe(d, "ly", names)
    print("Event study (reference 2008, ends binned at -10 and +10), coefficient (SE):")
    print("  " + ", ".join(f"{n} {sig(es.coef[n])} ({sig(es.se[n], 2)})" for n in names))
    pre_names = [n for n in names if -8 <= int(n[1:]) <= -2]
    print(
        f"Mean of the coefficients from -8 to -2: {sig(es.coef[pre_names].mean())};"
        f" from 0 to +2: {sig(es.coef[['e+0', 'e+1', 'e+2']].mean())};"
        f" from +8 to +10: {sig(es.coef[['e+8', 'e+9', 'e+10']].mean())}"
    )


def aggregate_section(design: A.Design, label: str, windows: dict[str, list[int]] | None = None) -> dict[str, M.Fit]:
    fits = {m: design.fit(m) for m in METHODS}
    head(label)
    for m, f in fits.items():
        print(
            f"{m}: effect {sig(f.effect)} log points ({p(f.effect)}%), pre-period RMSPE {sig(f.rmspe(design.pre))},"
            f" post-period RMSPE {sig(f.rmspe(design.post))}"
        )
        if m != "DiD":
            print(f"  weights: {weights(f.weights)}; donors with weight above 0.01: {(f.weights > 0.01).sum()}")
        if f.time_weights is not None:
            tw = f.time_weights[f.time_weights > 0.005]
            print(f"  time weights: {', '.join(f'{y} {sig(v, 2)}' for y, v in tw.items())}")
        if windows:
            print("  by period: " + ", ".join(f"{k} {p(window(f, v))}%" for k, v in windows.items()))
    return fits


def placebo_section(design: A.Design) -> dict[str, pd.DataFrame]:
    out = {}
    print(f"In-space placebos ({len(design.donors)} donors refitted as if treated):")
    for m in METHODS:
        t = M.placebos(design.panel, design.treated, design.pre, design.post, m)
        out[m] = t
        rank_r = int((t["ratio"] >= t.loc[design.treated, "ratio"] - 1e-12).sum())
        rank_e = int((t["effect"].abs() >= abs(t.loc[design.treated, "effect"]) - 1e-12).sum())
        top = t["ratio"].sort_values(ascending=False).head(3)
        print(
            f"  {m}: rank by post/pre RMSPE ratio {rank_r} of {len(t)} (p {sig(rank_r / len(t), 2)}),"
            f" rank by |effect| {rank_e} of {len(t)} (p {sig(rank_e / len(t), 2)}),"
            f" SD of placebo effects {sig(t.drop(design.treated)['effect'].std())} log points;"
            f" highest ratios {', '.join(f'{u} {sig(v)}' for u, v in top.items())}"
        )
    sc = out["SC"]
    fit_ok = sc[sc["pre_rmspe"] <= 2 * sc.loc[design.treated, "pre_rmspe"]]
    rank = int((fit_ok["effect"].abs() >= abs(sc.loc[design.treated, "effect"]) - 1e-12).sum())
    print(
        f"  SC, placebos with pre-period RMSPE at most twice the treated unit's: {len(fit_ok) - 1};"
        f" rank by |effect| {rank} of {len(fit_ok)}"
    )
    return out


def rggi_robustness(fits: dict[str, M.Fit]) -> None:
    d = A.rggi()
    sc = fits["SC"]
    loo = M.leave_one_out(d.panel[d.treated], d.panel[d.donors], d.pre, d.post, sc.weights)
    print("SC leaving out each donor with weight: " + ", ".join(f"{k} {p(v)}%" for k, v in loo.items()))
    print("Backdated start 2006 (pre-period 1990-2005), gap in log points by year:")
    for m in METHODS:
        f = d.fit(m, list(range(1990, 2006)), list(range(2006, 2025)))
        print(f"  {m}: " + ", ".join(f"{y} {sig(f.gap[y])}" for y in range(2005, 2011)))
    f95 = {m: d.fit(m, list(range(1995, 2009))) for m in METHODS}
    print("Pre-period 1995-2008: " + ", ".join(f"{m} {p(f.effect)}%" for m, f in f95.items()))
    keep = [c for c in d.panel.columns if c not in ("OH", "WV")]
    d2 = A.Design("RGGI no OH WV", d.panel[keep], "RGGI", d.pre, d.post)
    print("Without Ohio and West Virginia (neighbours in PJM): " + ", ".join(f"{m} {p(d2.fit(m).effect)}%" for m in METHODS))


def leakage_section() -> None:
    head("United States: generation, retail sales and imports of the RGGI-9")
    for kind, label in (("gen", "Net generation"), ("sales", "Retail sales")):
        d = A.rggi_on(kind)
        print(f"{label}: " + ", ".join(f"{m} {p(d.fit(m).effect)}% (pre RMSPE {sig(d.fit(m).rmspe(d.pre))})" for m in METHODS))
    gen, sales = A.us_series("gen")[D.RGGI_ALWAYS].sum(axis=1), A.us_series("sales")[D.RGGI_ALWAYS].sum(axis=1)
    share = (sales - gen) / sales
    print(
        "Net imports as a share of retail sales (sales minus generation, losses ignored): "
        + ", ".join(f"{y} {sig(100 * share[y])}%" for y in (1990, 2000, 2005, 2008, 2012, 2016, 2020, 2024))
    )
    print(
        f"RGGI-9 generation, TWh: 2008 {sig(gen[2008])}, 2016 {sig(gen[2016])}, 2024 {sig(gen[2024])};"
        f" retail sales: 2008 {sig(sales[2008])}, 2016 {sig(sales[2016])}, 2024 {sig(sales[2024])}"
    )
    mix = D.us_mix()
    rg = mix[mix["state"].isin(D.RGGI_ALWAYS)].groupby("year")
    coal = rg.apply(lambda g: (g["coal_share"] * g["gen"]).sum() / g["gen"].sum(), include_groups=False)
    gas = rg.apply(lambda g: (g["gas_share"] * g["gen"]).sum() / g["gen"].sum(), include_groups=False)
    print(
        "RGGI-9 coal share of generation: "
        + ", ".join(f"{y} {sig(100 * coal[y])}%" for y in (2005, 2008, 2012, 2016, 2024))
        + "; gas share: "
        + ", ".join(f"{y} {sig(100 * gas[y])}%" for y in (2005, 2008, 2012, 2016, 2024))
    )


def new_jersey_section() -> None:
    head("New Jersey: in RGGI 2009-2011, out 2012-2019, back from 2020 (same donors, pre-period 1990-2008)")
    d = A.new_jersey()
    w = A.us_wide()["NJ"]
    print(f"NJ power-sector CO2, Mt: {at(w, (2008, 2011, 2016, 2019, 2024))}")
    spans = {
        "in 2009-2011": list(range(2009, 2012)),
        "out 2012-2019": list(range(2012, 2020)),
        "back 2020-2024": list(range(2020, 2025)),
    }
    for m in METHODS:
        f = d.fit(m)
        print(f"  {m}: " + ", ".join(f"{k} {p(window(f, v))}%" for k, v in spans.items()) + f"; pre RMSPE {sig(f.rmspe(d.pre))}")


def uk_robustness(fits: dict[str, M.Fit]) -> None:
    d = A.uk()
    sc = fits["SC"]
    loo = M.leave_one_out(d.panel[d.treated], d.panel[d.donors], d.pre, d.post, sc.weights)
    print("SC leaving out each donor with weight: " + ", ".join(f"{k} {p(v)}%" for k, v in loo.items()))
    for start in (1990, 1995, 2005):
        ds = A.uk_from(start)
        print(f"Pre-period {start}-2012 ({len(ds.donors)} donors): " + ", ".join(f"{m} {p(ds.fit(m).effect)}%" for m in METHODS))
    keep = [c for c in d.panel.columns if c not in ("MT", "CY")]
    d2 = A.Design("UK no islands", d.panel[keep], "UK", d.pre, d.post)
    print("Without Malta and Cyprus: " + ", ".join(f"{m} {p(d2.fit(m).effect)}%" for m in METHODS))
    life = A.uk_lifecycle()
    print("Ember lifecycle emissions as the outcome: " + ", ".join(f"{m} {p(life.fit(m).effect)}%" for m in METHODS))
    f = d.fit("SC", list(range(2000, 2010)), list(range(2010, 2025)))
    print(
        "SC backdated to 2010 (pre-period 2000-2009), gap by year: "
        + ", ".join(f"{y} {sig(f.gap[y])}" for y in range(2008, 2016))
    )
    print("SC gap by year (main design): " + ", ".join(f"{y} {sig(sc.gap[y])}" for y in range(2010, 2025)))
    for m in METHODS:
        fl = d.fit(m, post=A.UK_POST + A.UK_LATER)
        print(
            f"  {m}: 2013-2017 {p(window(fl, list(range(2013, 2018))))}%, 2018-2020 {p(window(fl, [2018, 2019, 2020]))}%,"
            f" 2021-2024 (UK ETS) {p(window(fl, A.UK_LATER))}%"
        )


def uk_mechanism(fits: dict[str, M.Fit]) -> None:
    head("UK: coal share, imports and demand")
    mix = D.ember_mix()
    coal = mix.pivot(index="year", columns="geo", values="coal_share")
    synth_coal = A.weighted(coal, fits["SC"].weights)
    print(
        "Coal share of generation, UK vs the SC weights applied to the donors: "
        + ", ".join(
            f"{y} {sig(100 * coal.loc[y, 'UK'])}% vs {sig(100 * synth_coal[y])}%" for y in (2005, 2012, 2014, 2016, 2018, 2020)
        )
    )
    uk = mix[mix["geo"] == "UK"].set_index("year")
    print(
        "UK net imports, TWh: "
        + ", ".join(f"{y} {sig(uk.loc[y, 'net_imports'])}" for y in (2008, 2012, 2014, 2016, 2018, 2020, 2024))
    )
    print(
        "UK demand, TWh: "
        + ", ".join(f"{y} {sig(uk.loc[y, 'demand'])}" for y in (2008, 2012, 2016, 2020, 2024))
        + "; generation, TWh: "
        + ", ".join(f"{y} {sig(uk.loc[y, 'gen'])}" for y in (2008, 2012, 2016, 2020, 2024))
    )


def exposure_section() -> None:
    head("EU ETS: exposure design (donors only, 2005-2024, dose = lifecycle carbon intensity 2015-2017, reference 2017)")
    long, intensity = A.exposure_panel()
    print(
        f"Countries {long['unit'].nunique()}; intensity, kg CO2e per kWh: min {sig(intensity.min())} ({intensity.idxmin()}),"
        f" median {sig(intensity.median())}, max {sig(intensity.max())} ({intensity.idxmax()})"
    )
    r = A.exposure_event(long)
    print(
        "Coefficient on intensity x year (SE): "
        + ", ".join(f"{n[1:]} {sig(r.coef[n])} ({sig(r.se[n], 2)})" for n in r.coef.index)
    )
    pre = [n for n in r.coef.index if int(n[1:]) <= 2012]
    post = [n for n in r.coef.index if 2019 <= int(n[1:]) <= 2021]
    print(f"Mean coefficient 2005-2012: {sig(r.coef[pre].mean())}; 2019-2021: {sig(r.coef[post].mean())}")
    d = long[long["year"].between(2013, 2021)].copy()
    d["post"] = d["dose"] * (d["year"] >= 2019)
    rr = M.twfe(d, "ly", ["post"])
    print(f"2019-2021 against 2013-2018: {sig(rr.coef['post'])} log points per kg/kWh (SE {sig(rr.se['post'])})")


def main() -> None:
    describe_data()
    twfe_section()
    rf = aggregate_section(
        A.rggi(),
        "United States: the RGGI-9 aggregate against the donor states, three weightings (post-period 2009-2024)",
        {
            "2009-2011": list(range(2009, 2012)),
            "2012-2014": list(range(2012, 2015)),
            "2015-2017": list(range(2015, 2018)),
            "2018-2020": list(range(2018, 2021)),
            "2021-2024": list(range(2021, 2025)),
        },
    )
    placebo_section(A.rggi())
    rggi_robustness(rf)
    leakage_section()
    new_jersey_section()
    uf = aggregate_section(
        A.uk(), "UK Carbon Price Support: the UK against EU and EEA donors, three weightings (post-period 2013-2020)"
    )
    placebo_section(A.uk())
    uk_robustness(uf)
    uk_mechanism(uf)
    exposure_section()


if __name__ == "__main__":
    main()
