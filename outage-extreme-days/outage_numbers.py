"""Every number in the article, in order: the tails of daily outage time in US states, the IEEE 1366 major-event-day
rule against them, what the rule removes in utility reports, what European exceptional events remove, the tails of
annual interruption time on both sides, and the sizes of national outage events.

    python outage_numbers.py > output.txt

Run ``python fetch.py`` first. Results for the figures go to results/results.pkl.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import prep
from extremes import fit_gpd, hill, ieee_threshold, lognormal_exceedance, major_event_days, mean_excess
from fetch import fetch_all

HERE = Path(__file__).resolve().parent
WINDOW = ("2021", "2025")  # five years with nearly complete county coverage, as one IEEE 1366 history window
EARLY = ("2015", "2019")
TAIL_QUANTILE = 0.95  # threshold of the generalised Pareto fits to daily SAIDI
EVENT_FLOOR = 100_000  # customers out in the whole of EAGLE-I for a national event
EVENT_GAP_HOURS = 24.0
EVENT_THRESHOLDS = (250_000, 500_000, 1_000_000)
RATIO_QUANTILE = 0.8  # threshold of the generalised Pareto fits to annual SAIDI over its own median
TAIL_QUANTILES = (0.90, 0.95, 0.975)  # sensitivity of the state shape parameters to the threshold
STATE_CASES = ("California", "Florida", "Louisiana", "Maine", "New York", "Texas")
WORKED = (("Maine", 2023), ("Florida", 2024))  # the rule as a utility applies it, step by step
LOGNORMAL_SIMS = 500  # simulated log-normal five-year samples per state, to see what xi a log-normal gives
SIM_SEED = 1366
CEER_6 = ("ceer/c16-eqs-72-03_ceer-6thbr_annexes.pdf", "TABLE A.9", "TABLE A.1")
CEER_7 = ("ceer/7th-Benchmarking-Report-2022.pdf", "TABLE A 2:", "TABLE A 3:")
LINE = "=" * 100


def pct(x: float, d: int = 1) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:.{d}f}%"


def head(title: str) -> None:
    print(f"\n{LINE}\n{title}\n{LINE}")


def standardised_logs(saidi: pd.DataFrame) -> np.ndarray:
    out = []
    for st in saidi.columns:
        x = saidi[st]
        lx = np.log(x[x > 0])
        out.append(((lx - lx.mean()) / lx.std(ddof=1)).to_numpy())
    return np.concatenate(out)


def in_sample(saidi: pd.DataFrame, years: int) -> pd.DataFrame:
    rows = []
    for st in saidi.columns:
        x = saidi[st]
        th = ieee_threshold(x.to_numpy())
        over = x > th.value
        rows.append(
            {
                "state": st,
                "threshold": th.value,
                "alpha": th.alpha,
                "beta": th.beta,
                "med_per_year": over.sum() / years,
                "share_minutes": x[over].sum() / x.sum(),
                "annual": x.sum() / years,
            }
        )
    return pd.DataFrame(rows).set_index("state")


def gpd_by_state(saidi: pd.DataFrame) -> pd.DataFrame:
    return gpd_by_state_q(saidi, TAIL_QUANTILE)


def gpd_by_state_q(saidi: pd.DataFrame, quantile: float) -> pd.DataFrame:
    rows = []
    for st in saidi.columns:
        x = saidi[st].to_numpy()
        f = fit_gpd(x, float(np.quantile(x, quantile)))
        rows.append({"state": st, "xi": f.xi, "se": f.xi_se, "sigma": f.sigma, "u": f.threshold, "n": f.exceedances})
    return pd.DataFrame(rows).set_index("state")


def main() -> int:
    paths = fetch_all()
    customers = prep.state_customers(paths["eaglei/eaglei_MCC.csv"])
    saidi, peak = prep.eaglei_daily(paths["derived/eaglei_state_hour"], customers)
    eia = prep.eia861([p for k, p in paths.items() if k.startswith("eia/")])
    ceer6 = prep.ceer_saidi(paths[CEER_6[0]], CEER_6[1], CEER_6[2])
    ceer7 = prep.ceer_saidi(paths[CEER_7[0]], CEER_7[1], CEER_7[2])
    events = prep.national_events(paths["derived/eaglei_national"], EVENT_GAP_HOURS, EVENT_FLOOR)
    counties = pd.read_parquet(paths["derived/eaglei_counties"])
    results: dict = {}

    print("Extreme value theory of power outages and the IEEE 1366 major-event-day rule: US and Europe")
    print(LINE)
    print(
        f"EAGLE-I: {saidi.shape[1]} states (50 and DC), {len(saidi)} local days {saidi.index[0].date()} to"
        f" {saidi.index[-1].date()}, {customers.sum() / 1e6:.1f} million modelled customers (2022)"
    )
    cov = counties[counties.state.isin(prep.STATE_TZ)].groupby("year").counties.sum()
    print("  counties with any record: " + ", ".join(f"{y} {c}" for y, c in cov.items()))
    print(f"EIA-861 (IEEE standard): {len(eia)} utility-years, {eia.year.min()}-{eia.year.max()}")
    for name, c in (("6th (2016)", ceer6), ("7th (2022)", ceer7)):
        both = c.dropna(subset=["saidi_all", "saidi_ex"])
        print(
            f"CEER {name}: {c.country.nunique()} countries, {c.year.min()}-{c.year.max()}, {c.saidi_all.notna().sum()}"
            f" country-years with all events, {len(both)} with both series"
        )

    # ------------------------------------------------------------------ daily outage time in US states
    head("Daily outage time (SAIDI, minutes per customer) in US states, EAGLE-I")
    w = saidi.loc[WINDOW[0] : WINDOW[1]]
    ann = w.groupby(w.index.year).sum()
    print(f"  window {WINDOW[0]}-{WINDOW[1]}: median state annual SAIDI " + ", ".join(
        f"{y} {v:.0f}" for y, v in ann.median(axis=1).items()))  # fmt: skip
    nat = (saidi * customers).sum(axis=1) / customers.sum()
    nat_ann = nat.groupby(nat.index.year).sum()
    print("  customer-weighted national SAIDI by year: " + ", ".join(f"{y} {v:.0f}" for y, v in nat_ann.items()))
    zero = (w == 0).mean()
    print(f"  days with no record: median state {pct(zero.median())}, at most {pct(zero.max())} ({zero.idxmax()})")
    q = w.quantile([0.5, 0.9, 0.99]).T
    print(
        f"  daily SAIDI across states: median of medians {q[0.5].median():.2f} min, of 90th percentiles"
        f" {q[0.9].median():.2f}, of 99th percentiles {q[0.99].median():.2f}, of maxima {w.max().median():.1f}"
    )
    top = w.stack().sort_values(ascending=False).head(8)
    print("  largest state-days: " + "; ".join(f"{s} {d.date()} {v:.0f} min" for (d, s), v in top.items()))
    n_top = int(round(0.01 * len(w)))
    top_share = w.apply(lambda c: c.nlargest(n_top).sum() / c.sum())
    print(
        f"  largest 1% of days ({n_top} of {len(w)}): share of the window's minutes, median state"
        f" {pct(top_share.median())}, range {pct(top_share.min())} to {pct(top_share.max())}"
    )

    head("Is daily SAIDI log-normal? Standardised log daily SAIDI, all states pooled, 2021-2025")
    z = standardised_logs(w)
    print(
        f"  {len(z)} state-days with outage time, skewness {stats.skew(z):.2f}, excess kurtosis {stats.kurtosis(z):.2f}"
    )
    exceed = {}
    for k in (2.0, 2.5, 3.0, 4.0):
        obs, ln = float((z > k).mean()), float(stats.norm.sf(k))
        exceed[k] = (obs, ln)
        print(f"  above alpha + {k} beta: observed {pct(obs, 2)}, log-normal {pct(ln, 3)}, ratio {obs / ln:.1f}")
    ln = lognormal_exceedance()
    print(f"  log-normal share above 2.5 beta: {pct(ln, 3)}, {ln * 365:.2f} days a year")
    results["z"] = z
    results["exceed"] = exceed

    head("The 2.5-beta rule inside one five-year window (the threshold and the days from the same years)")
    ins = in_sample(w, 5)
    print(
        f"  {WINDOW[0]}-{WINDOW[1]}: days above the threshold per year, median state {ins.med_per_year.median():.1f}"
        f" (range {ins.med_per_year.min():.1f} to {ins.med_per_year.max():.1f}), states above 2.3:"
        f" {int((ins.med_per_year > 2.3).sum())} of {len(ins)}"
    )
    print(
        f"  share of the window's outage minutes on those days: median {pct(ins.share_minutes.median())}, range"
        f" {pct(ins.share_minutes.min())} to {pct(ins.share_minutes.max())}"
    )
    early = in_sample(saidi.loc[EARLY[0] : EARLY[1]], 5)
    print(
        f"  {EARLY[0]}-{EARLY[1]}: median state {early.med_per_year.median():.1f} days a year, share of minutes"
        f" {pct(early.share_minutes.median())}"
    )
    for s_ in STATE_CASES:
        r = ins.loc[s_]
        print(
            f"    {s_:12s} threshold {r.threshold:5.2f} min, {r.med_per_year:4.1f} days a year,"
            f" {pct(r.share_minutes)} of minutes"
        )
    results["in_sample"] = ins

    head("The rule as utilities apply it: each year's threshold from the five years before (2020-2025)")
    rows = []
    for st in saidi.columns:
        m = major_event_days(saidi[st])
        for y, g in m.groupby(m.index.year):
            share = g.value[g.med].sum() / g.value.sum()
            rows.append(
                {"state": st, "year": y, "meds": int(g.med.sum()), "share": share, "threshold": g.threshold.iloc[0]}
            )
    trail = pd.DataFrame(rows)
    by_year = trail.groupby("year").agg(meds=("meds", "median"), share=("share", "median"))
    for y, r in by_year.iterrows():
        print(f"  {y}: median state {r.meds:.0f} major event days, {pct(r.share)} of the year's minutes")
    th = trail.pivot(index="year", columns="state", values="threshold")
    med_th = th.median(axis=1)
    print(
        f"  median state threshold {med_th.iloc[0]:.2f} min in {th.index[0]}, {med_th.iloc[-1]:.2f} in {th.index[-1]}"
    )
    for s_, y in WORKED:
        x = saidi[s_]
        past = x[(x.index.year >= y - 5) & (x.index.year < y)]
        t = ieee_threshold(past.to_numpy())
        cur = x[x.index.year == y]
        over = cur > t.value
        print(
            f"  worked example, {s_} {y}: {t.days} days with outage time in {y - 5}-{y - 1} of {len(past)}, alpha"
            f" {t.alpha:.2f}, beta {t.beta:.2f}, threshold exp({t.alpha:.2f} + 2.5 x {t.beta:.2f}) = {t.value:.2f} min;"
            f" {int(over.sum())} major event days in {y}, {pct(cur[over].sum() / cur.sum())} of {cur.sum():.0f} min,"
            f" largest day {cur.idxmax().date()} {cur.max():.0f} min"
        )
    results["trail"] = trail

    head(f"Generalised Pareto tails of daily SAIDI by state, {WINDOW[0]}-{WINDOW[1]}, threshold at the 95th percentile")
    g = gpd_by_state(w)
    print(
        f"  shape xi: median {g.xi.median():.2f}, interquartile {g.xi.quantile(0.25):.2f} to {g.xi.quantile(0.75):.2f},"
        f" range {g.xi.min():.2f} ({g.xi.idxmin()}) to {g.xi.max():.2f} ({g.xi.idxmax()})"
    )
    print(
        f"  xi above 0 in {int((g.xi > 0).sum())} of {len(g)} states, 95% interval above 0 in"
        f" {int((g.xi - 1.96 * g.se > 0).sum())}, xi above 1 (no finite mean) in {int((g.xi > 1).sum())}"
    )
    print(f"  exceedances per state {int(g.n.median())}, median threshold {g.u.median():.2f} min")
    for st in ("Florida", "Texas", "California", "New York", "Louisiana", "Ohio"):
        print(f"    {st:12s} xi {g.xi[st]:.2f} (se {g.se[st]:.2f})")
    g_early = gpd_by_state(saidi.loc[EARLY[0] : EARLY[1]])
    print(
        f"  {EARLY[0]}-{EARLY[1]}: median xi {g_early.xi.median():.2f}, above 0 in {int((g_early.xi > 0).sum())} states"
    )
    for q_ in TAIL_QUANTILES:
        gq = g if q_ == TAIL_QUANTILE else gpd_by_state_q(w, q_)
        print(
            f"  threshold at the {100 * q_:g}th percentile: {int(gq.n.median())} exceedances per state, median xi"
            f" {gq.xi.median():.2f}, above 0 in {int((gq.xi > 0).sum())}, above 1 in {int((gq.xi > 1).sum())}"
        )
    rng = np.random.default_rng(SIM_SEED)
    for q_ in (TAIL_QUANTILE, TAIL_QUANTILES[-1]):
        obs = g if q_ == TAIL_QUANTILE else gpd_by_state_q(w, q_)
        sim_med, sim_hi, beyond = [], [], 0
        for s_ in w.columns:
            x = w[s_].to_numpy()
            lx = np.log(x[x > 0])
            draws = np.exp(rng.normal(lx.mean(), lx.std(ddof=1), (LOGNORMAL_SIMS, len(lx))))
            xi = np.array([fit_gpd(d, float(np.quantile(d, q_))).xi for d in draws])
            sim_med.append(np.median(xi))
            sim_hi.append(np.quantile(xi, 0.95))
            beyond += int(obs.xi[s_] > np.quantile(xi, 0.95))
        if q_ == TAIL_QUANTILE:
            results["lognormal_xi"] = pd.DataFrame({"median": sim_med, "q95": sim_hi}, index=w.columns)
        print(
            f"  log-normal with each state's alpha and beta, {LOGNORMAL_SIMS} simulated samples per state, threshold at"
            f" the {100 * q_:g}th percentile: simulated xi median {np.median(sim_med):.2f} (states from"
            f" {min(sim_med):.2f} to {max(sim_med):.2f}), simulated 95th percentile {np.median(sim_hi):.2f};"
            f" observed xi above the simulated 95th percentile in {beyond} of {len(w.columns)} states"
        )
    results["gpd_states"] = g

    head("The same with outages shorter than three hours cut to their sustained level (opened series)")
    opened, _ = prep.eaglei_daily(paths["derived/eaglei_state_hour"], customers, opened=True)
    wo = opened.loc[WINDOW[0] : WINDOW[1]]
    print(f"  {pct(1 - wo.sum().sum() / w.sum().sum())} of the window's customer-minutes removed by the opening")
    io_ = in_sample(wo, 5)
    print(
        f"  days above the threshold per year: median state {io_.med_per_year.median():.1f}, states above 2.3:"
        f" {int((io_.med_per_year > 2.3).sum())}; share of minutes on those days {pct(io_.share_minutes.median())}"
    )
    go = gpd_by_state(wo)
    print(
        f"  generalised Pareto xi: median {go.xi.median():.2f}, above 0 in {int((go.xi > 0).sum())} states, interval"
        f" above 0 in {int((go.xi - 1.96 * go.se > 0).sum())}, above 1 in {int((go.xi > 1).sum())}"
    )
    zo = standardised_logs(wo)
    print(f"  above alpha + 2.5 beta: {pct(float((zo > 2.5).mean()), 2)} of state-days")

    # ------------------------------------------------------------------ what the rule removes in utility reports
    head("What major event days remove in utility reports, EIA-861 (IEEE 1366 standard)")
    eia["w_all"] = eia.saidi_all * eia.customers
    eia["w_ex"] = eia.saidi_ex * eia.customers
    yr = eia.groupby("year")[["w_all", "w_ex", "customers"]].sum()
    yr["all"], yr["ex"] = yr.w_all / yr.customers, yr.w_ex / yr.customers
    yr["share"] = 1 - yr.ex / yr["all"]
    for y, r in yr.iterrows():
        print(
            f"  {y}: {r.customers / 1e6:5.1f} million customers, SAIDI {r['all']:5.0f} min with major event days,"
            f" {r.ex:4.0f} without, {pct(r.share)} on major event days"
        )
    print(
        f"  without major event days: {yr.ex.min():.0f} to {yr.ex.max():.0f} min; with them: {yr['all'].min():.0f} to"
        f" {yr['all'].max():.0f}; pooled share on major event days {pct(1 - yr.w_ex.sum() / yr.w_all.sum())}"
    )
    eia["share"] = 1 - eia.saidi_ex / eia.saidi_all
    print(
        f"  utility-years: median share {pct(eia.share.median())}, none removed {pct((eia.share == 0).mean())},"
        f" more than half removed {pct((eia.share > 0.5).mean())}"
    )
    none = eia.share == 0
    print(
        f"  median customers of a utility-year: none removed {eia.customers[none].median():,.0f}, some removed"
        f" {eia.customers[~none].median():,.0f}"
    )
    results["eia_years"] = yr

    st = eia.groupby(["state", "year"])[["w_all", "w_ex", "customers"]].sum().reset_index()
    st["all"], st["ex"] = st.w_all / st.customers, st.w_ex / st.customers
    st["share"] = 1 - st.ex / st["all"]
    st = st[st.state.isin(prep.STATE_ABBR)]
    print(
        f"  state-years ({len(st)}): median share {pct(st.share.median())}, pooled"
        f" {pct(1 - st.w_ex.sum() / st.w_all.sum())}"
    )
    st_med = st.groupby("state").share.median()
    lo, hi = st_med.idxmin(), st_med.idxmax()
    print(f"  by state, median over the years: from {pct(st_med[lo])} ({lo}) to {pct(st_med[hi])} ({hi})")
    print(
        f"  states with a median share below 20%: {int((st_med < 0.2).sum())} of {len(st_med)}, above 50%:"
        f" {int((st_med > 0.5).sum())}"
    )

    # ------------------------------------------------------------------ Europe
    head("What exceptional events remove in Europe, CEER national unplanned SAIDI")
    eu = {}
    for name, c in (("6th report (2016), 2002-2014", ceer6), ("7th report (2022), 2010-2018", ceer7)):
        b = c.dropna(subset=["saidi_all", "saidi_ex"]).copy()
        b = b[b.saidi_all > 0]
        b["share"] = (1 - b.saidi_ex / b.saidi_all).clip(lower=0)
        eu[name] = b
        print(
            f"  {name}: {len(b)} country-years in {b.country.nunique()} countries; share removed: median"
            f" {pct(b.share.median())}, pooled {pct(1 - b.saidi_ex.sum() / b.saidi_all.sum())}, none"
            f" {pct((b.share < 0.005).mean())}, more than half {pct((b.share > 0.5).mean())}"
        )
    b6 = eu["6th report (2016), 2002-2014"]
    by_c = b6.groupby("country").share.median().sort_values()
    print("  6th report, median share removed by country: " + ", ".join(f"{k} {pct(v)}" for k, v in by_c.items()))
    big = b6.sort_values("share", ascending=False).head(6)
    print("  largest shares: " + "; ".join(f"{r.country} {r.year} {pct(r.share)} ({r.saidi_ex:.0f} of"
                                            f" {r.saidi_all:.0f} min kept)" for r in big.itertuples()))  # fmt: skip
    results["eu_share"] = by_c
    results["us_share_states"] = st_med

    # ------------------------------------------------------------------ annual tails, both sides
    head("Annual interruption time against its own median: US states (EIA-861, all events) and European countries")
    st["ratio"] = st["all"] / st.groupby("state")["all"].transform("median")
    sides = {"US states, EIA-861 2013-2025": st[["state", "year", "all", "ratio"]].rename(columns={"state": "unit"})}
    for name, c in (("Europe, CEER 6th report 2002-2014", ceer6), ("Europe, CEER 7th report 2010-2018", ceer7)):
        d = c.dropna(subset=["saidi_all"]).copy()
        d["ratio"] = d.saidi_all / d.groupby("country").saidi_all.transform("median")
        sides[name] = d[["country", "year", "saidi_all", "ratio"]].rename(
            columns={"country": "unit", "saidi_all": "all"}
        )
    tails = {}
    for name, d in sides.items():
        x = d.ratio.to_numpy()
        f = fit_gpd(x, float(np.quantile(x, RATIO_QUANTILE)))
        tails[name] = {"ratio": x, "fit": f}
        print(
            f"  {name}: {len(x)} unit-years, 90th percentile {np.quantile(x, 0.9):.2f} times the median, 99th"
            f" {np.quantile(x, 0.99):.2f}, above 2 times {pct((x > 2).mean())}, above 5 times {pct((x > 5).mean())},"
            f" largest {x.max():.1f}; GPD xi {f.xi:.2f} (se {f.xi_se:.2f}, {f.exceedances} exceedances)"
        )
        worst = d.sort_values("ratio", ascending=False).head(4)
        print(
            "    largest: "
            + "; ".join(f"{r.unit} {r.year} {r.all:.0f} min ({r.ratio:.1f} times)" for r in worst.itertuples())
        )
    us_x = tails["US states, EIA-861 2013-2025"]["ratio"]
    for name in ("Europe, CEER 6th report 2002-2014", "Europe, CEER 7th report 2010-2018"):
        eu_x = tails[name]["ratio"]
        parts = []
        for k in (2, 5):
            table = [[int((us_x > k).sum()), int((us_x <= k).sum())], [int((eu_x > k).sum()), int((eu_x <= k).sum())]]
            parts.append(f"above {k} times p = {stats.fisher_exact(table).pvalue:.4f}")
        print(f"  US states against {name[8:]}, Fisher exact test: " + ", ".join(parts))
    results["annual_tails"] = tails

    # ------------------------------------------------------------------ national events
    head(f"National outage events, EAGLE-I: more than {EVENT_FLOOR:,} customers out for three hours")
    print(f"  events separated by less than {EVENT_GAP_HOURS:.0f} hours are merged")
    ev = events.copy()
    ev["year"] = ev.peak_time.dt.year
    nat15 = pd.read_parquet(paths["derived/eaglei_national"])
    nat15 = nat15[pd.to_datetime(nat15.t) >= prep.FIRST_DAY]
    nat15 = nat15.assign(gap=nat15.out - nat15.out_open, day=pd.to_datetime(nat15.t).dt.date)
    spikes = nat15.loc[nat15.groupby("day").gap.idxmax()].sort_values("gap", ascending=False).head(3)
    print(
        "  largest spikes cut by the opening (customers out as recorded, sustained for three hours): "
        + "; ".join(
            f"{pd.Timestamp(r.t):%Y-%m-%d %H:%M} UTC {r.out:,.0f}, {r.out_open:,.0f}" for r in spikes.itertuples()
        )
    )
    print(f"  {len(ev)} events, {len(ev) / 11:.1f} a year; peaks: median {ev.peak.median():,.0f}, 90th percentile"
          f" {ev.peak.quantile(0.9):,.0f}, largest {ev.peak.max():,.0f}")  # fmt: skip
    for r in ev.sort_values("peak", ascending=False).head(10).itertuples():
        cm = r.customer_minutes / 1e9
        print(f"    {r.peak_time:%Y-%m-%d} peak {r.peak:>11,.0f} (as recorded {r.peak_raw:>11,.0f}), {cm:5.1f} billion"
              " customer-minutes above the floor")  # fmt: skip
    fits = {}
    for u in EVENT_THRESHOLDS:
        f = fit_gpd(ev.peak.to_numpy(), u)
        fits[u] = f
        print(f"  GPD above {u:,}: {f.exceedances} events, xi {f.xi:.2f} (se {f.xi_se:.2f}), sigma {f.sigma:,.0f}")
    f = fits[500_000]
    per_year = len(ev) / 11
    for t in (5, 10, 25):
        print(f"  {t}-year event peak (GPD above 500,000): {f.return_level(per_year, t):,.0f} customers")
    print(
        "  Hill tail index of event peaks: "
        + ", ".join(f"k={k} {hill(ev.peak.to_numpy(), k):.2f}" for k in (20, 40, 80))
    )
    results["events"] = ev
    results["event_fits"] = fits
    results["mean_excess"] = (np.linspace(1e5, 3e6, 60), mean_excess(ev.peak.to_numpy(), np.linspace(1e5, 3e6, 60)))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.to_pickle(results, out / "results.pkl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
