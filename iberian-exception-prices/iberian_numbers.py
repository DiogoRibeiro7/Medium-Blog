"""Every number of the article, printed in order. The committed output.txt is this script's output.

    python fetch.py && python iberian_numbers.py > output.txt

Effects are average gaps between Spain and its counterfactual, in log points, shown as percentage changes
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


def ym(m: pd.Timestamp) -> str:
    return m.strftime("%Y-%m")


def span(window: list[pd.Timestamp]) -> str:
    return f"{ym(window[0])} to {ym(window[-1])}"


def weights(w: pd.Series, k: int = 6) -> str:
    top = w[w > 0.005].sort_values(ascending=False).head(k)
    return ", ".join(f"{i} {sig(v, 2)}" for i, v in top.items())


def effects(d: A.Design, windows: dict[str, list[pd.Timestamp]] | None = None) -> str:
    windows = windows or {"binding": A.BINDING, "slack": A.SLACK}
    parts = []
    for name, win in windows.items():
        parts.append(f"{name} " + ", ".join(f"{m} {p(d.fit(m, win).effect)}%" for m in METHODS))
    return "; ".join(parts)


def describe_data() -> None:
    head("Data")
    pr = D.prices()
    print(f"Ember monthly day-ahead prices: {ym(pr.index.min())} to {ym(pr.index.max())}, {pr.shape[1]} countries")
    dp = D.daily_prices()
    print(f"Ember daily day-ahead prices: {dp.index.min():%Y-%m-%d} to {dp.index.max():%Y-%m-%d}")
    g = D.generation()
    print(f"Ember monthly generation: {ym(g['month'].min())} to {ym(g['month'].max())}, {g['area'].nunique()} countries")
    donors = A.donors()
    print(f"Donors: {len(donors)} ({', '.join(donors)})")
    print("Left out of the pool: " + ", ".join(f"{k} ({v})" for k, v in A.LEFT_OUT.items()))
    lu = (pr["Germany"] - pr["Luxembourg"]).loc[A.months(A.START, A.END)].abs().max()
    print(f"Largest monthly difference between the Luxembourg and Germany prices, 2019-2023: {sig(lu)} EUR/MWh")
    pt = (pr["Spain"] - pr["Portugal"]).loc[A.months(A.START, A.END)]
    print(
        f"Spain minus Portugal, monthly, 2019-2023: mean {sig(pt.mean())} EUR/MWh, largest absolute {sig(pt.abs().max())} EUR/MWh"
    )
    early = A.donors(start=pd.Timestamp("2015-01-01"))
    missing = ", ".join(sorted(set(donors) - set(early)))
    print(f"Donors with complete prices from 2015: {len(early)}; missing before 2019: {missing}")
    print(f"Pre-period {span(A.PRE)} ({len(A.PRE)} months), transition {ym(A.TRANSITION)}, post-period {span(A.POST)}")
    print(f"Binding period {span(A.BINDING)} ({len(A.BINDING)} months), slack period {span(A.SLACK)} ({len(A.SLACK)} months)")


def prices_section() -> None:
    head("Prices")
    pr = D.prices()
    es = pr["Spain"]
    print(
        "Spain, EUR/MWh: "
        + ", ".join(f"{ym(pd.Timestamp(m))} {sig(es[pd.Timestamp(m)])}" for m in ("2019-01-01", "2021-01-01", "2021-12-01"))
        + f"; mean {ym(A.PRE[0])} to {ym(A.PRE[-1])} {sig(es[A.PRE].mean())}"
    )
    print(f"Spain, mean of 2019: {sig(es.loc['2019'].mean())}, of 2022-01 to 2022-05: {sig(es.loc['2022-01':'2022-05'].mean())}")
    window = pr.loc[A.months(A.START, A.END)]
    for c in ("Spain", "France", "Germany", "Italy"):
        print(
            f"{c}, mean EUR/MWh: binding period {sig(pr.loc[A.BINDING, c].mean())},"
            f" slack period {sig(pr.loc[A.SLACK, c].mean())}, peak month {ym(window[c].idxmax())} {sig(window[c].max())}"
        )
    pool = A.donors()
    print(
        f"Donors' unweighted mean, EUR/MWh: binding {sig(pr.loc[A.BINDING, pool].mean(axis=1).mean())},"
        f" slack {sig(pr.loc[A.SLACK, pool].mean(axis=1).mean())}"
    )
    rank = pr.loc[A.BINDING, [*pool, "Spain", "Portugal", "France"]].mean().rank()
    print(f"Spain's rank among {len(rank)} countries by mean price in the binding period (1 = cheapest): {int(rank['Spain'])}")


def cnmc_section() -> None:
    head("CNMC: the mechanism's cost and the components of the final price in Spain (all consumers)")
    c = D.cnmc_components()
    print(f"Months read: {ym(c.index.min())} to {ym(c.index.max())} ({len(c)})")
    print("Adjustment cost, EUR/MWh: " + ", ".join(f"{ym(m)} {sig(v)}" for m, v in c["adjustment"].loc["2022-06":].items()))
    binding = [m for m, v in c["adjustment"].items() if m > A.TRANSITION and v > 1.0]
    print(f"Months after June 2022 with an adjustment cost above 1 EUR/MWh: {span(binding)} ({len(binding)} months)")
    assert binding == A.BINDING, "the binding period in analysis.py no longer matches the CNMC files"
    b = c.loc[A.BINDING]
    e = b["energy_mwh"]
    print(
        f"Binding period, energy-weighted, EUR/MWh: day-ahead component {sig((b['day_ahead'] * e).sum() / e.sum())},"
        f" adjustment {sig((b['adjustment'] * e).sum() / e.sum())}, total final price {sig((b['total'] * e).sum() / e.sum())}"
    )
    share = (b["adjustment"] * e).sum() / ((b["day_ahead"] + b["adjustment"]) * e).sum()
    print(f"Adjustment as a share of day-ahead plus adjustment, binding period: {sig(100 * share)}%")
    print(f"Peak adjustment month: {ym(c['adjustment'].idxmax())} {sig(c['adjustment'].max())} EUR/MWh")
    ember = D.prices()["Spain"].loc[c.index]
    diff = ember - c["day_ahead"]
    print(
        f"Ember monthly price minus the CNMC day-ahead component, 2022-2023: mean {sig(diff.mean())}, largest absolute"
        f" {sig(diff.abs().max())} EUR/MWh; correlation {sig(float(np.corrcoef(ember, c['day_ahead'])[0, 1]), 4)}"
    )
    ne = D.non_exempt_monthly()
    print(
        "Non-exempt energy, simple mean of the hourly cost, EUR/MWh (hours, days): "
        + ", ".join(f"{ym(m)} {sig(c)} ({int(h)}, {int(n)})" for m, c, h, n in ne[["cost", "hours", "days"]].itertuples())
    )
    h = D.non_exempt_cost()
    first, last = h["day"].min(), h["day"].max()
    print(f"Hourly file coverage: {first:%Y-%m-%d} to {last:%Y-%m-%d}, {h['day'].nunique()} days, {len(h)} hours")
    full = pd.date_range(h["day"].min(), h["day"].max(), freq="D")
    missing = full.difference(pd.DatetimeIndex(h["day"].unique()))
    print(f"Days without hourly values: {len(missing)} ({', '.join(f'{d:%Y-%m-%d}' for d in missing)})")
    both = ne["cost"].loc[A.BINDING]
    ratio = both / c["adjustment"].loc[A.BINDING]
    print(f"Non-exempt cost over all-consumer cost, binding months: {', '.join(sig(v, 2) for v in ratio)}")


def main_fits() -> dict[str, M.Fit]:
    head("Spain against the donors: three weightings, log monthly day-ahead price")
    d = A.spain()
    fits = {}
    for m in METHODS:
        f = d.fit(m)
        fits[m] = f
        print(
            f"{m}: pre-period RMSPE {sig(f.rmspe(d.pre))}; effect post {p(f.effect)}%, binding {p(d.fit(m, A.BINDING).effect)}%,"
            f" slack {p(d.fit(m, A.SLACK).effect)}%; weights: {weights(f.weights)};"
            f" donors with weight above 0.01: {int((f.weights > 0.01).sum())}"
        )
    sd = fits["SDID"].time_weights
    print(f"SDID time weights above 0.05: {', '.join(f'{ym(m)} {sig(v, 2)}' for m, v in sd[sd > 0.05].items())}")
    sc = fits["SC"]
    print("SC gap by month, %: " + ", ".join(f"{ym(m)} {p(sc.gap[m])}" for m in [A.TRANSITION, *A.POST]))
    pre_gap = sc.gap[d.pre]
    print(
        f"SC gap in the pre-period, %: smallest {p(pre_gap.min())} ({ym(pre_gap.idxmin())}),"
        f" largest {p(pre_gap.max())} ({ym(pre_gap.idxmax())}), months beyond +-20%: {int((pre_gap.abs() > np.log(1.2)).sum())}"
    )
    synth = np.exp(sc.synthetic)
    actual = np.exp(sc.treated)
    for name, win in (("binding", A.BINDING), ("slack", A.SLACK)):
        print(
            f"SC {name} period, EUR/MWh: Spain {sig(actual[win].mean())}, synthetic Spain {sig(synth[win].mean())},"
            f" difference {sig((actual[win] - synth[win]).mean())}"
        )
    june = A.TRANSITION
    print(f"SC June 2022 (transition): Spain {sig(actual[june])}, synthetic {sig(synth[june])}, gap {p(sc.gap[june])}%")
    return fits


def placebo_section() -> None:
    head("In-space placebos: each donor in turn treated, the others as its pool (SC)")
    d = A.spain()
    t = M.placebos(d.panel, A.TREATED, d.pre, A.POST, "SC")
    gaps = pd.DataFrame({u: t.loc[u, "gap"] for u in t.index})
    lowest = gaps.loc[A.BINDING].idxmin(axis=1)
    print(
        f"Binding months in which Spain's gap is the most negative of the {len(t)} units: {int((lowest == A.TREATED).sum())}"
        f" of {len(A.BINDING)}; other months: " + ", ".join(f"{ym(m)} ({u})" for m, u in lowest.items() if u != A.TREATED)
    )
    pre = t["pre_rmspe"]
    print(
        f"Pre-period RMSPE: Spain {sig(pre[A.TREATED])}, donors from {sig(pre.drop(index=A.TREATED).min())} to"
        f" {sig(pre.drop(index=A.TREATED).max())} ({pre.drop(index=A.TREATED).idxmax()}); donors above five times Spain's:"
        f" {', '.join(pre[pre > 5 * pre[A.TREATED]].index)}"
    )
    for name, win in A.WINDOWS.items():
        t = M.placebos(d.panel, A.TREATED, d.pre, win, "SC")
        others = t.drop(index=A.TREATED)["effect"]
        print(
            f"{name} ({span(win)}), {len(t)} units: Spain effect {p(t.loc[A.TREATED, 'effect'])}%, rank by RMSPE ratio"
            f" {int(t['ratio'].rank(ascending=False)[A.TREATED])}, p (ratio) {sig(M.placebo_p(t, A.TREATED))},"
            f" p (|effect|) {sig(M.placebo_p(t, A.TREATED, 'effect', absolute=True))};"
            f" donors' placebo effects from {p(others.min())}% ({others.idxmin()}) to {p(others.max())}% ({others.idxmax()})"
        )


def robustness(fits: dict[str, M.Fit]) -> None:
    head("Robustness")
    print("France in the pool: " + effects(A.design(include_france=True, name="with France")))
    for start in ("2015-01-01", "2021-01-01"):
        d = A.design(start=pd.Timestamp(start), name=f"from {start[:4]}")
        print(f"Pre-period from {start[:7]} ({len(d.pre)} months, {len(d.donors)} donors): " + effects(d))
    print("Portugal as the treated unit: " + effects(A.design("Portugal")))
    d = A.spain()
    loo = M.leave_one_out(d.panel[A.TREATED], d.panel[d.donors], d.pre, A.BINDING, fits["SC"].weights)
    print("SC binding effect without each weighted donor: " + ", ".join(f"{k} {p(v)}%" for k, v in loo.items()))
    loo_s = M.leave_one_out(d.panel[A.TREATED], d.panel[d.donors], d.pre, A.SLACK, fits["SC"].weights)
    print("SC slack effect without each weighted donor: " + ", ".join(f"{k} {p(v)}%" for k, v in loo_s.items()))
    pre = A.months(A.START, pd.Timestamp("2021-05-01"))
    post = A.months(pd.Timestamp("2021-07-01"), A.PRE_END)
    out = []
    for m in METHODS:
        f = M.ESTIMATORS[m](d.panel[A.TREATED], d.panel[d.donors], pre, post)
        out.append(f"{m} {p(f.effect)}%")
    print(f"In-time placebo, a fake start in June 2021 (pre {span(pre)}, post {span(post)}): " + ", ".join(out))


def all_in_section() -> None:
    head("Day-ahead price plus the mechanism's cost (Spain's outcome only; donors unchanged)")
    d = A.design(outcome=A.all_in("all"), name="all consumers")
    print("All consumers (CNMC components): " + effects(d, A.WINDOWS))
    f = d.fit("SC")
    print("  SC gap by binding month, %: " + ", ".join(f"{ym(m)} {p(f.gap[m])}" for m in A.BINDING))
    actual, synth = np.exp(f.treated[A.BINDING]), np.exp(f.synthetic[A.BINDING])
    print(
        f"  SC binding period, EUR/MWh: Spain with the cost {sig(actual.mean())}, synthetic Spain {sig(synth.mean())},"
        f" difference {sig((actual - synth).mean())}"
    )
    d = A.design(outcome=A.all_in("non_exempt"), name="non-exempt")
    print("Non-exempt energy (hourly cost, binding period only): " + effects(d, {"binding": A.BINDING}))
    f = d.fit("SC")
    print("  SC gap by binding month, %: " + ", ".join(f"{ym(m)} {p(f.gap[m])}" for m in A.BINDING))


def daily_section(fits: dict[str, M.Fit]) -> None:
    head("Daily check: the gap 14 days before and 16 days after 15 June 2022")
    g = A.daily_gap(fits["SC"].weights)
    j = A.jump(g, A.START_DAY)
    print(f"Change in the daily log gap at 15 June 2022: {sig(j)} log points ({p(j)}%)")
    pj = A.placebo_jumps(g)
    big = pj[pj.abs() >= abs(j)]
    print(
        f"Same change at every day of the pre-period: {len(pj)} days, {len(big)} as large in absolute value"
        f" (share {sig(len(big) / len(pj))}); months of those days: {', '.join(sorted({ym(x) for x in big.index}))}"
    )
    q = pj.quantile([0.01, 0.05, 0.95, 0.99])
    print("Percentiles of the placebo changes: " + ", ".join(f"{100 * k:g}% {sig(v)}" for k, v in q.items()))


def generation_section() -> None:
    head("Generation, trade and demand, binding and slack periods against the same months a year earlier, TWh")
    for name, win in (("binding", A.BINDING), ("slack", A.SLACK)):
        before = A.year_earlier(win)
        print(f"{name} period {span(win)} against {span(before)}:")
        for area in ("Spain", "Portugal", "France"):
            parts = []
            for src in ("Gas", "Hydro", "Wind", "Solar", "Nuclear", "Net imports", "Demand"):
                a, b = A.twh(src, area, before), A.twh(src, area, win)
                if a == 0 and b == 0:
                    continue
                parts.append(f"{src} {sig(a)} -> {sig(b)}")
            print(f"  {area}: " + ", ".join(parts))
        parts = []
        for src in ("Gas", "Hydro", "Wind", "Solar", "Net imports", "Demand"):
            parts.append(f"{src} {sig(A.donor_twh(src, before))} -> {sig(A.donor_twh(src, win))}")
        print("  Donors' total: " + ", ".join(parts))
    for area in ("Spain", "Portugal", "France"):
        gas = D.generation_wide("Gas")[area]
        a, b = gas[A.year_earlier(A.BINDING)].sum(), gas[A.BINDING].sum()
        print(f"{area} gas generation, binding period against a year earlier: {sig(100 * (b / a - 1))}%")
    dg = D.generation_wide("Gas").reindex(columns=A.donors(), fill_value=0.0)
    a, b = dg.loc[A.year_earlier(A.BINDING)].sum().sum(), dg.loc[A.BINDING].sum().sum()
    print(f"Donors' gas generation, same comparison: {sig(100 * (b / a - 1))}%")
    ni = D.generation_wide("Net imports")["Spain"]
    shown = A.months(pd.Timestamp("2022-01-01"), A.END)
    print("Spain's net imports by month, TWh: " + ", ".join(f"{ym(m)} {sig(ni[m])}" for m in shown))


def main() -> None:
    describe_data()
    prices_section()
    cnmc_section()
    fits = main_fits()
    placebo_section()
    robustness(fits)
    all_in_section()
    daily_section(fits)
    generation_section()


if __name__ == "__main__":
    main()
