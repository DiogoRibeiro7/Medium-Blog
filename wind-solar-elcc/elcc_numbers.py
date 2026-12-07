"""Every number in the article: the capacity credit of wind and solar in Great Britain and ERCOT.

    python elcc_numbers.py > output.txt

Reads derived/ (built by ``python fetch.py build``), writes results/ for figures.py, prints the numbers.

The conventional fleet is a set of 0.5 GW units, each available 92% of the time, sized so that each system without
wind and solar meets Great Britain's reliability standard, a loss-of-load expectation (LOLE) of 3 hours a year,
over the common weather years 1980 to 2019. Wind and solar are then added at a range of installed capacities, and
their effective load-carrying capability (ELCC) is the firm capacity that would give the same LOLE.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from markets import NAME, Market, great_britain, texas
from reliability import (
    Fleet,
    elcc,
    eue,
    firm_at,
    lole,
    lolp,
    sequential,
    size_fleet,
    solve_firm,
    year_curves,
)

HERE = Path(__file__).resolve().parent
TARGET = 3.0  # hours a year
SIZE, AVAILABILITY, MTTR = 0.5, 0.92, 50.0
SHARES = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)  # installed capacity / mean annual peak
# Installed capacity today. ERCOT: 41,208 MW of wind and 42,459 MW of utility-scale solar (ERCOT fact sheet, November
# 2026) against the record peak of 91,134 MW (22 July 2026, preliminary, ERCOT Monthly Operational Overview, July 2026),
# applied as shares of the model's mean annual peak. Great Britain: about 33 GW of wind and 21 GW of solar (DESNZ Energy
# Trends, third quarter of 2025, United Kingdom), in GW as they stand.
TODAY = {"tx": (41.208 / 91.134, 42.459 / 91.134), "gb": None}
GB_TODAY_GW = (33.0, 21.0)
BOOT = 1000
SEED = 20261206


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def peak_hours(m: Market, values: np.ndarray, n: int) -> np.ndarray:
    """Indices of the ``n`` largest ``values`` in each weather year."""
    out = []
    for y in np.unique(m.years):
        idx = np.flatnonzero(m.years == y)
        out.append(idx[np.argsort(-values[idx])[:n]])
    return np.concatenate(out)


def describe(m: Market) -> None:
    loc = m.local
    print(f"  weather years {m.years.min()}-{m.years.max()} ({m.n_years}), {len(m.demand)} hours")
    print(f"  demand: mean {m.demand.mean():.2f} GW, mean annual peak {m.peak:.2f} GW, highest {m.demand.max():.2f} GW")
    ann = pd.Series(m.demand).groupby(m.years).idxmax().to_numpy()
    months = pd.Series(loc.month.to_numpy()[ann]).value_counts().sort_index()
    hours = pd.Series(loc.hour.to_numpy()[ann]).value_counts().sort_index()
    print("  month of the annual peak: " + ", ".join(f"{k}: {v}" for k, v in months.items()))
    off = [i for i in ann if loc.month[i] not in (6, 7, 8, 9)]
    if 0 < len(off) <= 10:
        print(
            "  annual peaks outside June to September: "
            + ", ".join(f"{loc[i]:%Y-%m-%d %H:00} ({m.demand[i]:.2f} GW)" for i in off)
        )
    top3 = np.argsort(-m.demand)[:3]
    print("  three highest hours: " + ", ".join(f"{loc[i]:%Y-%m-%d %H:00} ({m.demand[i]:.2f} GW)" for i in top3))
    print("  local hour (starting) of the annual peak: " + ", ".join(f"{k:02d}: {v}" for k, v in hours.items()))
    print(f"  mean capacity factor: wind {m.wind.mean():.3f}, solar {m.solar.mean():.3f}")
    for n in (10, 100):
        i = peak_hours(m, m.demand, n)
        print(
            f"  in the {n} highest-demand hours of each year: wind {m.wind[i].mean():.3f},"
            f" solar {m.solar[i].mean():.3f}"
        )


def today_gw(m: Market) -> tuple[float, float]:
    if m.key == "gb":
        return GB_TODAY_GW
    w, s = TODAY[m.key]
    return w * m.peak, s * m.peak


def risk_table(m: Market, net: np.ndarray, fleet: Fleet, firm: float) -> pd.DataFrame:
    """Share of the LOLE in each local month and hour."""
    p = lolp(net, fleet, firm)
    loc = m.local
    df = pd.DataFrame({"month": loc.month, "hour": loc.hour, "p": p})
    t = df.pivot_table(index="month", columns="hour", values="p", aggfunc="sum", fill_value=0.0)
    return t / t.to_numpy().sum()


def elcc_curve(m: Market, fleet: Fleet, firm: float, cf: np.ndarray) -> list[dict]:
    """Average ELCC at each share of peak, and marginal ELCC of each step on a system re-sized to the target."""
    rows, prev_k = [], 0.0
    for s in SHARES:
        k = s * m.peak
        avg = elcc(m.demand, k * cf, fleet, m.n_years, TARGET) / k
        marg = elcc(m.demand - prev_k * cf, (k - prev_k) * cf, fleet, m.n_years, TARGET) / (k - prev_k)
        rows.append({"share": s, "gw": k, "average": avg, "marginal": marg})
        prev_k = k
    return rows


def per_year_elcc(m: Market, fleet: Fleet, added: np.ndarray, k: float) -> np.ndarray:
    """ELCC (share of nameplate) a planner would find with a single weather year, the standard met in that year."""
    out = []
    for y in np.unique(m.years):
        i = m.years == y
        out.append(elcc(m.demand[i], added[i], fleet, 1, TARGET) / k)
    return np.array(out)


def grid_for(m: Market) -> np.ndarray:
    """Firm capacities at which the per-year LOLE curves are tabulated."""
    return np.linspace(-0.6 * m.peak, 0.4 * m.peak, 2001)


def bootstrap(base: np.ndarray, withr: np.ndarray, grid: np.ndarray, k: float, seed: int) -> dict:
    """ELCC with the standard met in each resample of weather years (whole years, with replacement)."""
    rng = np.random.default_rng(seed)
    ny = base.shape[0]
    point = None
    draws = []
    for b in range(BOOT + 1):
        w = np.ones(ny) if b == 0 else np.bincount(rng.integers(0, ny, ny), minlength=ny).astype(float)
        cb, cw = w @ base / ny, w @ withr / ny
        x = (firm_at(cb, grid, TARGET) - firm_at(cw, grid, TARGET)) / k
        if b == 0:
            point = x
        else:
            draws.append(x)
    d = np.array(draws)
    return {
        "point": point,
        "lo": float(np.percentile(d, 2.5)),
        "hi": float(np.percentile(d, 97.5)),
        "sd": float(d.std()),
    }


def subsample_spread(
    base: np.ndarray, withr: np.ndarray, grid: np.ndarray, k: float, sizes: tuple[int, ...], seed: int
) -> dict:
    """Spread of the ELCC estimate when only ``n`` weather years (drawn without replacement) are available."""
    rng = np.random.default_rng(seed)
    ny = base.shape[0]
    out = {}
    for n in sizes:
        vals, picks = [], []
        for _ in range(500):
            pick = rng.choice(ny, n, replace=False)
            cb, cw = base[pick].mean(axis=0), withr[pick].mean(axis=0)
            vals.append((firm_at(cb, grid, TARGET) - firm_at(cw, grid, TARGET)) / k)
            picks.append(pick)
        v = np.array(vals)
        low = v <= np.percentile(v, 10)
        counts = np.bincount(np.concatenate([p for p, lo in zip(picks, low, strict=True) if lo]), minlength=ny)
        two = np.argsort(-counts)[:2]
        both = np.mean([np.isin(two, p).any() for p, lo in zip(picks, low, strict=True) if lo])
        out[n] = {
            "p5": float(np.percentile(v, 5)),
            "p50": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "low_years": [int(i) for i in two],
            "low_share": float(both),
        }
    return out


def market_report(m: Market, results: dict) -> None:
    key = m.key
    print(f"\n{'=' * 100}\n{NAME[key]}\n{'=' * 100}")
    describe(m)
    fleet, firm = size_fleet(m.demand, m.n_years, TARGET, SIZE, AVAILABILITY)
    print(
        f"\n-- conventional fleet sized to LOLE {TARGET:g} h/yr without wind or solar: {fleet.units} units"
        f" of {SIZE:g} GW"
        f" ({fleet.capacity:.1f} GW) available {AVAILABILITY:.0%}, plus {firm:.3f} GW firm;"
        f" expected available {fleet.capacity * AVAILABILITY + firm:.2f} GW,"
        f" {(fleet.capacity * AVAILABILITY + firm) / m.peak - 1:+.1%} over the mean annual peak"
    )
    print(
        f"  check: LOLE {lole(m.demand, fleet, firm, m.n_years):.3f} h/yr,"
        f" EUE {eue(m.demand, fleet, firm, m.n_years):.3f} GWh/yr"
    )
    curves = {}
    for tech, cf in (("wind", m.wind), ("solar", m.solar)):
        curves[tech] = elcc_curve(m, fleet, firm, cf)
        print(f"\n-- {tech}: ELCC as a share of installed capacity (installed as a share of the mean annual peak)")
        for r in curves[tech]:
            print(
                f"  {pct(r['share']):>6s} ({r['gw']:6.2f} GW): average {pct(r['average']):>6s},"
                f" marginal step {pct(r['marginal']):>6s}"
            )
    kw, ks = today_gw(m)
    print(
        f"\n-- today's fleets: wind {kw:.2f} GW ({pct(kw / m.peak)} of the peak),"
        f" solar {ks:.2f} GW ({pct(ks / m.peak)})"
    )
    both = kw * m.wind + ks * m.solar
    e_w = elcc(m.demand, kw * m.wind, fleet, m.n_years, TARGET)
    e_s = elcc(m.demand, ks * m.solar, fleet, m.n_years, TARGET)
    e_b = elcc(m.demand, both, fleet, m.n_years, TARGET)
    print(f"  wind alone: ELCC {e_w:.2f} GW ({pct(e_w / kw)}); solar alone: {e_s:.2f} GW ({pct(e_s / ks)})")
    print(
        f"  together: {e_b:.2f} GW ({pct(e_b / (kw + ks))} of the {kw + ks:.2f} GW), against {e_w + e_s:.2f} GW for the"
        f" two apart: {e_b - (e_w + e_s):+.2f} GW"
    )
    net_today = m.demand - both
    f_today = solve_firm(net_today, fleet, m.n_years, TARGET)
    step = 0.01 * m.peak
    mw = elcc(net_today, step * m.wind, fleet, m.n_years, TARGET) / step
    ms = elcc(net_today, step * m.solar, fleet, m.n_years, TARGET) / step
    print(
        f"  on that system re-sized to {TARGET:g} h/yr (conventional {f_today - firm:+.2f} GW), the next"
        f" {step:.2f} GW: wind {pct(mw)}, solar {pct(ms)}"
    )

    print("\n-- when the risk falls: share of the LOLE by season and local time")
    for label, net, f in (
        ("without wind and solar", m.demand, firm),
        ("with today's fleets, re-sized", net_today, f_today),
    ):
        t = risk_table(m, net, fleet, f)
        by_month = t.sum(axis=1)
        by_hour = t.sum(axis=0)
        winter = by_month.reindex([12, 1, 2], fill_value=0).sum()
        summer = by_month.reindex([6, 7, 8, 9], fill_value=0).sum()
        top = by_hour.sort_values(ascending=False).head(4)
        print(
            f"  {label}: Dec-Feb {pct(winter)}, Jun-Sep {pct(summer)}; top hours "
            + ", ".join(f"{h:02d}:00 {pct(v)}" for h, v in top.items())
        )
        results[f"{key}_risk_{'base' if f is firm else 'today'}"] = t
        by_year = pd.Series(lolp(net, fleet, f)).groupby(m.years).sum()
        top = by_year.sort_values(ascending=False).head(5)
        print(
            f"    by weather year: {int((by_year >= 1).sum())} of {m.n_years} years with 1 h or more,"
            f" {int((by_year < 0.1).sum())} under 0.1 h; the five worst "
            + ", ".join(f"{y} {v:.1f} h" for y, v in top.items())
            + f", {pct(top.sum() / by_year.sum())} of all"
        )
        results[f"{key}_lole_by_year_{'base' if f is firm else 'today'}"] = by_year

    print("\n-- the weather years: ELCC of today's fleets with the standard met in a single year")
    yrs = np.unique(m.years)
    grid = grid_for(m)
    base_curves = year_curves(m.demand, m.year_index, fleet, grid)
    for tech, add, k in (("wind", kw * m.wind, kw), ("solar", ks * m.solar, ks)):
        py = per_year_elcc(m, fleet, add, k)
        lo, hi = int(np.argmin(py)), int(np.argmax(py))
        print(
            f"  {tech}: median {pct(np.median(py))}, range {pct(py[lo])} ({yrs[lo]}) to {pct(py[hi])} ({yrs[hi]}),"
            f" interquartile {pct(np.percentile(py, 25))} to {pct(np.percentile(py, 75))}"
        )
        results[f"{key}_peryear_{tech}"] = pd.Series(py, index=yrs)
        with_curves = year_curves(m.demand - add, m.year_index, fleet, grid)
        bs = bootstrap(base_curves, with_curves, grid, k, SEED)
        print(
            f"    all {m.n_years} years: {pct(bs['point'])}, 95% interval from {BOOT} resamples of years"
            f" {pct(bs['lo'])} to {pct(bs['hi'])}"
        )
        results[f"{key}_boot_{tech}"] = bs
        sp = subsample_spread(base_curves, with_curves, grid, k, (1, 3, 5, 10, 20), SEED + 1)
        print(
            "    with only n years (500 draws, 5th-95th percentile): "
            + "; ".join(f"n={n}: {pct(v['p5'])}-{pct(v['p95'])}" for n, v in sp.items())
        )
        lo3 = sp[3]
        print(
            "    the lowest tenth of the draws of 3 years: "
            + f"{pct(lo3['low_share'])} include {yrs[lo3['low_years'][0]]} or {yrs[lo3['low_years'][1]]}"
        )
        results[f"{key}_subsample_{tech}"] = sp

    print(
        f"\n-- sequential Monte Carlo: units fail and are repaired (mean repair {MTTR:g} h), 50 passes over the years"
    )
    for label, net, f in (
        ("without wind and solar", m.demand, firm),
        ("with today's fleets, re-sized", net_today, f_today),
    ):
        ev = sequential(net, fleet, f, MTTR, 50, SEED, m.n_years)
        d = ev.durations
        print(
            f"  {label}: LOLE {ev.lole:.2f} h/yr, {ev.lolf:.3f} events/yr, mean event {d.mean():.2f} h,"
            f" longest {d.max()} h, events of 12 h or more {pct((d >= 12).mean())},"
            f" EUE {ev.eue:.3f} GWh/yr, mean worst-hour shortfall {ev.peaks.mean():.2f} GW"
        )
        results[f"{key}_events_{'base' if f is firm else 'today'}"] = d

    print("\n-- capacity factor shortcuts against the ELCC of the first 1% of peak")
    first = (
        {r["share"]: r["average"] for r in curves["wind"]}[0.01],
        {r["share"]: r["average"] for r in curves["solar"]}[0.01],
    )
    net_peak = peak_hours(m, m.demand - kw * m.wind - ks * m.solar, 100)
    dem_peak = peak_hours(m, m.demand, 100)
    print(
        f"  wind: ELCC {pct(first[0])}; mean CF {pct(m.wind.mean())}; CF in the 100 highest-demand hours"
        f" {pct(m.wind[dem_peak].mean())}; in the 100 highest net-load hours with today's fleets"
        f" {pct(m.wind[net_peak].mean())}"
    )
    print(
        f"  solar: ELCC {pct(first[1])}; mean CF {pct(m.solar.mean())}; CF in the 100 highest-demand hours"
        f" {pct(m.solar[dem_peak].mean())}; in the 100 highest net-load hours with today's fleets"
        f" {pct(m.solar[net_peak].mean())}"
    )
    results[f"{key}_shortcuts"] = {
        tech: {
            "elcc_first": first[j],
            "elcc_today": (e_w / kw, e_s / ks)[j],
            "marginal_today": (mw, ms)[j],
            "cf_mean": float(cf.mean()),
            "cf_demand_peak": float(cf[dem_peak].mean()),
            "cf_net_peak": float(cf[net_peak].mean()),
        }
        for j, (tech, cf) in enumerate((("wind", m.wind), ("solar", m.solar)))
    }

    print("\n-- sensitivity: average ELCC of today's fleets under other assumptions")
    for label, size, avail, target in (
        ("units of 0.25 GW", 0.25, AVAILABILITY, TARGET),
        ("units of 1 GW", 1.0, AVAILABILITY, TARGET),
        ("availability 88%", SIZE, 0.88, TARGET),
        ("availability 95%", SIZE, 0.95, TARGET),
        ("target 0.5 h/yr", SIZE, AVAILABILITY, 0.5),
        ("target 10 h/yr", SIZE, AVAILABILITY, 10.0),
    ):
        fl, _ = size_fleet(m.demand, m.n_years, target, size, avail)
        ew = elcc(m.demand, kw * m.wind, fl, m.n_years, target) / kw
        es = elcc(m.demand, ks * m.solar, fl, m.n_years, target) / ks
        print(f"  {label:18s} wind {pct(ew)}, solar {pct(es)}")
    results[f"{key}_curves"] = curves
    results[f"{key}_fleets"] = {
        "peak": m.peak,
        "wind_gw": kw,
        "solar_gw": ks,
        "wind": e_w / kw,
        "solar": e_s / ks,
        "both": e_b / (kw + ks),
    }


def main() -> int:
    derived = HERE / "derived"
    log: list[str] = []
    gb = great_britain(derived, log)
    tx_all, model, check = texas(derived, log)
    tx = tx_all.between(1980, 2019)
    print(
        "Capacity credit of wind and solar by Monte Carlo reliability: Great Britain and ERCOT, weather years 1980-2019"
    )
    print(
        f"Conventional fleet: units of {SIZE:g} GW available {AVAILABILITY:.0%}, sized to LOLE {TARGET:g} h/yr;"
        f" sequential Monte Carlo with mean repair {MTTR:g} h."
    )
    print("\n".join(log))
    build_log = derived / "build_log.txt"
    if build_log.exists():
        for line in build_log.read_text().splitlines():
            if line.startswith(("ERCOT wind:", "ERCOT solar:")) and "plants" in line:
                print(line)
    print("\n-- ERCOT demand model: each year predicted by a fit on the other years, at its own mean level")
    for r in check.itertuples():
        print(
            f"  {r.year}: {r.hours} h, MAPE {pct(r.mape)}, peak observed {r.peak_observed:.2f} GW, predicted peak"
            f" {r.peak_predicted:.2f} GW, predicted at the observed peak hour {r.pred_at_observed_peak:.2f} GW"
        )
    print(f"  pooled MAPE {pct(np.average(check.mape, weights=check.hours))}; level used: {2024}")
    print(
        "  the multiplicative version (log demand, one percentage level per year), same test: pooled MAPE"
        f" {pct(np.average(check.mape_multiplicative, weights=check.hours))}; predicted peak minus observed: "
        + ", ".join(
            f"{r.year} {r.peak_predicted_multiplicative - r.peak_observed:+.2f} GW"
            for r in check.itertuples()
            if r.year >= 2022
        )
    )
    results: dict = {}
    for m in (gb, tx):
        market_report(m, results)

    last = int(tx_all.years.max())
    print(f"\n{'=' * 100}\nERCOT with the weather of 2020-{last} added (1980-{last}), today's fleets\n{'=' * 100}")
    fleet, firm = size_fleet(tx_all.demand, tx_all.n_years, TARGET, SIZE, AVAILABILITY)
    kw, ks = today_gw(tx_all)
    for tech, add, k in (("wind", kw * tx_all.wind, kw), ("solar", ks * tx_all.solar, ks)):
        print(f"  {tech}: ELCC {pct(elcc(tx_all.demand, add, fleet, tx_all.n_years, TARGET) / k)}")
    p = lolp(tx_all.demand, fleet, firm)
    by_year = pd.Series(p).groupby(tx_all.years).sum()
    top = by_year.sort_values(ascending=False).head(5)
    results["tx_lole_by_year"] = by_year
    print("  years with the most LOLE (hours): " + ", ".join(f"{y} {v:.1f}" for y, v in top.items()))
    print(f"  share of all LOLE in those five years: {pct(top.sum() / by_year.sum())}")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.to_pickle(results, out / "results.pkl")
    (out / "today.json").write_text(json.dumps({k: v for k, v in results.items() if k.endswith("_fleets")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
