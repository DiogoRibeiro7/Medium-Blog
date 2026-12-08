"""Every number in the article: forecasts, the battery's money, and the comparisons, for Germany and ERCOT.

    python battery_numbers.py > output.txt

Reads derived/ (built by ``python fetch.py build``), writes the forecasts to results/ for figures.py, and prints
the numbers. Test period: 1 January 2024 to 30 September 2025 (29 September for ERCOT, whose ERA5 hours end at
midnight UTC). Battery: 1 MW, 2 MWh, 85% round trip, one full cycle a day at most, empty at midnight.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from battery import Battery, profit, schedule
from evaluation import bootstrap_capture_diff, concentration, level_and_shape, score
from features import Panel, build
from forecasters import SpoSettings, learned_forecasts, naive, profile, rule_forecasts, tune

HERE = Path(__file__).resolve().parent
START, END = "2024-01-01", "2025-09-30"
MARKETS = {"de": "Germany (DE-LU), EUR/MWh", "tx": "ERCOT (hub average), USD/MWh"}
INFO = {"a": "prices and calendar only", "b": "plus fundamentals"}
INFO_B = {
    "de": "set B: the transmission operators' day-ahead load, wind and solar forecasts (known before the auction)",
    "tx": "set B: ERA5 weather at delivery, a perfect weather forecast (an upper bound, not a feasible forecast)",
}
ORDER = ["naive_d1", "naive_d7", "profile28", "ridge_a", "boosting_a", "spo_a", "ridge_b", "boosting_b", "spo_b"]
LABEL = {
    "naive_d1": "yesterday's prices",
    "naive_d7": "last week's prices",
    "profile28": "28-day hourly profile",
    "ridge_a": "ridge, set A",
    "boosting_a": "boosting, set A",
    "spo_a": "SPO+ on ridge, set A",
    "ridge_b": "ridge, set B",
    "boosting_b": "boosting, set B",
    "spo_b": "SPO+ on ridge, set B",
    "perfect": "perfect foresight",
}
PAIRS = [
    ("spo_a", "ridge_a"),
    ("spo_b", "ridge_b"),
    ("spo_b", "boosting_b"),
    ("boosting_a", "ridge_a"),
    ("boosting_b", "ridge_b"),
    ("ridge_b", "ridge_a"),
    ("ridge_a", "profile28"),
    ("profile28", "naive_d1"),
    ("naive_d1", "naive_d7"),
]
BATTERY = Battery()
SETTINGS = SpoSettings()


def run_market(market: str, panel: Panel) -> dict:
    """Tune on 2023, forecast the test period, save everything figures.py needs."""
    rows = panel.rows(START, END)
    forecasts = rule_forecasts(panel, START, END)
    tuned = {}
    for info in ("a", "b"):
        x = panel.xa if info == "a" else panel.xb
        t = tune(panel, x, BATTERY, SETTINGS)
        tuned[info] = t
        for name, f in learned_forecasts(panel, x, BATTERY, t, SETTINGS, START, END).items():
            forecasts[f"{name}_{info}"] = f
    va = panel.rows("2023-01-01", "2023-12-31")
    year = {"naive_d1": naive(panel, va, 1), "profile28": profile(panel, va)}
    for info in ("a", "b"):
        for name, f in tuned[info].settings_year.items():
            year[f"{name}_{info}"] = f
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"{market}.npz",
        dates=panel.dates[rows].strftime("%Y-%m-%d").to_numpy(dtype=str),
        truth=panel.price[rows],
        dates_2023=panel.dates[va].strftime("%Y-%m-%d").to_numpy(dtype=str),
        truth_2023=panel.price[va],
        **{f"f_{k}": v for k, v in forecasts.items()},
        **{f"y_{k}": v for k, v in year.items()},
    )
    return {"rows": rows, "forecasts": forecasts, "tuned": tuned, "va": va, "year": year}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(market: str, panel: Panel, r: dict) -> None:
    rows, fc, tuned = r["rows"], r["forecasts"], r["tuned"]
    dates, truth = panel.dates[rows], panel.price[rows]
    cur = "EUR" if market == "de" else "USD"
    print(f"\n{'=' * 100}\n{MARKETS[market]}\n{'=' * 100}")
    print(
        f"days with prices: {len(panel.dates)} from {panel.dates[0]:%Y-%m-%d} to {panel.dates[-1]:%Y-%m-%d};"
        f" test days {len(rows)} from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}"
    )
    print(f"features: set A {len(panel.names_a)} per hour; set B {len(panel.names_b)} per hour")
    by_year = {y: panel.price[panel.dates.year == y].mean(axis=0) for y in sorted(set(panel.dates.year))}
    print(
        "hour (starting) of the highest mean price, by year: "
        + ", ".join(f"{y} {int(m.argmax()):02d}:00" for y, m in by_year.items())
    )
    print(INFO_B[market])
    yrs = dates.year
    for y in sorted(set(yrs)):
        p = truth[yrs == y]
        spread = p.max(axis=1) - p.min(axis=1)
        print(
            f"  {y}: mean price {p.mean():.2f}, median daily max-min spread {np.median(spread):.2f},"
            f" negative hours {(p < 0).sum()}, hours above 1000 {(p > 1000).sum()}"
        )

    print("\n-- settings chosen on 2023 (models fitted on 2019 to 2022)")
    for info in ("a", "b"):
        t = tuned[info]
        print(f"  set {info.upper()} ({INFO[info]})")
        print("    ridge penalty by MAE: " + ", ".join(f"{a:g}: {m:.2f}" for a, m in t.ridge_mae.items()))
        print(f"    chosen penalty {t.alpha:g}")
        print("    boosting iterations by MAE: " + ", ".join(f"{k}: {m:.2f}" for k, m in t.boost_mae.items()))
        print(f"    chosen iterations {t.iters}")
        print("    SPO+ capture on 2023 by pass (0 = the ridge): " + " ".join(f"{c:.3f}" for c in t.spo_curve))
        print(f"    chosen passes {t.epochs}")

    va, year = r["va"], r["year"]
    tv = panel.price[va]
    best_v = profit(tv, schedule(tv, BATTERY))
    print("\n-- 2023, the year the settings were chosen on (not a clean test: shown for the change of regime)")
    for k in ["naive_d1", "profile28", "ridge_a", "boosting_a", "spo_a", "ridge_b", "boosting_b", "spo_b"]:
        s = score(year[k], tv, best_v, BATTERY)
        print(f"  {LABEL[k]:24s} MAE {s.mae:7.2f}   capture {pct(s.capture)}")
    print(f"  perfect foresight 2023: {best_v.sum():,.0f} {cur} per MW")
    gap = profit(tv, schedule(year["naive_d1"], BATTERY)) - profit(tv, schedule(year["ridge_a"], BATTERY))
    worst = np.sort(np.argsort(-gap)[:10])
    dv = panel.dates[va]
    if gap.sum() > 0:
        print(
            f"  yesterday's prices minus ridge A in 2023: {gap.sum():,.0f} {cur} per MW, of which the 10 days with the"
            f" largest gap {pct(gap[worst].sum() / gap.sum())} ({dv[worst[0]]:%Y-%m-%d} to {dv[worst[-1]]:%Y-%m-%d})"
        )
        p_y = profit(tv, schedule(year["naive_d1"], BATTERY))
        p_r = profit(tv, schedule(year["ridge_a"], BATTERY))
        print(
            "    day: perfect, yesterday, ridge A; highest price cleared, in yesterday's prices, in the ridge forecast"
        )
        for i in worst:
            print(
                f"    {dv[i]:%Y-%m-%d}: {best_v[i]:,.0f}, {p_y[i]:,.0f}, {p_r[i]:,.0f};"
                f" {tv[i].max():.0f} at {int(tv[i].argmax()):02d}:00, {year['naive_d1'][i].max():.0f} at"
                f" {int(year['naive_d1'][i].argmax()):02d}:00, {year['ridge_a'][i].max():.0f} at"
                f" {int(year['ridge_a'][i].argmax()):02d}:00"
            )
    else:
        print(f"  ridge A minus yesterday's prices in 2023: {-gap.sum():,.0f} {cur} per MW")

    best = profit(truth, schedule(truth, BATTERY))
    years = len(rows) / 365.25
    print("\n-- perfect foresight, test period")
    print(f"  total {best.sum():,.0f} {cur} per MW, {best.sum() / years:,.0f} per MW-year")
    for y in sorted(set(yrs)):
        m = yrs == y
        print(f"  {y}: {best[m].sum() / (m.sum() / 365.25):,.0f} per MW-year ({m.sum()} days)")
    print(f"  daily profit: median {np.median(best):.1f}, mean {best.mean():.1f}, max {best.max():.1f}")
    conc = concentration(best)
    print("  share earned on the best days: " + ", ".join(f"top {100 * q:g}% {pct(v)}" for q, v in conc.items()))
    top = np.argsort(-best)[:5]
    print("  best days (profit; prices by hour starting):")
    for i in top:
        hi, lo = int(truth[i].argmax()), int(truth[i].argmin())
        print(
            f"    {dates[i]:%Y-%m-%d} {best[i]:,.0f}; highest {truth[i].max():.2f} at {hi:02d}:00,"
            f" lowest {truth[i].min():.2f} at {lo:02d}:00"
        )
    sb = schedule(truth, BATTERY)
    bought, sold = sb[:, 0].sum(axis=1).mean(), sb[:, 1].sum(axis=1).mean()
    print(
        f"  per day on average: bought {bought:.3f} MWh, sold {sold:.3f} MWh;"
        f" days with a negative price {pct((truth.min(axis=1) < 0).mean())}, negative hours {pct((truth < 0).mean())}"
    )
    avg = (sb[:, 1] - sb[:, 0]).mean(axis=0)
    buy, sell = np.argsort(avg)[:3], np.argsort(-avg)[:3]
    print(
        "  hours (starting) with the most buying: "
        + ", ".join(f"{h:02d}:00 {avg[h]:+.2f}" for h in buy)
        + "; most selling: "
        + ", ".join(f"{h:02d}:00 {avg[h]:+.2f}" for h in sell)
    )

    print("\n-- forecasts, test period (capture = profit as a share of perfect foresight)")
    head = f"{'MAE':>7s} {'RMSE':>8s} {'rank r':>7s} {'capture':>8s} {'per MW-year':>12s} {'loss days':>9s}"
    print(f"  {'model':24s} {head}")
    scores = {k: score(fc[k], truth, best, BATTERY) for k in ORDER}
    for k in ORDER:
        s = scores[k]
        print(
            f"  {LABEL[k]:24s} {s.mae:7.2f} {s.rmse:8.2f} {s.rank_corr:7.3f} {pct(s.capture):>8s}"
            f" {s.profit_per_year:12,.0f} {(s.daily_profit < 0).sum():9d}"
        )
    print("  capture by year:")
    for y in sorted(set(yrs)):
        m = yrs == y
        print(f"    {y}: " + ", ".join(f"{k} {pct(scores[k].daily_profit[m].sum() / best[m].sum())}" for k in ORDER))
    mae_rank = sorted(ORDER, key=lambda k: scores[k].mae)
    cap_rank = sorted(ORDER, key=lambda k: -scores[k].capture)
    print("  order by MAE (best first):     " + ", ".join(mae_rank))
    print("  order by capture (best first): " + ", ".join(cap_rank))
    rho = spearmanr([scores[k].mae for k in ORDER], [-scores[k].capture for k in ORDER])[0]
    print(f"  rank correlation between MAE and lost capture across the nine forecasts: {rho:.2f}")
    for a, b in (("spo_a", "ridge_a"), ("spo_b", "ridge_b"), ("ridge_b", "ridge_a")):
        dy = scores[a].profit_per_year - scores[b].profit_per_year
        dm = 100 * (scores[a].mae / scores[b].mae - 1)
        print(f"  {LABEL[a]} minus {LABEL[b]}: {dy:+,.0f} {cur} per MW-year, MAE {dm:+.1f}%")

    print("\n-- differences in capture, points of perfect-foresight profit, 95% interval from 2000 resamples of weeks")
    for a, b in PAIRS:
        d, lo, hi, p = bootstrap_capture_diff(scores[a].daily_profit, scores[b].daily_profit, best, dates)
        print(
            f"  {LABEL[a]:22s} minus {LABEL[b]:22s} {100 * d:+6.2f} [{100 * lo:+6.2f}, {100 * hi:+6.2f}]"
            f"  share of resamples <= 0: {p:.3f}"
        )

    print("\n-- level or shape: capture with the forecast, with its daily mean replaced by the cleared mean,")
    print("   and with the cleared shape moved to the forecast's daily mean")
    for k in ["naive_d1", "profile28", "ridge_a", "ridge_b", "boosting_b", "spo_b"]:
        ls = level_and_shape(fc[k], truth, best, BATTERY)
        print(f"  {LABEL[k]:24s} " + ", ".join(f"{n} {pct(v)}" for n, v in ls.items()))

    print("\n-- does a day's error predict a day's lost money? Spearman correlation across test days")
    top5 = np.argsort(-best)[: int(round(0.05 * len(best)))]
    for k in ORDER:
        s = scores[k]
        regret = best - s.daily_profit
        rho_mae = spearmanr(s.daily_mae, regret)[0]
        share_top = regret[top5].sum() / regret.sum()
        print(
            f"  {LABEL[k]:24s} daily MAE vs lost money {rho_mae:+.2f};"
            f" share of lost money on the 5% best days {pct(share_top)}"
        )

    gain = scores["spo_b"].daily_profit - scores["ridge_b"].daily_profit
    worse = scores["spo_b"].daily_mae > scores["ridge_b"].daily_mae
    i = int(np.argmax(np.where(worse, gain, -np.inf)))
    print("\n-- example day (figure 5): the largest SPO+ gain over the ridge, set B, on a day its error was larger")
    print(f"  {dates[i]:%A %Y-%m-%d}")
    rows_ex = [
        ("cleared", truth[i], sb[i]),
        ("ridge B", fc["ridge_b"][i], scores["ridge_b"].sched[i]),
        ("SPO+ B", fc["spo_b"][i], scores["spo_b"].sched[i]),
    ]
    for name, f, s_ in rows_ex:
        nv = s_[1] - s_[0]
        trades = ", ".join(f"{h:02d}:00 {nv[h]:+.2f}" for h in range(24) if abs(nv[h]) > 0.05)
        print(
            f"  {name:8s} MAE {np.abs(f - truth[i]).mean():6.1f}, earned {profit(truth[i : i + 1], s_[None])[0]:7,.0f};"
            f" net sold by hour: {trades}"
        )
        print("    prices: " + " ".join(f"{v:.0f}" for v in f))

    print("\n-- battery duration (power 1 MW): capture with 1 and 4 MWh (SPO+ was trained for 2 MWh)")
    for e in (1.0, 4.0):
        bat = Battery(energy=e)
        best_e = profit(truth, schedule(truth, bat))
        caps = {k: profit(truth, schedule(fc[k], bat)).sum() / best_e.sum() for k in ORDER}
        print(f"  {e:g} MWh: perfect {best_e.sum() / years:,.0f} per MW-year")
        print("    " + ", ".join(f"{k} {pct(caps[k])}" for k in ORDER))


def main() -> int:
    derived = HERE / "derived"
    print("Battery on the day-ahead market: predict, then optimise. Germany and ERCOT.")
    print(
        f"Battery {BATTERY.power:g} MW, {BATTERY.energy:g} MWh, round trip {BATTERY.round_trip:.0%},"
        f" one cycle a day at most. Test {START} to {END}. Models refitted each quarter."
    )
    print(f"SPO+: Adam, learning rate {SETTINGS.lr}, L2 {SETTINGS.l2}, batches of {SETTINGS.batch} days.")
    summary = {}
    for market in MARKETS:
        panel = build(market, derived)
        r = run_market(market, panel)
        report(market, panel, r)
        summary[market] = {i: {"alpha": t.alpha, "iters": t.iters, "epochs": t.epochs} for i, t in r["tuned"].items()}
    (HERE / "results" / "settings.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
