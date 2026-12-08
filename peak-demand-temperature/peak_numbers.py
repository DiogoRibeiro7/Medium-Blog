"""Every number in the article, in order: the samples, the segmented fits of daily peak load on temperature, the
quantile fits, the response hour by hour, the change between 2016-2020 and 2021-2025 and a test on 2024-2025.

    python peak_numbers.py > output.txt

Run ``python fetch.py`` first. Results for the figures go to results/results.pkl.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import prep
from fetch import fetch_all
from models import block_indices, fit_fixed, fit_segmented, hinges, newey_west, quantile_fit

HERE = Path(__file__).resolve().parent
LINE = "=" * 100
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
BOOT_QUANTILES = (0.5, 0.9)
BOOT = 199  # moving-block bootstrap replications
BLOCK = 28  # days in a bootstrap block
HAC_LAGS = 14
MIN_HOURS = 22  # a day is kept if load and temperature cover at least this many hours
SEED = 2016
SPLIT = (2020, 2021)  # first and second half of the decade
TRAIN_END = 2023  # out-of-sample test: fit to 2016-2023, predict 2024-2025
FIXED_BASE = 18.0  # the conventional degree-day base temperature, degrees C
# ERCOT ordered rotating outages during Winter Storm Uri: demand on these days is what could be served, not what was
# asked for, so they are left out of the fits.
LOAD_SHED = {"ERCOT": (pd.Timestamp("2021-02-15"), pd.Timestamp("2021-02-18"))}


def rng_for(*key: int) -> np.random.Generator:
    """One generator per system and section, so results do not depend on the order in which they are computed."""
    return np.random.default_rng([SEED, *key])


def pct(x: float, d: int = 1) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:.{d}f}%"


def head(title: str) -> None:
    print(f"\n{LINE}\n{title}\n{LINE}")


def design(d: pd.DataFrame, daylight: bool = True) -> np.ndarray:
    """Calendar controls: intercept, day of week, holidays, the Christmas week, the 2020 lockdown, years, day length."""
    cols = [np.ones(len(d))]
    cols += [(d.dow == k).to_numpy(float) for k in range(1, 7)]
    cols += [
        d.holiday.to_numpy(float),
        d.christmas.to_numpy(float),
        d.lockdown.to_numpy(float),
    ]
    years = sorted(d.year.unique())
    cols += [(d.year == y).to_numpy(float) for y in years[1:]]
    if daylight:
        cols.append(d.day_length.to_numpy(float))
    X = np.column_stack(cols)
    keep = X.std(axis=0) > 0
    keep[0] = True
    return X[:, keep]


def at_or_below(y: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Days at or below a fitted quantile. The linear programme passes exactly through some training days, whose
    residuals are zero up to rounding that differs between machines, so a millionth of the peak counts as zero."""
    return y <= fit + 1e-6 * np.abs(y)


def qfit(X: np.ndarray, y: np.ndarray, t: np.ndarray, tau_h: float, tau_c: float, q: float) -> np.ndarray:
    """Quantile regression at given breakpoints, solved exactly as a linear programme."""
    return quantile_fit(np.column_stack([X, hinges(t, tau_h, tau_c)]), y, q)


def quantile_intervals(args: tuple) -> dict:
    """Block-bootstrap intervals of the quantile slopes of one system (run in a separate process)."""
    k, X, y, t, tau_h, tau_c = args
    out = {}
    for j, q in enumerate(BOOT_QUANTILES):
        rng = rng_for(k, 2, j)
        bs = []
        for _ in range(BOOT // 2):
            i = block_indices(len(y), BLOCK, rng)
            bs.append(qfit(X[i], y[i], t[i], tau_h, tau_c, q)[-2:])
        out[q] = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return out


def main() -> int:
    paths = fetch_all()
    places = prep.geonames(paths["geonames/cities15000-2026-12-07.zip"])
    weights = prep.cell_weights(places)
    temp, cells = prep.temperature(paths, weights)
    load, flagged = prep.hourly_load(paths)
    day = prep.daily(load, temp, weights)
    results: dict = {"weights": weights}

    print("Segmented and quantile regression of daily peak electricity demand on temperature")
    print(LINE)
    head("Samples")
    for system in prep.SYSTEMS:
        s = load[system]
        s = s[(s.index >= "2016-01-01") & (s.index < "2026-01-01")]
        print(
            f"  {system:8s} hourly load: {s.notna().sum()} hours with data, {s.isna().sum()} missing, of which"
            f" {flagged[system]} set aside as one-hour spikes or dips"
        )
    print("  cells and population weights (GeoNames places of 15,000 or more, nearest cell, within 300 km):")
    for system in prep.SYSTEMS:
        w = weights[weights.system == system]
        print(
            f"    {system:8s} "
            + ", ".join(f"{r.city} {pct(r.weight, 0)}" for r in w.itertuples())
            + f" ({w.population.sum() / 1e6:.1f} million people in {w.places.sum()} places)"
        )

    d = day[(day.hours >= MIN_HOURS) & day.t_mean.notna()].copy()
    for system, (a, b) in LOAD_SHED.items():
        shed = (d.system == system) & (d.date >= a) & (d.date <= b)
        print(f"  {system}: {int(shed.sum())} days of ordered load shedding left out, {a.date()} to {b.date()}")
        d = d[~shed]
    head("Daily peak load and temperature, 2016-2025")
    for system in prep.SYSTEMS:
        g = d[d.system == system]
        top = g.loc[g.peak.idxmax()]
        print(
            f"  {system:8s} {len(g)} days kept of {int((day.system == system).sum())}; median peak"
            f" {g.peak.median() / 1e3:.1f} GW, largest {top.peak / 1e3:.1f} GW on {top.date.date()} at"
            f" {top.t_mean:.1f} C; temperature {g.t_mean.min():.1f} to {g.t_mean.max():.1f} C,"
            f" mean {g.t_mean.mean():.1f}"
        )
    results["daily"] = d

    head("Segmented least squares: breakpoints and slopes (controls: weekday, holidays, years, day length)")
    seg = {}
    for k, system in enumerate(prep.SYSTEMS):
        g = d[d.system == system].reset_index(drop=True)
        X, y, t = design(g), g.peak.to_numpy(), g.t_mean.to_numpy()
        f = fit_segmented(X, y, t)
        Z = np.column_stack([X, hinges(t, f.tau_h, f.tau_c)])
        r = y - Z @ f.coef
        se = np.sqrt(np.diag(newey_west(Z, r, HAC_LAGS)))[-2:]
        boots = []
        rng = rng_for(k, 1)
        for _ in range(BOOT):
            i = block_indices(len(y), BLOCK, rng)
            b = fit_segmented(X[i], y[i], t[i])
            boots.append((b.tau_h, b.tau_c, b.b_h, b.b_c))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        med = float(np.median(y))
        r2 = 1 - (r @ r) / np.sum((y - y.mean()) ** 2)
        seg[system] = {
            "fit": f,
            "se": se,
            "lo": lo,
            "hi": hi,
            "median_peak": med,
            "r2": r2,
        }
        print(
            f"  {system:8s} heating below {f.tau_h:.1f} C ({lo[0]:.1f} to {hi[0]:.1f}), cooling above {f.tau_c:.1f} C"
            f" ({lo[1]:.1f} to {hi[1]:.1f})"
        )
        print(
            f"           heating {f.b_h:,.0f} MW per C (HAC se {se[0]:,.0f}, bootstrap {lo[2]:,.0f} to {hi[2]:,.0f}),"
            f" {pct(f.b_h / med, 2)} of the median peak; cooling {f.b_c:,.0f} MW per C (se {se[1]:,.0f}, bootstrap"
            f" {lo[3]:,.0f} to {hi[3]:,.0f}), {pct(f.b_c / med, 2)}; R2 {r2:.3f}"
        )
        cold, hot = (t < f.tau_h).mean(), (t > f.tau_c).mean()
        print(f"           days below the heating breakpoint {pct(cold)}, above the cooling breakpoint {pct(hot)}")
        nd = fit_segmented(design(g, daylight=False), y, t)
        print(
            f"           without the day-length control: breakpoints {nd.tau_h:.1f} and {nd.tau_c:.1f} C, heating"
            f" {nd.b_h:,.0f}, cooling {nd.b_c:,.0f} MW per C"
        )
        fb = fit_fixed(X, y, t, FIXED_BASE, FIXED_BASE)
        print(
            f"           with both breakpoints fixed at {FIXED_BASE:.0f} C: heating {fb.b_h:,.0f}, cooling"
            f" {fb.b_c:,.0f} MW per C, sum of squares {fb.loss / f.loss:.3f} times the fitted model's"
        )
    results["segmented"] = seg

    head("Quantile regression at the least-squares breakpoints: slopes by quantile of the daily peak")
    quant = {}
    jobs = []
    for k, system in enumerate(prep.SYSTEMS):
        g = d[d.system == system].reset_index(drop=True)
        f = seg[system]["fit"]
        jobs.append((k, design(g), g.peak.to_numpy(), g.t_mean.to_numpy(), f.tau_h, f.tau_c))
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        intervals = list(ex.map(quantile_intervals, jobs))
    for k, system in enumerate(prep.SYSTEMS):
        _, X, y, t, tau_h, tau_c = jobs[k]
        rows, full = {}, {}
        for q in QUANTILES:
            b = qfit(X, y, t, tau_h, tau_c, q)
            rows[q] = (b[-2], b[-1])
            full[q] = b
        ci = intervals[k]
        quant[system] = {"slopes": rows, "ci": ci, "fit90": full[0.9]}
        print(
            f"  {system:8s} heating MW per C: "
            + ", ".join(f"q{q:g} {rows[q][0]:,.0f}" for q in QUANTILES)
            + f"; ratio q0.9/q0.5 {rows[0.9][0] / rows[0.5][0]:.2f}"
        )
        print(
            "           cooling MW per C: "
            + ", ".join(f"q{q:g} {rows[q][1]:,.0f}" for q in QUANTILES)
            + f"; ratio q0.9/q0.5 {rows[0.9][1] / rows[0.5][1]:.2f}"
        )
        print(
            f"           95% block-bootstrap intervals: heating q0.5 {ci[0.5][0][0]:,.0f} to {ci[0.5][1][0]:,.0f},"
            f" q0.9 {ci[0.9][0][0]:,.0f} to {ci[0.9][1][0]:,.0f}; cooling q0.5 {ci[0.5][0][1]:,.0f} to"
            f" {ci[0.5][1][1]:,.0f}, q0.9 {ci[0.9][0][1]:,.0f} to {ci[0.9][1][1]:,.0f}"
        )
    results["quantile"] = quant

    head("Hour by hour: load at each local hour on the day's mean temperature, at the daily breakpoints")
    hours = prep.hourly_by_local_hour(load)
    by_hour = {}
    for system in prep.SYSTEMS:
        g = d[d.system == system].set_index("date")
        h = hours[hours.system == system].pivot(index="date", columns="hour", values="load").reindex(g.index)
        X, t = design(g.reset_index()), g.t_mean.to_numpy()
        f = seg[system]["fit"]
        sl = {}
        for hr in range(24):
            y = h[hr].to_numpy()
            ok = np.isfinite(y)
            b = fit_fixed(X[ok], y[ok], t[ok], f.tau_h, f.tau_c)
            sl[hr] = (b.b_h, b.b_c, float(np.nanmean(y)))
        by_hour[system] = sl
        hh = max(sl, key=lambda k: sl[k][0])
        hc = max(sl, key=lambda k: sl[k][1])
        cold = g.t_mean < f.tau_h - 5
        hot = g.t_mean > f.tau_c + 5
        mild = (g.t_mean >= f.tau_h) & (g.t_mean <= f.tau_c)

        def mode(mask, g=g) -> str:
            m = g.peak_hour[mask]
            return (
                "n/a"
                if m.empty
                else f"{int(m.mode().iloc[0])}:00 ({pct((m == m.mode().iloc[0]).mean(), 0)}, n={len(m)})"
            )

        rh = max(sl, key=lambda k: sl[k][0] / sl[k][2])
        rc = max(sl, key=lambda k: sl[k][1] / sl[k][2])
        print(
            f"  {system:8s} steepest heating at {hh}:00 ({sl[hh][0]:,.0f} MW per C), steepest cooling at {hc}:00"
            f" ({sl[hc][1]:,.0f} MW per C)"
        )
        print(
            f"           relative to the hour's mean load: heating largest at {rh}:00"
            f" ({pct(sl[rh][0] / sl[rh][2], 2)} per C),"
            f" smallest at {min(sl, key=lambda k: sl[k][0] / sl[k][2])}:00; cooling largest at {rc}:00"
            f" ({pct(sl[rc][1] / sl[rc][2], 2)} per C), smallest at {min(sl, key=lambda k: sl[k][1] / sl[k][2])}:00"
        )
        print(
            f"           most common hour of the daily peak: cold days (5 C below the heating breakpoint) {mode(cold)},"
            f" mild days {mode(mild)}, hot days (5 C above the cooling breakpoint) {mode(hot)}"
        )
    results["by_hour"] = by_hour

    head(f"Change between 2016-{SPLIT[0]} and {SPLIT[1]}-2025, breakpoints fixed at the full-period estimates")
    change = {}
    for k, system in enumerate(prep.SYSTEMS):
        g = d[d.system == system].reset_index(drop=True)
        f = seg[system]["fit"]
        parts = {}
        for name, mask in (("early", g.year <= SPLIT[0]), ("late", g.year >= SPLIT[1])):
            gg = g[mask].reset_index(drop=True)
            X, y, t = design(gg), gg.peak.to_numpy(), gg.t_mean.to_numpy()
            parts[name] = (
                X,
                y,
                t,
                fit_fixed(X, y, t, f.tau_h, f.tau_c),
                float(np.median(y)),
            )
        diffs = []
        rng = rng_for(k, 3)
        for _ in range(BOOT):
            out = []
            for name in ("early", "late"):
                X, y, t, _, _ = parts[name]
                i = block_indices(len(y), BLOCK, rng)
                b = fit_fixed(X[i], y[i], t[i], f.tau_h, f.tau_c)
                out.append((b.b_h, b.b_c))
            diffs.append(np.subtract(out[1], out[0]))
        lo, hi = np.percentile(np.array(diffs), [2.5, 97.5], axis=0)
        e, l_ = parts["early"][3], parts["late"][3]
        change[system] = {
            "early": (e.b_h, e.b_c),
            "late": (l_.b_h, l_.b_c),
            "lo": lo,
            "hi": hi,
        }
        change[system]["rel"] = (
            (l_.b_h / e.b_h - 1, lo[0] / e.b_h, hi[0] / e.b_h),
            (l_.b_c / e.b_c - 1, lo[1] / e.b_c, hi[1] / e.b_c),
        )
        print(
            f"  {system:8s} heating {e.b_h:,.0f} -> {l_.b_h:,.0f} MW per C (difference {lo[0]:,.0f} to {hi[0]:,.0f});"
            f" cooling {e.b_c:,.0f} -> {l_.b_c:,.0f} (difference {lo[1]:,.0f} to {hi[1]:,.0f}); median peak"
            f" {parts['early'][4] / 1e3:.1f} -> {parts['late'][4] / 1e3:.1f} GW"
        )
    results["change"] = change

    head(f"Out of sample: fitted to 2016-{TRAIN_END}, predicting {TRAIN_END + 1}-2025")
    oos = {}
    for system in prep.SYSTEMS:
        g = d[d.system == system].reset_index(drop=True)
        tr, te = g[g.year <= TRAIN_END], g[g.year > TRAIN_END]
        # the test years have no year effect of their own: they take the last training year's
        gtr = tr.reset_index(drop=True)
        gte = te.assign(year=TRAIN_END).reset_index(drop=True)
        both = pd.concat([gtr, gte], ignore_index=True)
        X = design(both)
        Xtr, Xte = X[: len(gtr)], X[len(gtr) :]
        ytr, yte = gtr.peak.to_numpy(), gte.peak.to_numpy()
        ttr, tte = gtr.t_mean.to_numpy(), gte.t_mean.to_numpy()
        f = fit_segmented(Xtr, ytr, ttr)
        pred = f.predict(Xte, tte)
        q90 = np.column_stack([Xte, hinges(tte, f.tau_h, f.tau_c)]) @ qfit(Xtr, ytr, ttr, f.tau_h, f.tau_c, 0.9)
        mape = float(np.mean(np.abs(yte - pred) / yte))
        q90_in = np.column_stack([Xtr, hinges(ttr, f.tau_h, f.tau_c)]) @ qfit(Xtr, ytr, ttr, f.tau_h, f.tau_c, 0.9)
        last = float(np.median(ytr[gtr.year == TRAIN_END]))
        cover = float(np.mean(at_or_below(yte, q90)))
        ext = (tte < np.quantile(tte, 0.05)) | (tte > np.quantile(tte, 0.95))
        cover_ext = float(np.mean(at_or_below(yte[ext], q90[ext])))
        cover_in = float(np.mean(at_or_below(ytr, q90_in)))
        oos[system] = {
            "mape": mape,
            "cover": cover,
            "cover_ext": cover_ext,
            "n": len(yte),
        }
        print(
            f"  {system:8s} {len(yte)} test days: mean absolute error {pct(mape, 2)} of the peak; share of days at or"
            f" below the fitted 0.9 quantile {pct(cover)}, on the coldest and hottest 5% of test days"
            f" {pct(cover_ext)} (n={int(ext.sum())})"
        )
        print(
            f"           in the training years {pct(cover_in)} at or below it; median daily peak"
            f" {last / 1e3:.1f} GW in {TRAIN_END}, {np.median(yte) / 1e3:.1f} GW in {TRAIN_END + 1}-2025"
            f" ({pct(np.median(yte) / last - 1)}); mean error of the fit {pct(float(np.mean((yte - pred) / yte)), 2)}"
        )
    results["oos"] = oos

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.to_pickle(results, out / "results.pkl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
