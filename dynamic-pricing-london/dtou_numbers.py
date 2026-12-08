"""Every number in the article, printed to stdout (saved as output.txt) and to results/.

    python dtou_numbers.py > output.txt

Reads the tables of ``prep.py`` (building them first if needed). The effect of a price event is a difference in
differences: for each event, the change in the mean consumption of the dynamic-tariff households between the event
and the same clock times on reference days without events (same day type, within four weeks), minus the same change
for the flat-rate households, on a log scale. Events are averaged with equal weight. Intervals come from a bootstrap
that resamples households within each group, and, for the randomly timed supply-following events, a placebo test moves
each event to one of its own reference days.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import prep
from fetch import HERE

TABLES = prep.TABLES
RESULTS = HERE / "results"
SEED = 2013
BOOT = 999
PLACEBO = 999
PRICES = {"High": 67.20, "Normal": 11.76, "Low": 3.99, "flat": 14.228}  # pence per kWh, from the data set's page
WINDOWS = ("before", "during", "after")
SEASON_WINTER = (10, 11, 12, 1, 2, 3)
START_BANDS = {
    "night 23:00-04:59": (23, 2),
    "morning 05:00-10:59": (5, 8),
    "midday 11:00-16:59": (11, 14),
    "evening 17:00-22:59": (17, 20),
}


def head(title: str) -> None:
    print(f"\n== {title}")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def ratio_pct(log_effect: float) -> float:
    return float(np.exp(log_effect) - 1)


def ci(e: dict) -> str:
    """An estimate on the log scale and its interval, as percentage changes."""
    did, lo, hi = (pct(ratio_pct(e[k])) for k in ("did", "lo", "hi"))
    return f"{did} ({lo} to {hi})"


def ci_draws(obs: float, draws: np.ndarray) -> str:
    return ci({"did": obs, "lo": np.percentile(draws, 2.5), "hi": np.percentile(draws, 97.5)})


def load() -> dict:
    if not (TABLES / "hh_event.parquet").exists():
        prep.build()
    t = {
        name: pd.read_parquet(TABLES / f"{name}.parquet")
        for name in ("households", "coverage", "events", "grid", "group_means", "hh_event", "hh_month")
    }
    labelled = TABLES / "group_means_as_labelled.parquet"
    t["group_means_as_labelled"] = pd.read_parquet(labelled) if labelled.exists() else None
    t["log"] = json.loads((TABLES / "prep_log.json").read_text())
    return t


class EventPanel:
    """Household-by-event matrices of mean kWh in a window and at the same clock times on reference days."""

    def __init__(self, he: pd.DataFrame, households: pd.DataFrame, window: str):
        groups = households.set_index("hh").group
        self.events = np.sort(he.event.unique())
        self.window = window
        self.data = {}
        for g in ("Std", "ToU"):
            sub = he[he.hh.map(groups) == g]
            ev = sub.pivot(index="hh", columns="event", values=window).reindex(columns=self.events)
            ref = sub.pivot(index="hh", columns="event", values=f"{window}_ref").reindex(columns=self.events)
            ok = ev.notna() & ref.notna() & (ref > 0)
            self.data[g] = (np.where(ok, ev, 0.0), np.where(ok, ref, 0.0), ok.to_numpy())

    def per_event(self, cols: np.ndarray, weights: dict | None = None) -> dict:
        """Log change of each group, and their difference, for each event in ``cols`` (indices into self.events)."""
        out = {}
        for g, (ev, ref, _) in self.data.items():
            w = None if weights is None else weights[g]
            num = ev[:, cols].sum(axis=0) if w is None else w @ ev[:, cols]
            den = ref[:, cols].sum(axis=0) if w is None else w @ ref[:, cols]
            out[g] = np.log(num / den)
        out["did"] = out["ToU"] - out["Std"]
        return out

    def estimate(self, events: np.ndarray, rng: np.random.Generator) -> dict:
        """Mean over events of the difference in differences, with a household bootstrap interval."""
        cols = np.searchsorted(self.events, events)
        pe = self.per_event(cols)
        draws = []
        for _ in range(BOOT):
            w = {}
            for g, (ev, _, _) in self.data.items():
                n = ev.shape[0]
                w[g] = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            draws.append(self.per_event(cols, w)["did"].mean())
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {
            "did": float(pe["did"].mean()),
            "lo": float(lo),
            "hi": float(hi),
            "tou": float(pe["ToU"].mean()),
            "std": float(pe["Std"].mean()),
            "n_events": int(len(cols)),
            "per_event": pe["did"],
        }

    def households(self, g: str) -> int:
        return int(self.data[g][2].any(axis=1).sum())


def group_series(gm: pd.DataFrame, grid: pd.DataFrame) -> dict[str, np.ndarray]:
    return {g: gm[gm.group == g].set_index("t").kwh.reindex(grid.t).to_numpy().copy() for g in ("Std", "ToU")}


def shift_means(series: dict, grid: pd.DataFrame, e, offsets: np.ndarray) -> tuple[np.ndarray, dict]:
    """Reference day shifts of event ``e`` and, per group, the mean kWh over ``offsets`` on the event day (first
    entry) and on each reference day."""
    t_start = int(grid.t.iloc[0])
    shifts = prep.reference_days(grid, e, np.arange(-prep.WINDOW, e.n + prep.WINDOW), t_start)
    first = e.t0 - t_start
    days = np.concatenate([[0], shifts])
    cols = (first + offsets)[None, :] + 48 * days[:, None]
    return shifts, {g: np.nanmean(s[cols], axis=1) for g, s in series.items()}


def placebo_test(series: dict, grid: pd.DataFrame, events: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Observed group-mean statistic and its distribution when each event is moved to one of its reference days."""
    per = []
    for e in events.itertuples():
        _, m = shift_means(series, grid, e, np.arange(e.n))
        per.append(m)
    obs = np.mean([np.log(m["ToU"][0] / m["ToU"][1:].mean()) - np.log(m["Std"][0] / m["Std"][1:].mean()) for m in per])
    draws = np.empty(PLACEBO)
    for b in range(PLACEBO):
        vals = []
        for m in per:
            k = rng.integers(1, len(m["ToU"]))
            keep = np.r_[1:k, k + 1 : len(m["ToU"])]
            vals.append(np.log(m["ToU"][k] / m["ToU"][keep].mean()) - np.log(m["Std"][k] / m["Std"][keep].mean()))
        draws[b] = np.mean(vals)
    p = (1 + np.sum(np.abs(draws) >= abs(obs))) / (1 + PLACEBO)
    return {"obs": float(obs), "p": float(p), "q95": float(np.percentile(np.abs(draws), 95))}


def profile(series: dict, grid: pd.DataFrame, events: pd.DataFrame, before: int, after: int) -> np.ndarray:
    """Mean difference in differences (log) at each half hour from ``before`` half hours before the start of the events
    to ``after`` half hours after it."""
    offsets = np.arange(-before, after)
    rows = []
    for e in events.itertuples():
        t_start = int(grid.t.iloc[0])
        shifts = prep.reference_days(grid, e, offsets, t_start)
        first = e.t0 - t_start
        d = {}
        for g, s in series.items():
            ref = np.nanmean(s[(first + offsets)[None, :] + 48 * shifts[:, None]], axis=0)
            d[g] = np.log(s[first + offsets] / ref)
        rows.append(d["ToU"] - d["Std"])
    return np.nanmean(np.vstack(rows), axis=0)


def arc_elasticity(effect: float, p_event: float, p_base: float) -> float:
    r = np.exp(effect)
    dq = (r - 1) / ((r + 1) / 2)
    dp = (p_event - p_base) / ((p_event + p_base) / 2)
    return float(dq / dp)


def month_did(hm: pd.DataFrame, cov: pd.DataFrame, hh_ids: np.ndarray, rng: np.random.Generator, col: str) -> dict:
    """Difference between the groups in the mean log of household monthly consumption, relative to July-December
    2012, with a household bootstrap."""
    d = hm[hm.hh.isin(hh_ids) & (hm.coverage >= 0.8) & (hm[col] > 0)].merge(cov[["hh", "group"]], on="hh")
    d = d.assign(y=np.log(d[col]))
    wide = d.pivot(index="hh", columns="month", values="y")
    groups = cov.set_index("hh").group.reindex(wide.index)
    months = list(wide.columns)
    pre = [m for m in months if m < "2013-01"]
    vals = {g: wide[groups == g].to_numpy() for g in ("Std", "ToU")}

    def stat(w: dict | None) -> np.ndarray:
        means = {}
        for g, v in vals.items():
            ok = np.isfinite(v)
            ww = np.ones(v.shape[0]) if w is None else w[g]
            means[g] = (ww @ np.where(ok, v, 0.0)) / (ww @ ok)
        diff = means["ToU"] - means["Std"]
        return diff - diff[: len(pre)].mean()

    obs = stat(None)
    draws = []
    for _ in range(BOOT):
        w = {}
        for g, v in vals.items():
            n = v.shape[0]
            w[g] = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        draws.append(stat(w))
    draws = np.array(draws)
    return {"months": months, "obs": obs, "draws": draws, "pre": pre}


def main() -> int:
    rng = np.random.default_rng(SEED)
    t = load()
    households, cov, events, grid = t["households"], t["coverage"], t["events"], t["grid"]
    he = t["hh_event"]
    results: dict = {}
    log = t["log"]

    head("Data")
    r = log["readings"]
    n_std = int((households.group == "Std").sum())
    n_tou = int((households.group == "ToU").sum())
    print(
        f"  readings {r['rows']:,} half-hourly rows of {r['households']:,} households ({n_std:,} flat rate, {n_tou:,}"
        f" dynamic tariff); {r['off_grid']:,} rows off the half-hour grid (all Null) and {r['duplicates']:,} repeated"
        " household-half-hours dropped"
    )
    p13 = cov[cov.trial >= 0.9]
    pdid = cov[(cov.pre >= 0.8) & (cov.trial >= 0.9)]
    ppost = pdid[pdid.post >= 0.8]
    for name, p in (("2013 panel (90% of 2013)", p13), ("before-and-during panel", pdid), ("after panel", ppost)):
        c = p.group.value_counts()
        print(f"  {name}: {c.get('ToU', 0):,} dynamic, {c.get('Std', 0):,} flat")
    results["panels"] = {"p13": p13.group.value_counts().to_dict(), "did": pdid.group.value_counts().to_dict()}

    head("Price schedule of 2013")
    lv = grid[grid.level != "None"].level.value_counts()
    print(f"  half hours: High {lv['High']:,}, Low {lv['Low']:,}, Normal {lv['Normal']:,}")
    print(
        f"  prices (p/kWh): High {PRICES['High']}, Normal {PRICES['Normal']}, Low {PRICES['Low']}, flat rate"
        f" {PRICES['flat']}; High/Normal {PRICES['High'] / PRICES['Normal']:.2f}, Low/Normal"
        f" {PRICES['Low'] / PRICES['Normal']:.2f}"
    )
    for (k, lvl), g in events.groupby(["kind", "level"]):
        durs = ", ".join(f"{h:g} h x{n}" for h, n in g.hours.value_counts().sort_index().items())
        print(f"  {k} {lvl}: {len(g)} events ({durs})")
    sf = events[events.kind == "SF"]
    starts = sf.start.dt.hour.value_counts().sort_index()
    print("  supply-following start hours: " + ", ".join(f"{h:02d}:00 x{n}" for h, n in starts.items()))
    cm = events[events.kind == "CM"]
    cm_high = cm[cm.level == "High"]
    print(
        f"  constraint-management High events: {len(cm_high)}, starting at "
        + ", ".join(f"{h:02d}:00 x{n}" for h, n in cm_high.start.dt.hour.value_counts().sort_index().items())
        + "; months "
        + ", ".join(str(m) for m in sorted(cm_high.start.dt.month.unique()))
    )

    head("Clock alignment")
    series = group_series(t["group_means"], grid)
    sf3 = {lvl: sf[(sf.level == lvl) & (sf.hours == 3)] for lvl in ("High", "Low")}
    for lvl, ev3 in sf3.items():
        summer = ev3.start.dt.month.between(4, 10)
        for name, s in (("winter", ev3[~summer]), ("summer", ev3[summer])):
            lab = ""
            if t["group_means_as_labelled"] is not None:
                p_lab = profile(group_series(t["group_means_as_labelled"], grid), grid, s, 3, 9)
                lab = " | as labelled: " + " ".join(f"{100 * v:+.0f}" for v in p_lab)
            p_al = profile(series, grid, s, 3, 9)
            print(
                f"  {lvl} 3 h, {name} ({len(s)}), -1.5 h to +4.5 h:" + " ".join(f"{100 * v:+.0f}" for v in p_al) + lab
            )

    head("Before the tariff: July to December 2012")
    hm = t["hh_month"]
    pre_m = hm[hm.hh.isin(pdid.hh) & (hm.month < "2013-01") & (hm.coverage >= 0.8)].merge(cov[["hh", "group"]])
    gmean = pre_m.groupby("group").kwh.mean()
    print(
        f"  mean kWh per half hour: dynamic {gmean['ToU']:.4f}, flat {gmean['Std']:.4f}"
        f" ({pct(gmean['ToU'] / gmean['Std'] - 1)})"
    )
    results["pre_gap"] = float(gmean["ToU"] / gmean["Std"] - 1)

    head("Supply-following events (randomly timed)")
    panels = {w: EventPanel(he, households, w) for w in WINDOWS}
    print(f"  households: {panels['during'].households('ToU'):,} dynamic, {panels['during'].households('Std'):,} flat")
    est = {}
    for lvl in ("High", "Low"):
        ev = sf[sf.level == lvl]
        for w in WINDOWS:
            e = panels[w].estimate(ev.event.to_numpy(), rng)
            est[(lvl, w)] = e
            print(
                f"  {lvl} {w:6s} ({e['n_events']} events): {ci(e)}; dynamic group alone {pct(ratio_pct(e['tou']))},"
                f" flat group {pct(ratio_pct(e['std']))}"
            )
        pl = placebo_test(series, grid, ev, rng)
        print(
            f"  {lvl} during, group means: {pct(ratio_pct(pl['obs']))}; placebo p = {pl['p']:.3f}, 95% of placebo"
            f" effects within +-{pct(ratio_pct(pl['q95']))}"
        )
        est[(lvl, "placebo")] = pl
    results["sf"] = {f"{k[0]}_{k[1]}": {kk: vv for kk, vv in v.items() if kk != "per_event"} for k, v in est.items()}

    # absolute change, in watts per household, during the events
    for lvl in ("High", "Low"):
        ev = sf[sf.level == lvl]
        sub = (
            he[he.event.isin(ev.event)]
            .merge(households[["hh", "group"]], on="hh")
            .dropna(subset=["during", "during_ref"])
        )
        m = sub.groupby("group")[["during", "during_ref"]].mean()
        watts = 2000 * (
            (m.loc["ToU", "during"] - m.loc["ToU", "during_ref"])
            - (m.loc["Std", "during"] - m.loc["Std", "during_ref"])
        )
        print(
            f"  {lvl}: dynamic households' reference consumption {2000 * m.loc['ToU', 'during_ref']:.0f} W,"
            f" change net of the flat group {watts:+.0f} W per household"
        )
        e = est[(lvl, "during")]["did"]
        print(
            f"  {lvl}: arc elasticity against the Normal price {arc_elasticity(e, PRICES[lvl], PRICES['Normal']):.3f}"
        )

    head("Supply-following events by duration, start and season")
    by_duration, by_start = {}, {}
    for lvl in ("High", "Low"):
        ev = sf[sf.level == lvl]
        for h, g in ev.groupby("hours"):
            e = panels["during"].estimate(g.event.to_numpy(), rng)
            by_duration[(lvl, h)] = e
            print(f"  {lvl} {h:g} h ({len(g)}): {ci(e)}")
        for name, g in (
            ("Oct-Mar", ev[ev.start.dt.month.isin(SEASON_WINTER)]),
            ("Apr-Sep", ev[~ev.start.dt.month.isin(SEASON_WINTER)]),
        ):
            e = panels["during"].estimate(g.event.to_numpy(), rng)
            print(f"  {lvl} {name} ({len(g)}): {ci(e)}")
        for name, hours in (
            ("night 23:00-04:59", (23, 2)),
            ("morning 05:00-10:59", (5, 8)),
            ("midday 11:00-16:59", (11, 14)),
            ("evening 17:00-22:59", (17, 20)),
        ):
            g = ev[ev.start.dt.hour.isin(hours)]
            if len(g) == 0:
                continue
            e = panels["during"].estimate(g.event.to_numpy(), rng)
            by_start[(lvl, name)] = e
            print(f"  {lvl} starting {name} ({len(g)}): {ci(e)}")

    head("Constraint-management events (placed on network peaks)")
    for lvl in ("High", "Low"):
        ev = cm[cm.level == lvl]
        for w in WINDOWS:
            e = panels[w].estimate(ev.event.to_numpy(), rng)
            est[("CM_" + lvl, w)] = e
            print(
                f"  {lvl} {w:6s} ({e['n_events']} events): {ci(e)}; dynamic group alone {pct(ratio_pct(e['tou']))},"
                f" flat group {pct(ratio_pct(e['std']))}"
            )
    sf17 = sf[(sf.level == "High") & (sf.start.dt.hour == 17)]
    e = panels["during"].estimate(sf17.event.to_numpy(), rng)
    print(
        f"  supply-following High events starting at 17:00 ({len(sf17)}): {ci(e)}; flat group"
        f" {pct(ratio_pct(e['std']))}"
    )
    results["cm"] = {
        f"{k[0]}_{k[1]}": {kk: vv for kk, vv in v.items() if kk != "per_event"}
        for k, v in est.items()
        if k[0].startswith("CM")
    }

    head("Households: split-sample response to supply-following High events")
    ev = np.sort(sf[sf.level == "High"].event.to_numpy())
    halves = {"odd": ev[0::2], "even": ev[1::2]}
    d = panels["during"]
    resp = {}
    for g, (evm, refm, ok) in d.data.items():
        for half, evs in halves.items():
            cols = np.searchsorted(d.events, evs)
            num, den = evm[:, cols].sum(axis=1), refm[:, cols].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                resp[(g, half)] = np.where(
                    (den > 0) & (num > 0) & (ok[:, cols].sum(axis=1) >= len(cols) // 2), np.log(num / den), np.nan
                )
    keep = {g: np.isfinite(resp[(g, "odd")]) & np.isfinite(resp[(g, "even")]) for g in ("Std", "ToU")}
    std_odd, std_even = resp[("Std", "odd")][keep["Std"]], resp[("Std", "even")][keep["Std"]]
    tou_odd, tou_even = resp[("ToU", "odd")][keep["ToU"]], resp[("ToU", "even")][keep["ToU"]]
    print(f"  households with both halves: {keep['ToU'].sum():,} dynamic, {keep['Std'].sum():,} flat")
    q = np.quantile(tou_odd, [0.25, 0.5, 0.75])
    bins = np.digitize(tou_odd, q)
    base_odd, base_even = np.median(std_odd), np.median(std_even)
    split = []
    for k in range(4):
        sel = bins == k
        a = np.median(tou_odd[sel]) - base_odd
        b = np.median(tou_even[sel]) - base_even
        split.append((k + 1, a, b))
        print(
            f"  quartile {k + 1} on odd events: odd events {pct(ratio_pct(a))}, even events {pct(ratio_pct(b))}"
            " (medians, net of the flat group)"
        )
    sq = np.quantile(std_odd, [0.25, 0.5, 0.75])
    sbins = np.digitize(std_odd, sq)
    for k in (0, 3):
        sel = sbins == k
        a = np.median(std_odd[sel]) - base_odd
        b = np.median(std_even[sel]) - base_even
        print(f"  flat group, quartile {k + 1} on odd events: odd {pct(ratio_pct(a))}, even {pct(ratio_pct(b))}")
    rho_t = pd.Series(tou_odd).corr(pd.Series(tou_even), method="spearman")
    rho_s = pd.Series(std_odd).corr(pd.Series(std_even), method="spearman")
    print(f"  rank correlation between halves: dynamic {rho_t:.2f}, flat {rho_s:.2f}")
    allr = {g: (resp[(g, "odd")][keep[g]] + resp[(g, "even")][keep[g]]) / 2 for g in ("Std", "ToU")}
    cut = np.quantile(allr["Std"], 0.05)
    print(
        f"  dynamic households below the flat group's 5th percentile of the combined response:"
        f" {pct(np.mean(allr['ToU'] < cut))} (5% expected with no response)"
    )
    results["split"] = {"quartiles": split, "rho_tou": float(rho_t), "rho_std": float(rho_s)}

    head("Supply-following High events by consumption before the tariff")
    pre_mean = hm[(hm.month < "2013-01") & (hm.coverage >= 0.8)].groupby("hh").kwh.mean()
    terc = pd.qcut(pre_mean, 3, labels=["low", "middle", "high"])
    evh = sf[sf.level == "High"].event.to_numpy()
    for lab in ("low", "middle", "high"):
        ids = set(terc[terc == lab].index)
        sub = he[he.hh.isin(ids)]
        hhs = households[households.hh.isin(ids)]
        e = EventPanel(sub, hhs, "during").estimate(evh, rng)
        print(f"  {lab} third ({pre_mean[terc == lab].mean() * 2000:.0f} W average): {ci(e)}")

    head("Being on the tariff: monthly difference in differences (July-December 2012 = 0)")
    md = month_did(hm, cov, pdid.hh.to_numpy(), rng, "kwh")
    lo, hi = np.percentile(md["draws"], [2.5, 97.5], axis=0)
    for m, o, a, b in zip(md["months"], md["obs"], lo, hi, strict=True):
        print(f"  {m}: {pct(ratio_pct(o))} ({pct(ratio_pct(a))} to {pct(ratio_pct(b))})")
    months = np.array(md["months"])
    for name, sel in (
        ("2013", np.char.startswith(months, "2013")),
        ("2014 Jan-Feb", np.char.startswith(months, "2014")),
    ):
        o = md["obs"][sel].mean()
        dr = md["draws"][:, sel].mean(axis=1)
        print(f"  {name} average: {ci_draws(o, dr)}")
    pre_sel = np.array([m < "2013-01" for m in months])
    print(f"  largest monthly deviation before the tariff: {pct(ratio_pct(np.abs(md['obs'][pre_sel]).max()))}")
    mp = month_did(hm, cov, ppost.hh.to_numpy(), rng, "kwh")
    mo = np.array(mp["months"])
    for name, sel in (("2013", np.char.startswith(mo, "2013")), ("2014 Jan-Feb", np.char.startswith(mo, "2014"))):
        o = mp["obs"][sel].mean()
        dr = mp["draws"][:, sel].mean(axis=1)
        print(f"  households still reading in 2014, {name}: {ci_draws(o, dr)}")
    mk = month_did(hm, cov, pdid.hh.to_numpy(), rng, "kwh_peak")
    mko = np.array(mk["months"])
    sel = np.char.startswith(mko, "2013")
    dr = mk["draws"][:, sel].mean(axis=1)
    print(f"  16:00-20:00 only, 2013 average: {ci_draws(mk['obs'][sel].mean(), dr)}")
    results["month_did"] = {"months": md["months"], "obs": md["obs"].tolist(), "lo": lo.tolist(), "hi": hi.tolist()}

    RESULTS.mkdir(exist_ok=True)
    prof = {lvl: profile(series, grid, sf3[lvl], 6, 18).tolist() for lvl in ("High", "Low")}
    results["profile_3h"] = prof
    results["effects"] = {
        f"{k[0]}|{k[1]}": [v["did"], v["lo"], v["hi"]]
        for k, v in est.items()
        if isinstance(v, dict) and "did" in v and "lo" in v
    }
    results["by_duration"] = {f"{k[0]}|{k[1]:g}": [v["did"], v["lo"], v["hi"]] for k, v in by_duration.items()}
    results["by_start"] = {f"{k[0]}|{k[1]}": [v["did"], v["lo"], v["hi"]] for k, v in by_start.items()}
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
