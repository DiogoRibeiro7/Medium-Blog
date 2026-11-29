"""Difference-in-differences of insider selling: announcements against earnings placebos.

For every event the change is post minus pre. The announcement effect is the
firm-level mean change at announcements minus the firm-level mean change at
earnings dates without a buyback authorization, which absorbs the trading-window
calendar. Inference: firm bootstrap.
"""
import numpy as np
import pandas as pd

OUTCOMES = ["sellers", "ceo_sells"]


def event_changes(ev):
    ev = ev.copy()
    ev["d_sellers"] = ev.sellers_post - ev.sellers_pre
    ev["d_ceo_sells"] = ev.ceo_sells_post - ev.ceo_sells_pre
    ev["d_log_shares"] = np.log1p(ev.shares_post) - np.log1p(ev.shares_pre)
    return ev


def firm_means(ev, kind, col):  # firm-level mean of one event kind
    return ev[ev.kind == kind].groupby("cik")[col].mean()


def did(ev, ann_kind="announcement", col="d_sellers", placebo_kind="earnings_placebo", n_boot=2000, seed=7):
    """Firm-level DiD with a firm bootstrap. Firms need both event kinds."""
    ev = event_changes(ev)
    a = firm_means(ev, ann_kind, col)
    p = firm_means(ev, placebo_kind, col)
    both = a.index.intersection(p.index)
    if len(both) < 5:
        return {"n_firms": int(len(both)), "estimate": None, "ci": None}
    diff = (a.loc[both] - p.loc[both]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(n_boot)]
    return {
        "n_firms": int(len(both)),
        "estimate": float(diff.mean()),
        "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "announcement_mean_change": float(a.loc[both].mean()),
        "placebo_mean_change": float(p.loc[both].mean()),
    }


PAIRS = {
    # announcement filed with earnings: the earnings placebo carries the same trading-window lift
    "announcement_with_earnings": "earnings_placebo",
    # stand-alone announcement: placebo dates sit at the same distance from the previous earnings date
    "announcement": "matched_placebo",
}


def summary(ev):
    out = {}
    for kind, placebo in PAIRS.items():
        for col in ("d_sellers", "d_ceo_sells", "d_log_shares"):
            out[f"{kind}_vs_{placebo}:{col}"] = did(ev, kind, col, placebo_kind=placebo)
    return out


DAYS = [("dm%d" % -k) if k < 0 else ("dp%d" % k) for k in range(-10, 11)]


def profile(ev, n_boot=1000, seed=7):
    """Event-time profile: for each trading day -10..+10, the firm-level mean number of selling
    insiders at announcements minus at placebo dates (same pairing as the summary), with a firm
    bootstrap interval. Days -10..-1 are a pre-trend check: they should sit near zero."""
    rows = []
    if not set(DAYS) <= set(ev.columns):
        return pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    for kind, placebo in PAIRS.items():
        a = ev[ev.kind == kind].groupby("cik")[DAYS].mean()
        p = ev[ev.kind == placebo].groupby("cik")[DAYS].mean()
        both = a.index.intersection(p.index)
        if len(both) < 5:
            continue
        diff = (a.loc[both] - p.loc[both]).to_numpy()
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boots = diff[idx].mean(axis=1)
        for j, day in enumerate(DAYS):
            rows.append({"pair": f"{kind}_vs_{placebo}", "day": day, "n_firms": int(len(both)),
                         "announcement": float(a.loc[both][day].mean()), "placebo": float(p.loc[both][day].mean()),
                         "diff": float(diff[:, j].mean()),
                         "lo": float(np.percentile(boots[:, j], 2.5)), "hi": float(np.percentile(boots[:, j], 97.5))})
    return pd.DataFrame(rows)


PERIODS = {"2010-2014": ("2010", "2014"), "2015-2019": ("2015", "2019"), "2020-2026": ("2020", "2026")}


def by_period(ev):
    """The same estimates in three sub-periods, to see whether the sign is stable."""
    out = {}
    for name, (lo, hi) in PERIODS.items():
        sub = ev[(ev.date.astype(str).str[:4] >= lo) & (ev.date.astype(str).str[:4] <= hi)]
        out[name] = summary(sub) if len(sub) else {}
    return out
