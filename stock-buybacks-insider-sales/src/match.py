"""Match 10-K program dates to detected 8-K announcements.  python3 -I src/match.py tenk.csv events.csv out_dir

A program is "found" when an announcement event for the same firm lies within WINDOW_DAYS of its
board approval date (month-precision dates: within the month plus WINDOW_DAYS). Recall is the share
of programs found; it is measured among programs the 10-K text mentions, so it cannot see programs
that no 10-K sentence dates.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

WINDOW_DAYS = 7


def programs(tenk):
    t = tenk.copy()
    t["auth_date"] = pd.to_datetime(t.auth_date)
    t = t.sort_values(["cik", "auth_date", "precision"])  # day precision sorts before month
    t["month"] = t.auth_date.dt.to_period("M")
    # a month-precision row is redundant when the same firm has a day-precision row in that month
    day_months = set(zip(t[t.precision == "day"].cik, t[t.precision == "day"].month))
    t = t[~((t.precision == "month") & t.apply(lambda r: (r.cik, r.month) in day_months, axis=1))]
    return t.drop_duplicates(["cik", "auth_date"]).reset_index(drop=True)


def match(tenk, events, window=WINDOW_DAYS):
    p = programs(tenk)
    ann = events[events.kind.astype(str).str.startswith("announcement")].copy()
    ann["date"] = pd.to_datetime(ann.date)
    by_cik = {c: g.date.sort_values().to_numpy() for c, g in ann.groupby("cik")}
    found, offset = [], []
    for r in p.itertuples():
        ds = by_cik.get(r.cik)
        if ds is None or len(ds) == 0:
            found.append(False)
            offset.append(np.nan)
            continue
        d = (ds - np.datetime64(r.auth_date)).astype("timedelta64[D]").astype(int)
        if r.precision == "month":
            end = (r.auth_date + pd.offsets.MonthEnd(0) - r.auth_date).days
            ok = (d >= -window) & (d <= end + window)
        else:
            ok = np.abs(d) <= window
        found.append(bool(ok.any()))
        offset.append(float(d[ok][np.argmin(np.abs(d[ok]))]) if ok.any() else np.nan)
    p["found"], p["offset_days"] = found, offset
    p["year"] = p.auth_date.dt.year
    return p


def summarize(p, events):
    firms_with_8k = set(events[events.kind.astype(str).str.startswith("announcement")].cik)
    g = p.groupby("cik").agg(programs=("found", "size"), found=("found", "sum"))
    out = {
        "programs": int(len(p)), "found": int(p.found.sum()),
        "recall": float(p.found.mean()) if len(p) else None,
        "firms_with_programs": int(len(g)),
        "firms_with_zero_8k_announcements": int((~g.index.isin(firms_with_8k)).sum()),
        "recall_among_firms_with_any_8k": float(p[p.cik.isin(firms_with_8k)].found.mean()) if p.cik.isin(firms_with_8k).any() else None,
        "recall_day_precision": float(p[p.precision == "day"].found.mean()) if (p.precision == "day").any() else None,
        "by_year": {int(y): {"programs": int(len(x)), "recall": float(x.found.mean())} for y, x in p.groupby("year")},
        "firm_share_recall_ge_half": float((g.found / g.programs >= 0.5).mean()) if len(g) else None,
    }
    return out


def main(tenk_csv, events_csv, out):
    tenk = pd.read_csv(tenk_csv)
    ev = pd.read_csv(events_csv)
    p = match(tenk, ev)
    os.makedirs(out, exist_ok=True)
    p.drop(columns=["month"]).to_csv(os.path.join(out, "programs_matched.csv"), index=False)
    s = summarize(p, ev)
    with open(os.path.join(out, "recall_summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
