"""Tables for the dynamic-pricing study, built from the monthly readings and the 2013 price schedule.

    python prep.py   # derived/tables/*.parquet and derived/tables/prep_log.json

The analysis window runs from 1 July 2012 (when most meters were reading) to 28 February 2014, in London clock time.
Readings are held in one household-by-half-hour matrix aligned with the price schedule (see ``reading_columns``), from
which this module builds:

- ``grid``: every half hour of the window with its date, clock position, day type and price signal, and the event it
  belongs to;
- ``events``: the price events of 2013, split into supply-following events (isolated blocks, whose timing the trial
  randomised) and constraint-management events (a High block placed on a network peak with Low blocks either side);
- ``coverage``: the share of half hours with a reading, per household and period;
- ``group_means``: the mean kWh of each tariff group in every half hour, over the households of the 2013 panel (and
  ``group_means_as_labelled``, the same with the readings at their own time stamps, for the check of the alignment);
- ``hh_event``: per household and event, the mean kWh during the event and in the three hours before and after it,
  and the same clock positions on reference days without any event (same day type, within four weeks);
- ``hh_month``: per household and month, the mean kWh over all hours and over 16:00 to 20:00.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fetch import DERIVED, ORIGIN, fetch_all

TABLES = DERIVED / "tables"
START, END = pd.Timestamp("2012-07-01"), pd.Timestamp("2014-03-01")  # analysis window, end exclusive
TRIAL = (pd.Timestamp("2013-01-01"), pd.Timestamp("2014-01-01"))
PERIODS = {
    "pre": (pd.Timestamp("2012-07-01"), pd.Timestamp("2013-01-01")),
    "trial": TRIAL,
    "post": (pd.Timestamp("2014-01-01"), END),
}
WINDOW = 6  # half hours before and after an event (three hours)
REF_DAYS = 28  # reference days are within four weeks of the event
PEAK = (32, 40)  # half hours 16:00 to 19:30 (clock positions 32 to 39)
HOLIDAY_SPAN = ("12-24", "01-01")  # Christmas to New Year counts as a holiday period
TZ = "Europe/London"


def half_hour(ts: pd.Timestamp | pd.Series) -> np.ndarray | int:
    """Half-hour index counted from the origin of the readings (1 November 2011)."""
    d = (ts - pd.Timestamp(ORIGIN)) // pd.Timedelta(minutes=30)
    return d if isinstance(d, int | np.integer) else d.to_numpy()


def day_types(dates: pd.DatetimeIndex) -> np.ndarray:
    """``weekday`` or ``weekend`` (Saturdays, Sundays, bank holidays in England and the Christmas week)."""
    import holidays

    bank = holidays.country_holidays("GB", subdiv="ENG", years=range(2012, 2015))
    md = dates.strftime("%m-%d")
    xmas = (md >= HOLIDAY_SPAN[0]) | (md <= HOLIDAY_SPAN[1])
    off = (dates.dayofweek >= 5) | np.array([d.date() in bank for d in dates]) | xmas
    return np.where(off, "weekend", "weekday")


def read_tariffs(path: Path) -> pd.DataFrame:
    t = pd.read_excel(path, sheet_name=0)
    t.columns = ["ts", "level"]
    t["ts"] = pd.to_datetime(t.ts)
    t["level"] = t.level.str.strip()
    if len(t) != 17_520 or t.ts.min() != TRIAL[0] or t.ts.diff().dropna().ne(pd.Timedelta(minutes=30)).any():
        raise RuntimeError("the price schedule is not one row per half hour of 2013")
    return t


def find_events(t: pd.DataFrame) -> pd.DataFrame:
    """Blocks of consecutive High or Low half hours, labelled CM (part of a Low-High-Low sandwich) or SF."""
    t = t.sort_values("ts").reset_index(drop=True)
    block = (t.level != t.level.shift()).cumsum()
    b = t.groupby(block).agg(level=("level", "first"), start=("ts", "first"), end=("ts", "last"), n=("ts", "size"))
    b = b[b.level != "Normal"].reset_index(drop=True)
    half = pd.Timedelta(minutes=30)
    prev_adj = b.start.eq(b.end.shift() + half)
    next_adj = (b.end + half).eq(b.start.shift(-1))
    sandwich = (b.level == "High") & prev_adj & next_adj
    cluster = (~prev_adj).cumsum()
    cm_clusters = set(cluster[sandwich])
    b["kind"] = np.where(cluster.isin(cm_clusters), "CM", "SF")
    b["hours"] = b.n / 2
    b["t0"] = half_hour(b.start)
    b["event"] = np.arange(len(b))
    return b


def build_grid(events: pd.DataFrame) -> pd.DataFrame:
    ts = pd.date_range(START, END, freq="30min", inclusive="left")
    g = pd.DataFrame({"ts": ts, "t": half_hour(pd.Series(ts))})
    g["date"] = g.ts.dt.normalize()
    g["hod"] = g.ts.dt.hour * 2 + g.ts.dt.minute // 30
    dates = pd.DatetimeIndex(g.date.unique())
    g["daytype"] = g.date.map(dict(zip(dates, day_types(dates), strict=True)))
    g["level"] = "None"
    g.loc[(g.ts >= TRIAL[0]) & (g.ts < TRIAL[1]), "level"] = "Normal"
    g["event"] = -1
    pos = {t: i for i, t in enumerate(g.t)}
    for e in events.itertuples():
        idx = [pos[e.t0 + k] for k in range(e.n)]
        g.loc[idx, "level"] = e.level
        g.loc[idx, "event"] = e.event
    return g


def reading_columns(ts: pd.DatetimeIndex) -> np.ndarray:
    """Index of the reading that covers each local half hour starting at ``ts``, or -1 where the clock skips it.

    The price schedule is in London clock time, labelled at the start of each half hour. The readings are labelled in
    GMT at the end of the half hour they measure: the response to a price event shows one reading after its start in
    winter and one reading before it in summer (British Summer Time). Each local half hour is therefore matched to the
    reading labelled 30 minutes after its start, converted to GMT. The hour the clocks skip in March has no reading, and
    in October the first of the two repeated hours is kept.
    """
    utc = ts.tz_localize(TZ, nonexistent="NaT", ambiguous=np.ones(len(ts), dtype=bool))
    label = utc.tz_convert("UTC").tz_localize(None) + pd.Timedelta(minutes=30)
    idx = (label - pd.Timestamp(ORIGIN)) // pd.Timedelta(minutes=30)
    return np.where(pd.isna(utc), -1, np.asarray(idx.fillna(-1), dtype=np.int64))


def load_matrix(households: pd.DataFrame, readings: Path, ts: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, int]:
    """kWh of every household (rows, by code) in every local half hour of the window (columns), NaN where missing.

    Also returns the readings as labelled (GMT, end of the half hour) and the label of their first column.
    """
    cols = reading_columns(ts)
    lo, hi = int(cols[cols >= 0].min()), int(cols.max()) + 1
    first_month = (pd.Timestamp(ORIGIN) + pd.Timedelta(minutes=30) * lo).strftime("%Y-%m")
    last_month = (pd.Timestamp(ORIGIN) + pd.Timedelta(minutes=30) * (hi - 1)).strftime("%Y-%m")
    gmt = np.full((len(households), hi - lo), np.nan, dtype=np.float32)
    for f in sorted(readings.glob("*.parquet")):
        if not (first_month <= f.stem <= last_month):
            continue
        m = pd.read_parquet(f)
        m = m[(m.t >= lo) & (m.t < hi)]
        gmt[m.hh.to_numpy(), m.t.to_numpy() - lo] = m.kwh.to_numpy()
    x = gmt[:, np.clip(cols - lo, 0, None)]
    x[:, cols < 0] = np.nan
    return x, gmt, lo


def reference_days(grid: pd.DataFrame, e, offsets: np.ndarray, t_start: int) -> np.ndarray:
    """Day shifts (in days) whose same clock positions hold no event and share the event's day type."""
    level = grid.level.to_numpy()
    daytype = grid.daytype.to_numpy()
    first = e.t0 - t_start
    shifts = []
    for s in range(-REF_DAYS, REF_DAYS + 1):
        if s == 0:
            continue
        idx = first + offsets + 48 * s
        if idx.min() < 0 or idx.max() >= len(level):
            continue
        if daytype[first + 48 * s] != daytype[first]:
            continue
        if np.all(level[idx] == "Normal"):
            shifts.append(s)
    return np.array(shifts, dtype=int)


def event_table(
    x: np.ndarray, t_start: int, grid: pd.DataFrame, events: pd.DataFrame, rows: np.ndarray
) -> pd.DataFrame:
    out = []
    for e in events.itertuples():
        offsets = np.arange(-WINDOW, e.n + WINDOW)
        shifts = reference_days(grid, e, offsets, t_start)
        first = e.t0 - t_start
        rec = {"event": np.repeat(e.event, len(rows)), "hh": rows, "n_ref_days": np.repeat(len(shifts), len(rows))}
        windows = {
            "before": np.arange(-WINDOW, 0),
            "during": np.arange(0, e.n),
            "after": np.arange(e.n, e.n + WINDOW),
        }
        for name, off in windows.items():
            ev = x[np.ix_(rows, first + off)]
            ref_cols = ((first + off)[None, :] + 48 * shifts[:, None]).reshape(-1)
            ref = x[np.ix_(rows, ref_cols)] if len(shifts) else None
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(ev).mean(axis=1) >= 0.8
                rec[f"{name}"] = np.where(ok, np.nanmean(ev, axis=1), np.nan)
                if ref is not None:
                    okr = np.isfinite(ref).mean(axis=1) >= 0.5
                    rec[f"{name}_ref"] = np.where(okr, np.nanmean(ref, axis=1), np.nan)
                else:
                    rec[f"{name}_ref"] = np.full(len(rows), np.nan)
        out.append(pd.DataFrame(rec))
    return pd.concat(out, ignore_index=True)


def month_table(x: np.ndarray, grid: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    month = grid.ts.dt.strftime("%Y-%m").to_numpy()
    hod = grid.hod.to_numpy()
    peak = (hod >= PEAK[0]) & (hod < PEAK[1])
    out = []
    for m in np.unique(month):
        cols = month == m
        sub = x[np.ix_(rows, np.flatnonzero(cols))]
        pk = x[np.ix_(rows, np.flatnonzero(cols & peak))]
        with np.errstate(invalid="ignore"):
            out.append(
                pd.DataFrame(
                    {
                        "hh": rows,
                        "month": m,
                        "coverage": np.isfinite(sub).mean(axis=1),
                        "kwh": np.nanmean(sub, axis=1),
                        "kwh_peak": np.nanmean(pk, axis=1),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def build() -> dict:
    paths = fetch_all()
    TABLES.mkdir(parents=True, exist_ok=True)
    households = pd.read_parquet(paths["households"]).sort_values("hh").reset_index(drop=True)
    tariffs = read_tariffs(paths["tariffs"])
    events = find_events(tariffs)
    grid = build_grid(events)
    x, gmt, lo = load_matrix(households, paths["readings"], pd.DatetimeIndex(grid.ts))
    t_start = int(grid.t.iloc[0])
    log: dict = {"window": [str(START.date()), str(END.date())], "households": len(households)}

    cov = pd.DataFrame({"hh": households.hh, "group": households.group})
    ts = grid.ts
    for name, (a, b) in PERIODS.items():
        cols = np.flatnonzero(((ts >= a) & (ts < b)).to_numpy())
        cov[name] = np.isfinite(x[:, cols]).mean(axis=1)
    cov.to_parquet(TABLES / "coverage.parquet", index=False)

    panel = cov.trial >= 0.9
    rows = cov.hh[panel].to_numpy()
    log["panel_2013"] = cov[panel].group.value_counts().to_dict()
    gm = []
    for grp in ("Std", "ToU"):
        r = cov.hh[panel & (cov.group == grp)].to_numpy()
        sub = x[r]
        with np.errstate(invalid="ignore"):
            gm.append(
                pd.DataFrame(
                    {"t": grid.t, "group": grp, "kwh": np.nanmean(sub, axis=0), "n": np.isfinite(sub).sum(axis=0)}
                )
            )
    pd.concat(gm, ignore_index=True).to_parquet(TABLES / "group_means.parquet", index=False)
    # the same means with the readings taken at their own labels, as if both files used one clock (for the check of
    # the alignment in the analysis)
    naive = []
    for grp in ("Std", "ToU"):
        r = cov.hh[panel & (cov.group == grp)].to_numpy()
        sub = gmt[r][:, grid.t.to_numpy() - lo]
        with np.errstate(invalid="ignore"):
            naive.append(pd.DataFrame({"t": grid.t, "group": grp, "kwh": np.nanmean(sub, axis=0)}))
    del gmt
    pd.concat(naive, ignore_index=True).to_parquet(TABLES / "group_means_as_labelled.parquet", index=False)

    event_table(x, t_start, grid, events, rows).to_parquet(TABLES / "hh_event.parquet", index=False)
    month_table(x, grid, cov.hh.to_numpy()).to_parquet(TABLES / "hh_month.parquet", index=False)
    grid.drop(columns=["date"]).to_parquet(TABLES / "grid.parquet", index=False)
    events.to_parquet(TABLES / "events.parquet", index=False)
    households.to_parquet(TABLES / "households.parquet", index=False)
    log["events"] = events.groupby(["kind", "level"]).size().rename("n").reset_index().to_dict("records")
    log["readings"] = json.loads(paths["log"].read_text())
    (TABLES / "prep_log.json").write_text(json.dumps(log, indent=2) + "\n")
    return log


def main() -> int:
    log = build()
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
