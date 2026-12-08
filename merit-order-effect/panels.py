"""Hourly analysis panels for Germany and ERCOT: prices, wind and solar output, load, weather instruments, calendar.

Every hour is indexed by its start in UTC. Calendar effects use local time (Europe/Berlin, America/Chicago).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from iv_core import power_curve

HERE = Path(__file__).resolve().parent
DERIVED = HERE / "derived"

# Roles of the ERA5 cells listed in fetch.SITES, fixed before estimation.
ROLES = {
    "de": {
        "wind": ["de_sh", "de_ni", "de_bb", "de_st", "de_nw"],
        "offshore": ["de_ns"],
        "solar": ["de_nw", "de_by", "de_bw"],
        "temp": ["de_sh", "de_ni", "de_bb", "de_st", "de_nw", "de_by", "de_bw"],
        "neighbour": ["dk_jy", "nl_fl"],
    },
    "tx": {
        "wind": ["tx_wc", "tx_pb", "tx_ph", "tx_nc", "tx_cs"],
        "solar": ["tx_pb", "tx_dfw", "tx_sa"],
        "temp": ["tx_dfw", "tx_hou", "tx_sa"],
    },
}
TZ = {"de": "Europe/Berlin", "tx": "America/Chicago"}
# ERCOT's emergency of February 2021 (Winter Storm Uri): prices were held at the offer cap by regulatory order
# while load was shed, so these days say nothing about the supply curve. They are set aside, and kept in a check.
URI = (pd.Timestamp("2021-02-10 06:00"), pd.Timestamp("2021-02-21 06:00"))


def easter(y: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return date(y, month, day)


def nth_weekday(y: int, month: int, weekday: int, n: int) -> date:
    """The n-th given weekday of a month (n = -1 for the last)."""
    if n > 0:
        d = date(y, month, 1)
        return d + timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
    d = date(y, month + 1, 1) - timedelta(days=1) if month < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def holidays(market: str, years: range) -> set[date]:
    out: set[date] = set()
    for y in years:
        if market == "de":
            e = easter(y)
            out |= {date(y, 1, 1), date(y, 5, 1), date(y, 10, 3), date(y, 12, 24), date(y, 12, 25), date(y, 12, 26)}
            out |= {date(y, 12, 31), e - timedelta(days=2), e + timedelta(days=1), e + timedelta(39), e + timedelta(50)}
            if y == 2017:
                out.add(date(2017, 10, 31))  # 500th anniversary of the Reformation, a national holiday once
        else:
            thanks = nth_weekday(y, 11, 3, 4)
            out |= {date(y, 1, 1), date(y, 7, 4), date(y, 12, 24), date(y, 12, 25), date(y, 12, 31)}
            out |= {nth_weekday(y, 5, 0, -1), nth_weekday(y, 9, 0, 1), thanks, thanks + timedelta(days=1)}
    return out


def weather_wide(wx: pd.DataFrame) -> pd.DataFrame:
    """Per-site weather for each hour [T, T+1) in UTC.

    ERA5 wind and temperature are instantaneous at the full hour, so the hour gets the mean of its two ends.
    Irradiance is the mean over the hour that ends at the stamp, so the hour [T, T+1) gets the value stamped T+1.
    """
    wide = wx.pivot_table(index="time_utc", columns="site", values=["wind100", "ghi", "t2m"])
    wide = wide.sort_index()
    out = {}
    for site in wide["wind100"].columns:
        w, t, g = wide["wind100"][site], wide["t2m"][site], wide["ghi"][site]
        out[f"v_{site}"] = (w + w.shift(-1)) / 2
        out[f"t_{site}"] = (t + t.shift(-1)) / 2
        out[f"g_{site}"] = g.shift(-1)
    return pd.DataFrame(out)


def calendar(index: pd.DatetimeIndex, market: str) -> pd.DataFrame:
    local = index.tz_localize("UTC").tz_convert(TZ[market])
    day = pd.Series(local.date, index=index)
    hol = holidays(market, range(2014, 2027))
    dow = pd.Series(local.dayofweek, index=index)
    is_hol = day.isin(hol)
    daytype = np.where(is_hol | (dow == 6), 2, np.where(dow == 5, 1, 0))
    iso = local.isocalendar()
    week = iso.year.to_numpy() * 100 + iso.week.to_numpy()
    return pd.DataFrame(
        {
            "year": local.year,
            "month": local.month,
            "hour": local.hour,
            "daytype": daytype,
            "week": week,
            "date": day.to_numpy(),
        },
        index=index,
    )


def build_panel(market: str, derived: Path = DERIVED) -> pd.DataFrame:
    """One row per hour with the outcome, the endogenous regressors (GW), controls, instruments and calendar."""
    raw = pd.read_csv(derived / f"{market}_hourly.csv.gz", parse_dates=["time_utc"], index_col="time_utc")
    wx = pd.read_csv(derived / "weather.csv.gz", parse_dates=["time_utc"])
    w = weather_wide(wx)
    roles = ROLES[market]
    df = pd.DataFrame(index=raw.index)
    df["price"] = raw["price"]
    if market == "de":
        df["wind"] = (raw["wind_on"] + raw["wind_off"]) / 1000
        df["wind_on"], df["wind_off"] = raw["wind_on"] / 1000, raw["wind_off"] / 1000
        df["wind_fc"] = (raw["wind_on_fc"] + raw["wind_off_fc"]) / 1000
        df["solar_fc"] = raw["solar_fc"] / 1000
        df["load_fc"] = raw["load_fc"] / 1000
        df["net_import"] = raw["cross_border"] / 1000
    else:
        df["wind"] = raw["wind"] / 1000
        df["price_west"] = raw["price_west"]
        df["price_houston"] = raw["price_houston"]
    df["solar"] = raw["solar"].fillna(0.0) / 1000 if market == "tx" else raw["solar"] / 1000
    df["load"] = raw["load"] / 1000
    w = w.reindex(df.index)
    df["wind_idx"] = np.mean([power_curve(w[f"v_{s}"].to_numpy()) for s in roles["wind"]], axis=0)
    for s in roles["wind"] + roles.get("offshore", []) + roles.get("neighbour", []):
        df[f"pc_{s}"] = power_curve(w[f"v_{s}"].to_numpy())
    if "offshore" in roles:
        df["off_idx"] = np.mean([df[f"pc_{s}"] for s in roles["offshore"]], axis=0)
    if "neighbour" in roles:
        df["nbr_idx"] = np.mean([df[f"pc_{s}"] for s in roles["neighbour"]], axis=0)
    df["solar_idx"] = np.mean([w[f"g_{s}"] for s in roles["solar"]], axis=0) / 1000
    df["temp"] = np.mean([w[f"t_{s}"] for s in roles["temp"]], axis=0)
    df = df.join(calendar(df.index, market))
    df["uri"] = (df.index >= URI[0]) & (df.index < URI[1]) if market == "tx" else False
    return df


def lead(df: pd.DataFrame, cols: list[str], hours: int) -> pd.DataFrame:
    """The same columns ``hours`` later (for placebo instruments), aligned on the hour."""
    shifted = df[cols].copy()
    shifted.index = shifted.index - pd.Timedelta(hours=hours)
    return shifted.reindex(df.index).add_suffix(f"_lead{hours}")
