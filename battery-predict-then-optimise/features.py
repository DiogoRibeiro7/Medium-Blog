"""Daily price matrices and the features each forecaster may use the day before delivery.

The day-ahead auction for day d closes at noon on day d-1, when the prices of day d-1 are known (they cleared at noon
on d-2). Every feature below is known at that moment, with one labelled exception: the Texas weather.

Prices are put on the scale of the last known day: z = (p - m) / s, where m and s are the mean and standard
deviation of the 24 prices of day d-1 (s at least 5 per MWh). The battery's decision does not change when all
prices are multiplied by a positive number, and this scale moves with the market from the calm years through the
2022 gas crisis without retraining.

Information set A (both markets): the last known day's 24 prices, the same hour two days and a week before, the
weekday, public holidays, the season and the level and scale of the last known day.

Information set B adds, for Germany, the transmission operators' day-ahead forecasts of load, wind and solar for the
delivery day (published before the auction), and, for Texas, ERA5 weather at delivery: wind at 100 m, irradiance and
temperature. ERA5 is a reanalysis made after the fact, so for Texas set B is a perfect weather forecast, an upper
bound on what a weather forecast could add rather than a feasible forecast.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

H = 24
SCALE_FLOOR = 5.0
FIRST_USABLE = pd.Timestamp("2019-01-15")
TX_WIND = ["tx_wc", "tx_pb", "tx_ph", "tx_nc", "tx_cs"]
TX_SUN = ["tx_pb", "tx_dfw", "tx_sa"]
TX_LOAD = ["tx_dfw", "tx_hou", "tx_sa"]


# ---------------------------------------------------------------- holidays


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
    """The n-th given weekday (0 = Monday) of a month; n = -1 is the last."""
    if n > 0:
        first = date(y, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(y + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holidays(market: str, years: range) -> set[date]:
    """National public holidays, plus 24 and 31 December, when demand behaves like a holiday's."""
    out: set[date] = set()
    for y in years:
        out |= {date(y, 1, 1), date(y, 12, 24), date(y, 12, 25), date(y, 12, 31)}
        if market == "de":
            e = easter(y)
            out |= {e - timedelta(days=2), e + timedelta(days=1), e + timedelta(days=39), e + timedelta(days=50)}
            out |= {date(y, 5, 1), date(y, 10, 3), date(y, 12, 26)}
        else:
            out |= {nth_weekday(y, 1, 0, 3), nth_weekday(y, 2, 0, 3), nth_weekday(y, 5, 0, -1), date(y, 7, 4)}
            out |= {nth_weekday(y, 9, 0, 1), nth_weekday(y, 11, 3, 4), nth_weekday(y, 11, 3, 4) + timedelta(days=1)}
            if y >= 2021:
                out.add(date(y, 6, 19))
    return out


# ---------------------------------------------------------------- panels


@dataclass
class Panel:
    """One market: delivery days with their prices and the features known the day before."""

    market: str
    dates: pd.DatetimeIndex
    price: np.ndarray  # (days, 24)
    level: np.ndarray  # (days,) mean of the last known day
    scale: np.ndarray  # (days,) standard deviation of the last known day, at least SCALE_FLOOR
    xa: np.ndarray  # (days, 24, ka) information set A
    xb: np.ndarray  # (days, 24, kb) information set B (A plus fundamentals)
    names_a: list[str]
    names_b: list[str]

    def z(self) -> np.ndarray:
        """Prices on the scale of the last known day."""
        return (self.price - self.level[:, None]) / self.scale[:, None]

    def to_price(self, z: np.ndarray) -> np.ndarray:
        return self.level[:, None] + self.scale[:, None] * z

    def rows(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> np.ndarray:
        """Indices of the delivery days from ``start`` up to and including ``end``."""
        return np.flatnonzero((self.dates >= pd.Timestamp(start)) & (self.dates <= pd.Timestamp(end)))


def daily(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Days by 24 hours, reindexed to every calendar day (days left out are rows of NaN)."""
    wide = df.pivot(index="date", columns="hour", values=col)
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))


def last_known(a: np.ndarray, lag: int, fallback: int) -> np.ndarray:
    """Row d - lag of a calendar-day array, or row d - fallback where that day is missing."""
    out = np.full_like(a, np.nan)
    out[lag:] = a[:-lag]
    alt = np.full_like(a, np.nan)
    alt[fallback:] = a[:-fallback]
    miss = np.isnan(out).any(axis=1)
    out[miss] = alt[miss]
    return out


def tile(v: np.ndarray) -> np.ndarray:
    """A daily value repeated over the 24 hours, as (days, 24)."""
    return np.repeat(v[:, None], H, axis=1)


def build(market: str, derived: Path) -> Panel:
    df = pd.read_csv(derived / f"{market}_hourly.csv.gz", parse_dates=["date"])
    price = daily(df, "price")
    cal = price.index
    p = price.to_numpy()
    p1, p2, p7 = last_known(p, 1, 2), last_known(p, 2, 3), last_known(p, 7, 14)
    with warnings.catch_warnings():  # the first days of the calendar have no last known day
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmean(p1, axis=1)
        scale = np.maximum(np.nanstd(p1, axis=1), SCALE_FLOOR)
        z7_mean = np.nanmean(np.arcsinh((p7 - level[:, None]) / scale[:, None]), axis=1)

    def zs(a: np.ndarray) -> np.ndarray:
        """Prices on the last known day's scale, through asinh so that a scarcity day does not swamp the fit."""
        return np.arcsinh((a - level[:, None]) / scale[:, None])

    hol = holidays(market, range(cal.year.min() - 1, cal.year.max() + 2))
    is_hol = np.array([d.date() in hol for d in cal], dtype=float)
    hol_prev = np.array([(d - pd.Timedelta(days=1)).date() in hol for d in cal], dtype=float)
    doy = 2 * np.pi * (cal.dayofyear.to_numpy() - 1) / 365.25
    cols: dict[str, np.ndarray] = {}
    z1 = zs(p1)
    for h in range(H):
        cols[f"z1_h{h:02d}"] = tile(z1[:, h])
    cols["z1_same_hour"] = z1
    cols["z2_same_hour"] = zs(p2)
    cols["z7_same_hour"] = zs(p7)
    cols["z7_mean"] = tile(z7_mean)
    for k in range(6):  # Monday is the reference
        cols[f"dow{k + 1}"] = tile((cal.dayofweek.to_numpy() == k + 1).astype(float))
    cols["holiday"] = tile(is_hol)
    cols["holiday_prev"] = tile(hol_prev)
    cols["season_sin"], cols["season_cos"] = tile(np.sin(doy)), tile(np.cos(doy))
    cols["log_scale"] = tile(np.log(scale))
    cols["level_over_scale"] = tile(np.arcsinh(level / scale))
    names_a = list(cols)
    for k, v in fundamentals(market, df, cal).items():
        cols[k] = v
    names_b = list(cols)
    xb = np.stack([cols[k] for k in names_b], axis=2)
    ok = np.isfinite(p).all(axis=1) & np.isfinite(xb).all(axis=(1, 2)) & (cal >= FIRST_USABLE)
    return Panel(
        market=market,
        dates=cal[ok],
        price=p[ok],
        level=level[ok],
        scale=scale[ok],
        xa=xb[ok][:, :, : len(names_a)],
        xb=xb[ok],
        names_a=names_a,
        names_b=names_b,
    )


def fundamentals(market: str, df: pd.DataFrame, cal: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Set B additions: Germany's day-ahead forecasts (GW), or Texas weather at delivery."""

    def wide(col: str) -> np.ndarray:
        return daily(df, col).reindex(cal).to_numpy()

    out: dict[str, np.ndarray] = {}
    if market == "de":
        load = wide("load_fc") / 1000
        wind = (wide("wind_on_fc") + wide("wind_off_fc")) / 1000
        sun = wide("solar_fc") / 1000
        resid = load - wind - sun
        resid_prev = last_known(resid, 1, 2)
        out["load_fc"], out["wind_fc"], out["solar_fc"], out["resid_fc"] = load, wind, sun, resid
        out["resid_fc_mean"] = tile(resid.mean(axis=1))
        out["resid_fc_change"] = tile(resid.mean(axis=1) - resid_prev.mean(axis=1))
        out["resid_fc_shape"] = resid - resid.mean(axis=1, keepdims=True)
        out["wind_fc_mean"] = tile(wind.mean(axis=1))
        out["solar_fc_sum"] = tile(sun.sum(axis=1))
    else:
        wind = np.mean([wide(f"wind100_{s}") for s in TX_WIND], axis=0)
        sun = np.mean([wide(f"ghi_{s}") for s in TX_SUN], axis=0) / 1000
        temp = np.mean([wide(f"t2m_{s}") for s in TX_LOAD], axis=0)
        cool, heat = np.maximum(temp - 18, 0), np.maximum(18 - temp, 0)
        cool_prev, heat_prev = last_known(cool, 1, 2), last_known(heat, 1, 2)
        out["wind100"], out["ghi"], out["cooling"], out["heating"] = wind, sun, cool, heat
        out["wind100_mean"] = tile(wind.mean(axis=1))
        out["cooling_mean"], out["heating_mean"] = tile(cool.mean(axis=1)), tile(heat.mean(axis=1))
        out["cooling_change"] = tile(cool.mean(axis=1) - cool_prev.mean(axis=1))
        out["heating_change"] = tile(heat.mean(axis=1) - heat_prev.mean(axis=1))
        out["heating_peak"] = tile(heat.max(axis=1))
        out["cooling_peak"] = tile(cool.max(axis=1))
    return out
