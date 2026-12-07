"""A weather-driven model of ERCOT's hourly demand, so that Texas has the same forty weather years as its wind and sun.

Great Britain's demand comes ready-made in the Reading archive, modelled from ERA5 weather by Bloomfield and
co-authors. For ERCOT the same is done here: a regression of hourly native load (GW, 2015-2025) on temperature at
Dallas-Fort Worth, Houston and San Antonio, with the calendar, then applied to the temperatures of earlier years.

The model is additive in GW, not multiplicative: each year adds or removes a flat amount of load. Recent growth in
ERCOT has come largely from loads that run around the clock, and a multiplicative year term scaled the weather
response with them, overstating the peaks of 2023 to 2025 by 4 to 8 GW in leave-one-year-out tests; the additive
version misses those peaks by about 1 GW.

Terms, all in local (Central) time:
- the hour of the day for each kind of day (weekday, Saturday, Sunday or federal holiday);
- the month, for what the season does besides temperature (daylight, school terms);
- the year, for growth, as a flat amount of load; predictions use the level of ``LEVEL_YEAR``;
- piecewise-linear terms of the hourly mean temperature of the three cells, heating below 15, 10, 5, 0 and -5 C and
  cooling above 18, 24, 28 and 32 C; the moderate ones are allowed a different slope in each of six blocks of four
  hours, the extreme ones (below 0 and -5 C, above 32 C) one slope for the whole day, because few hours inform them;
- the same kind of terms for the mean temperature of the day and of the day before (buildings store heat).

The days of February 2021 when ERCOT shed load are left out of the fit: the metered load then is not demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

TZ = "America/Chicago"
HEAT = (15.0, 10.0, 5.0, 0.0, -5.0)
COOL = (18.0, 24.0, 28.0, 32.0)
EXTREME = ("heat0", "heat-5", "cool32")  # hinges with one slope for all hours
DAY_HEAT = (15.0, 5.0)
DAY_COOL = (22.0, 28.0)
LEVEL_YEAR = 2024
MIN_HOURS = 2000  # local years with fewer hours (the ends of the UTC range) are left out
SHED = (pd.Timestamp("2021-02-10"), pd.Timestamp("2021-02-20"))


def nth_weekday(y: int, month: int, weekday: int, n: int) -> date:
    """The n-th given weekday (0 = Monday) of a month; n = -1 is the last."""
    if n > 0:
        first = date(y, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(y + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holidays(years: range) -> set[date]:
    """US federal holidays on their calendar dates, plus the day after Thanksgiving and 24 and 31 December."""
    out: set[date] = set()
    for y in years:
        out |= {date(y, 1, 1), date(y, 7, 4), date(y, 12, 24), date(y, 12, 25), date(y, 12, 31)}
        out |= {nth_weekday(y, 1, 0, 3), nth_weekday(y, 2, 0, 3), nth_weekday(y, 5, 0, -1), nth_weekday(y, 9, 0, 1)}
        thanks = nth_weekday(y, 11, 3, 4)
        out |= {thanks, thanks + timedelta(days=1)}
        if y >= 2021:
            out.add(date(y, 6, 19))
    return out


def design(time_utc: pd.DatetimeIndex, temp: np.ndarray) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
    """Design matrix without the year terms; ``temp`` is the hourly mean temperature (C) at ``time_utc``."""
    loc = time_utc.tz_localize("UTC").tz_convert(TZ)
    day = loc.tz_localize(None).normalize()
    hol = holidays(range(day.year.min() - 1, day.year.max() + 2))
    is_hol = np.array([d.date() in hol for d in day])
    dow = loc.dayofweek.to_numpy()
    kind = np.where(is_hol | (dow == 6), 2, np.where(dow == 5, 1, 0))
    hour = loc.hour.to_numpy()
    cols: dict[str, np.ndarray] = {}
    for k in range(3):
        for h in range(24):
            cols[f"hour{h:02d}_kind{k}"] = ((kind == k) & (hour == h)).astype(float)
    month = loc.month.to_numpy()
    for m in range(2, 13):
        cols[f"month{m:02d}"] = (month == m).astype(float)
    block = hour // 4
    hinges = {f"heat{k:g}": np.maximum(k - temp, 0) for k in HEAT}
    hinges |= {f"cool{k:g}": np.maximum(temp - k, 0) for k in COOL}
    for name, v in hinges.items():
        if name in EXTREME:
            cols[name] = v
            continue
        for b in range(6):
            cols[f"{name}_block{b}"] = v * (block == b)
    daily = pd.Series(temp, index=day).groupby(level=0).mean()
    t_day = daily.reindex(day).to_numpy()
    t_prev = daily.shift(1, freq="D").reindex(day).to_numpy()
    t_prev = np.where(np.isnan(t_prev), t_day, t_prev)  # the first day of a series has no day before
    for label, t in (("today", t_day), ("yesterday", t_prev)):
        for k in DAY_HEAT:
            cols[f"{label}_heat{k:g}"] = np.maximum(k - t, 0)
        for k in DAY_COOL:
            cols[f"{label}_cool{k:g}"] = np.maximum(t - k, 0)
    return np.column_stack(list(cols.values())), list(cols), day


@dataclass
class DemandModel:
    coef: np.ndarray
    names: list[str]
    year_effect: dict[int, float]
    log: bool = False

    def predict(self, time_utc: pd.DatetimeIndex, temp: np.ndarray, year: int = LEVEL_YEAR) -> np.ndarray:
        """Demand (GW) for the given hours and temperatures, at the level of ``year``."""
        x, _, _ = design(time_utc, temp)
        z = x @ self.coef + self.year_effect[year]
        return np.exp(z) if self.log else z


def fit(time_utc: pd.DatetimeIndex, temp: np.ndarray, load_gw: np.ndarray, log: bool = False) -> DemandModel:
    """Least squares on demand (GW), with one level per calendar year (local).

    ``log=True`` fits log demand instead, the multiplicative version kept for comparison.
    """
    x, names, day = design(time_utc, temp)
    years = day.year.to_numpy()
    ok = np.isfinite(load_gw) & np.isfinite(x).all(axis=1) & (load_gw > 0)
    ok &= ~((day >= SHED[0]) & (day <= SHED[1]))
    counts = pd.Series(years[ok]).value_counts()
    ok &= np.isin(years, counts.index[counts >= MIN_HOURS])  # a few hours of a local year at the ends of the UTC range
    ys = sorted(set(years[ok]))
    yd = np.column_stack([(years == y).astype(float) for y in ys[1:]])  # first year is in the hour terms
    full = np.hstack([x, yd])
    target = np.log(np.where(ok, load_gw, 1.0)) if log else load_gw
    beta, *_ = np.linalg.lstsq(full[ok], target[ok], rcond=None)
    k = x.shape[1]
    effect = {ys[0]: 0.0} | {y: float(b) for y, b in zip(ys[1:], beta[k:], strict=True)}
    return DemandModel(coef=beta[:k], names=names, year_effect=effect, log=log)


def leave_one_year_out(
    time_utc: pd.DatetimeIndex, temp: np.ndarray, load_gw: np.ndarray, log: bool = False
) -> pd.DataFrame:
    """Out-of-sample errors by year: each year predicted by a model fitted on the other years, at its own mean level.

    The level of the held-out year is set so that its mean demand matches, so the errors measure what the
    weather and the calendar explain, which is what the reliability model uses (the level is set separately).
    """
    _, _, day = design(time_utc, temp)
    years = day.year.to_numpy()
    rows = []
    counts = pd.Series(years).value_counts()
    for y in sorted(counts[counts >= MIN_HOURS].index):
        held = years == y
        m = fit(time_utc[~held], temp[~held], load_gw[~held], log=log)
        x, _, dh = design(time_utc[held], temp[held])
        ok = np.isfinite(load_gw[held]) & np.isfinite(x).all(axis=1)
        ok &= ~((dh >= SHED[0]) & (dh <= SHED[1]))
        obs = load_gw[held][ok]
        z = x[ok] @ m.coef
        if log:
            z += np.mean(np.log(obs)) - z.mean()
            pred = np.exp(z)
        else:
            pred = z + (np.mean(obs) - z.mean())
        i_obs, i_pred = int(np.argmax(obs)), int(np.argmax(pred))
        rows.append(
            {
                "year": y,
                "hours": int(ok.sum()),
                "mape": float(np.mean(np.abs(pred - obs) / obs)),
                "peak_observed": float(obs[i_obs]),
                "peak_predicted": float(pred[i_pred]),
                "pred_at_observed_peak": float(pred[i_obs]),
            }
        )
    return pd.DataFrame(rows)
