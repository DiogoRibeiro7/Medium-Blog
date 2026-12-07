"""The two systems: hourly demand, wind and solar capacity factors over the same run of weather years.

Great Britain: the Reading archive gives demand and capacity factors for the United Kingdom, all modelled from
ERA5 weather with the 2017 fleets and demand (Bloomfield et al. 2020). Northern Ireland is about 3% of UK demand
and is run with the island of Ireland, so the series are treated as Great Britain's.

ERCOT: wind and solar from the PNNL plant profiles of the ERCOT balancing authority (EIA-860 2020 fleet), demand
from the regression in ``demand.py`` applied to ERA5 temperatures, at the level of 2024.

All series are by UTC hour. A weather year is a UTC calendar year.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demand import SHED, DemandModel, fit, leave_one_year_out
from demand import TZ as TEXAS_TZ

TZ = {"gb": "Europe/London", "tx": "America/Chicago"}
NAME = {"gb": "Great Britain", "tx": "ERCOT"}


@dataclass
class Market:
    key: str
    time: pd.DatetimeIndex
    demand: np.ndarray  # GW
    wind: np.ndarray  # capacity factor
    solar: np.ndarray  # capacity factor

    @property
    def years(self) -> np.ndarray:
        return self.time.year.to_numpy()

    @property
    def year_index(self) -> np.ndarray:
        y = self.years
        return y - y.min()

    @property
    def n_years(self) -> int:
        return len(np.unique(self.years))

    @property
    def peak(self) -> float:
        """Mean of the annual maxima of demand, GW."""
        return float(pd.Series(self.demand).groupby(self.years).max().mean())

    @property
    def local(self) -> pd.DatetimeIndex:
        return self.time.tz_localize("UTC").tz_convert(TZ[self.key])

    def between(self, first: int, last: int) -> Market:
        m = (self.years >= first) & (self.years <= last)
        return Market(self.key, self.time[m], self.demand[m], self.wind[m], self.solar[m])


def fill_gaps(s: pd.Series) -> pd.Series:
    """Fill a missing hour with the same hour of the day before (then after), e.g. the last day of leap years."""
    out = s.copy()
    for lag in (24, -24, 48, -48):
        out = out.fillna(s.shift(lag))
    return out


def hourly_index(first: int, last: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{first}-01-01", f"{last}-12-31 23:00", freq="h")


def great_britain(derived: Path, log: list[str]) -> Market:
    df = pd.read_csv(derived / "gb_hourly.csv.gz", parse_dates=["time_utc"], index_col="time_utc")
    idx = hourly_index(1980, 2019)
    df = df.reindex(idx)
    gaps = {c: int(df[c].isna().sum()) for c in df.columns}
    df = df.apply(fill_gaps)
    unit = 1000.0 if df["demand"].max() > 1000 else 1.0  # MW or GW
    log.append(f"GB: {len(idx)} hours 1980-2019, hours filled {gaps}, demand unit {'MW' if unit > 1 else 'GW'}")
    return Market("gb", idx, df["demand"].to_numpy() / unit, df["wind_cf"].to_numpy(), df["solar_cf"].to_numpy())


def texas(derived: Path, log: list[str], last: int = 2024) -> tuple[Market, DemandModel, pd.DataFrame]:
    tx = pd.read_csv(derived / "tx_hourly.csv.gz", parse_dates=["time_utc"], index_col="time_utc")
    load = pd.read_csv(derived / "tx_load.csv.gz", parse_dates=["time_utc"], index_col="time_utc")["load"] / 1000
    temp = tx[["t2m_dfw", "t2m_hou", "t2m_sa"]].mean(axis=1)
    obs = load.dropna()
    t_obs = temp.reindex(obs.index)
    ok = t_obs.notna()
    obs, t_obs = obs[ok], t_obs[ok]
    model = fit(obs.index, t_obs.to_numpy(), obs.to_numpy())
    counts = tx["wind_cf"].dropna().groupby(tx["wind_cf"].dropna().index.year).size()
    last = min(last, int(counts[counts >= 8700].index.max()))  # the last full year of the plant profiles
    check = leave_one_year_out(obs.index, t_obs.to_numpy(), obs.to_numpy())
    check_log = leave_one_year_out(obs.index, t_obs.to_numpy(), obs.to_numpy(), log=True)
    check = check.merge(
        check_log[["year", "mape", "peak_predicted"]].rename(
            columns={"mape": "mape_multiplicative", "peak_predicted": "peak_predicted_multiplicative"}
        ),
        on="year",
    )
    shed_days = obs.index.tz_localize("UTC").tz_convert(TEXAS_TZ).tz_localize(None).normalize()
    in_fit = ~((shed_days >= SHED[0]) & (shed_days <= SHED[1]))
    log.append(
        f"ERCOT demand model: temperature in the fit from {t_obs[in_fit].min():.1f} to {t_obs[in_fit].max():.1f} C"
        " (mean of the three cells)"
    )
    uri = temp.loc[str(SHED[0].date()) : str(SHED[1].date())]
    p_uri = pd.Series(model.predict(uri.index, uri.to_numpy(), year=2021), index=uri.index)
    t_peak = p_uri.idxmax()
    log.append(
        f"ERCOT demand model, days of load shed in February 2021 (not in the fit), at the 2021 level: peak"
        f" {p_uri.max():.2f} GW at {t_peak.tz_localize('UTC').tz_convert(TEXAS_TZ):%Y-%m-%d %H:%M} local,"
        f" temperature {uri[t_peak]:.1f} C (coldest hour {uri.min():.1f} C)"
    )
    idx = hourly_index(1980, last)
    temp_all = fill_gaps(temp.reindex(idx))
    demand = model.predict(idx, temp_all.to_numpy())
    cf = tx[["wind_cf", "solar_cf"]].reindex(idx)
    gaps = {c: int(cf[c].isna().sum()) for c in cf.columns} | {"t2m": int(temp.reindex(idx).isna().sum())}
    cf = cf.apply(fill_gaps)
    log.append(
        f"ERCOT: {len(idx)} hours 1980-{last}, hours filled {gaps}; load observed {obs.index.min():%Y-%m-%d} to"
        f" {obs.index.max():%Y-%m-%d}, {len(obs)} hours"
    )
    return Market("tx", idx, demand, cf["wind_cf"].to_numpy(), cf["solar_cf"].to_numpy()), model, check
