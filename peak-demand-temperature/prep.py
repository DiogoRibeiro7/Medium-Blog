"""Hourly load, population-weighted temperature and calendar, for four European countries and five US grids.

Load: Energy-Charts ``Load`` (France, Spain, Italy, Germany), mean of each UTC hour, and EIA-930 hourly demand
(ERCOT, PJM, CAISO, NYISO, ISO-NE), shifted from hour ending to hour beginning. Temperature: ERA5 2 m temperature at
each system's city cells, weighted by the population of the GeoNames places of 15,000 or more nearest to each cell.
Days are local calendar days in each system's time zone.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fetch import BALANCING_AUTHORITIES, CELLS, COUNTRIES, YEARS

FIRST_DAY = pd.Timestamp("2016-01-01")
LAST_DAY = pd.Timestamp("2025-12-31")
SYSTEMS = [
    "France",
    "Spain",
    "Italy",
    "Germany",
    "ERCOT",
    "PJM",
    "CAISO",
    "NYISO",
    "ISO-NE",
]
EUROPE = SYSTEMS[:4]
TZ = {
    "France": "Europe/Paris",
    "Spain": "Europe/Madrid",
    "Italy": "Europe/Rome",
    "Germany": "Europe/Berlin",
    "ERCOT": "America/Chicago",
    "PJM": "America/New_York",
    "CAISO": "America/Los_Angeles",
    "NYISO": "America/New_York",
    "ISO-NE": "America/New_York",
}
HOLIDAY_COUNTRY = {"France": "FR", "Spain": "ES", "Italy": "IT", "Germany": "DE"}
# Who counts towards each system's population weights: GeoNames places in these countries or US states, no
# further than MAX_KM from the nearest of the system's cells. PJM reaches into Illinois only around Chicago
# (ComEd), and the Los Angeles and Sacramento municipal utilities run their own balancing authorities, so those
# two cities are left out of CAISO.
TERRITORY = {
    "France": ("FR", None),
    "Spain": ("ES", None),
    "Italy": ("IT", None),
    "Germany": ("DE", None),
    "ERCOT": ("US", {"TX"}),
    "PJM": ("US", {"PA", "NJ", "MD", "DE", "DC", "VA", "WV", "OH", "IL"}),
    "CAISO": ("US", {"CA"}),
    "NYISO": ("US", {"NY"}),
    "ISO-NE": ("US", {"CT", "MA", "RI", "NH", "VT", "ME"}),
}
MAX_KM = 300.0
NEAR_KM = {("PJM", "IL"): ("pjm_chi", 100.0)}
LEFT_OUT = {"CAISO": {"Los Angeles", "Sacramento"}}
LOCKDOWN = (pd.Timestamp("2020-03-16"), pd.Timestamp("2020-05-31"))


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# GeoNames also lists parts of cities whose population is already counted in the city: sections (PPLX), the
# arrondissements of Paris and Marseille (named after the city) and the five boroughs of New York City. Historical,
# abandoned and destroyed places are left out too.
DROP_CODES = {"PPLX", "PPLH", "PPLQ", "PPLW"}
PARTS_OF = {"New York City": {"Brooklyn", "Queens", "Manhattan", "The Bronx", "Staten Island"}}


def geonames(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        text = z.read("cities15000.txt").decode("utf-8")
    df = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        header=None,
        quoting=3,
        dtype=str,
        keep_default_na=False,
    )
    out = pd.DataFrame(
        {
            "name": df[1],
            "code": df[7],
            "lat": df[4].astype(float),
            "lon": df[5].astype(float),
            "country": df[8],
            "admin1": df[10],
            "population": pd.to_numeric(df[14], errors="coerce").fillna(0).astype(np.int64),
        }
    )
    out = out[~out.code.isin(DROP_CODES)]
    parts = set().union(*PARTS_OF.values())
    out = out[~((out.country == "US") & out.name.isin(parts))]
    # "Paris 15 Vaugirard", "Marseille 13": a place named after a larger place within 25 km, plus a suffix
    big = out[out.population >= 500_000]
    drop = np.zeros(len(out), dtype=bool)
    for b in big.itertuples():
        named = out.name.str.startswith(b.name + " ").to_numpy()
        if named.any():
            near = haversine(out.lat.to_numpy(), out.lon.to_numpy(), b.lat, b.lon) <= 25
            drop |= named & near
    return out[~drop].reset_index(drop=True)


def cell_weights(places: pd.DataFrame) -> pd.DataFrame:
    """Each cell's weight: the population of the places in its system's territory that are nearest to it."""
    rows = []
    for system, (country, states) in TERRITORY.items():
        cells = [(k, v[0], v[1]) for k, v in CELLS.items() if v[2] == system]
        p = places[places.country == country]
        if states is not None:
            p = p[p.admin1.isin(states)]
        p = p[~p.name.isin(LEFT_OUT.get(system, set()))]
        d = np.column_stack([haversine(p.lat.to_numpy(), p.lon.to_numpy(), lat, lon) for _, lat, lon in cells])
        nearest = d.argmin(axis=1)
        dist = d.min(axis=1)
        keep = dist <= MAX_KM
        for (sys_, state), (cell, km) in NEAR_KM.items():
            if sys_ == system:
                k = [c for c, _, _ in cells].index(cell)
                in_state = (p.admin1 == state).to_numpy()
                keep &= ~in_state | ((nearest == k) & (d[:, k] <= km))
        for i, (cell, _, _) in enumerate(cells):
            sel = keep & (nearest == i)
            rows.append(
                {
                    "system": system,
                    "cell": cell,
                    "city": CELLS[cell][3],
                    "places": int(sel.sum()),
                    "population": int(p.population.to_numpy()[sel].sum()),
                }
            )
    w = pd.DataFrame(rows)
    w["weight"] = w.population / w.groupby("system").population.transform("sum")
    return w


def read_open_meteo(path: Path) -> pd.Series:
    """Hourly 2 m temperature (UTC) from one Open-Meteo CSV, whatever other variables it holds."""
    text = path.read_text()
    _, body = text.split("\n\n", 1)
    df = pd.read_csv(io.StringIO(body))
    col = next(c for c in df.columns if c.startswith("temperature_2m"))
    return pd.Series(df[col].to_numpy(dtype=float), index=pd.to_datetime(df["time"]), name="t2m")


def temperature(paths: dict[str, Path], weights: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted hourly temperature (UTC) of each system, and each cell's own series."""
    cells = {}
    for cell in CELLS:
        cells[cell] = pd.concat([read_open_meteo(paths[f"om/om_{cell}_{y}.csv"]) for y in YEARS]).sort_index()
    cells = pd.DataFrame(cells)
    out = {}
    for system in SYSTEMS:
        w = weights[weights.system == system].set_index("cell").weight
        out[system] = cells[w.index].mul(w, axis=1).sum(axis=1, min_count=len(w))
    return pd.DataFrame(out), cells


def hourly_mean(seconds: list[int], values: list[float | None]) -> pd.Series:
    """Mean of each clock hour (UTC) of a series given at 15-minute, 30-minute or hourly steps."""
    s = pd.Series(
        pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(),
        index=pd.to_datetime(seconds, unit="s"),
    )
    return s.groupby(s.index.floor("h")).mean()


def energy_charts_load(paths: dict[str, Path], cc: str) -> pd.Series:
    parts = []
    for y in YEARS:
        j = json.loads(paths[f"ec/ec_power_{cc}_{y}.json"].read_text())
        load = next(pt for pt in j["production_types"] if pt["name"] == "Load")
        parts.append(hourly_mean(j["unix_seconds"], load["data"]))
    s = pd.concat(parts)
    return s.groupby(level=0).mean()


def eia_load(path: Path) -> pd.DataFrame:
    """Hourly demand of each balancing authority (UTC hour beginning): EIA's adjusted series where it exists, else
    the reported one."""
    df = pd.read_parquet(path)
    df["time"] = df.utc_end - pd.Timedelta(hours=1)
    df["mw"] = df.demand_adjusted.where(df.demand_adjusted.notna(), df.demand)
    return df.pivot_table(index="time", columns="ba", values="mw", aggfunc="mean")


SPIKE = 0.12  # an hour more than 12% above (or below) both of its neighbours is a reporting error
FLOOR = 0.25  # as is an hour below a quarter of the system's median load


def bad_hours(x: pd.Series) -> pd.Series:
    """Isolated one-hour spikes and dips, and values below the floor."""
    prev, nxt = x.shift(1), x.shift(-1)
    up = (x > prev * (1 + SPIKE)) & (x > nxt * (1 + SPIKE))
    down = (x < prev * (1 - SPIKE)) & (x < nxt * (1 - SPIKE))
    return up | down | (x < FLOOR * x.median())


def hourly_load(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.Series]:
    """Hourly load of every system (UTC), with the hours flagged by ``bad_hours`` set to missing, and the count of
    flagged hours by system."""
    cols = {name: energy_charts_load(paths, cc) for name, cc in COUNTRIES.items()}
    eia = eia_load(paths["derived/eia930"])
    for name, ba in BALANCING_AUTHORITIES.items():
        cols[name] = eia[ba]
    df = pd.DataFrame(cols)[SYSTEMS]
    df = df[(df.index >= "2015-12-31") & (df.index < "2026-01-02")]
    flags = df.apply(bad_hours)
    return df.mask(flags), flags.sum()


def day_length(lat: float, days: pd.DatetimeIndex) -> np.ndarray:
    """Hours between sunrise and sunset at latitude ``lat`` (astronomical formula, no refraction)."""
    doy = days.dayofyear.to_numpy()
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    x = -np.tan(np.radians(lat)) * np.tan(decl)
    return 24 / np.pi * np.arccos(np.clip(x, -1, 1))


def local_hours(series: pd.Series, tz: str) -> pd.DataFrame:
    """A UTC hourly series as local date and hour of day."""
    idx = series.index.tz_localize("UTC").tz_convert(tz)
    return pd.DataFrame(
        {
            "date": idx.tz_localize(None).normalize(),
            "hour": idx.hour,
            "value": series.to_numpy(),
        }
    )


def holidays_of(system: str, days: pd.DatetimeIndex) -> np.ndarray:
    import holidays

    country = HOLIDAY_COUNTRY.get(system, "US")
    cal = holidays.country_holidays(country, years=range(days.year.min(), days.year.max() + 1))
    return np.array([d.date() in cal for d in days])


def daily(load: pd.DataFrame, temp: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """One row per system and local day: peak load and its hour, mean load, temperature, calendar."""
    rows = []
    for system in SYSTEMS:
        lh = local_hours(load[system], TZ[system])
        th = local_hours(temp[system], TZ[system])
        g = lh.groupby("date")
        peak_i = lh.loc[lh.value.fillna(-np.inf).groupby(lh.date).idxmax()]
        d = pd.DataFrame(
            {
                "peak": g.value.max(),
                "mean_load": g.value.mean(),
                "hours": g.value.count(),
            }
        )
        d["peak_hour"] = peak_i.set_index("date").hour
        tg = th.groupby("date").value
        d["t_mean"] = tg.mean()
        d["t_max"] = tg.max()
        d["t_min"] = tg.min()
        d = d[(d.index >= FIRST_DAY) & (d.index <= LAST_DAY)].copy()
        d["system"] = system
        w = weights[weights.system == system]
        lat = float(np.average([CELLS[c][0] for c in w.cell], weights=w.weight))
        d["day_length"] = day_length(lat, d.index)
        d["dow"] = d.index.dayofweek
        d["holiday"] = holidays_of(system, d.index)
        md = d.index.month * 100 + d.index.day
        d["christmas"] = (md >= 1224) | (md <= 101)
        d["lockdown"] = (d.index >= LOCKDOWN[0]) & (d.index <= LOCKDOWN[1])
        d["year"] = d.index.year
        rows.append(d)
    out = pd.concat(rows)
    out.index.name = "date"
    return out.reset_index()


def hourly_by_local_hour(load: pd.DataFrame) -> pd.DataFrame:
    """Load at each local hour of each day, for the hour-by-hour fits: rows system, date, hour, load."""
    parts = []
    for system in SYSTEMS:
        lh = local_hours(load[system], TZ[system])
        lh = lh[(lh.date >= FIRST_DAY) & (lh.date <= LAST_DAY)]
        lh = lh.groupby(["date", "hour"]).value.mean().reset_index()  # the repeated hour in autumn
        lh["system"] = system
        parts.append(lh)
    return pd.concat(parts, ignore_index=True).rename(columns={"value": "load"})
