"""Read the Eurostat JSON-stat responses and build one row per country.

Every indicator is taken as published; the only arithmetic here is choosing the year (or averaging a few years for
the noisy ones, homicide and net migration, and ten years for the weather-driven degree days) and dividing foreign
tourist nights by population. ``COUNTRIES`` is the EU 27 plus Norway, Switzerland and Iceland.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

COUNTRIES = "BE BG CZ DK DE EE IE EL ES FR HR IT CY LV LT LU HU MT NL AT PL PT RO SI SK FI SE NO CH IS".split()
EU = "EU27_2020"
NAMES = {
    "BE": "Belgium", "BG": "Bulgaria", "CZ": "Czechia", "DK": "Denmark", "DE": "Germany", "EE": "Estonia",
    "IE": "Ireland", "EL": "Greece", "ES": "Spain", "FR": "France", "HR": "Croatia", "IT": "Italy", "CY": "Cyprus",
    "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "HU": "Hungary", "MT": "Malta", "NL": "Netherlands",
    "AT": "Austria", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SI": "Slovenia", "SK": "Slovakia",
    "FI": "Finland", "SE": "Sweden", "NO": "Norway", "CH": "Switzerland", "IS": "Iceland", EU: "EU 27",
}  # fmt: skip


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per observation."""
    js = json.loads(Path(path).read_text())
    ids, size = js["id"], js["size"]
    labels = [sorted(js["dimension"][d]["category"]["index"].items(), key=lambda kv: kv[1]) for d in ids]
    rows = []
    for flat, value in js["value"].items():
        i = int(flat)
        coords = []
        for s in reversed(size):
            coords.append(i % s)
            i //= s
        coords.reverse()
        row = {d: labels[k][coords[k]][0] for k, d in enumerate(ids)}
        row["value"] = value
        rows.append(row)
    df = pd.DataFrame(rows)
    df["time"] = df["time"].astype(int)
    return df


def load(name: str) -> pd.DataFrame:
    return read_jsonstat(DATA / f"{name}.json")


def at_year(df: pd.DataFrame, year: int) -> pd.Series:
    return df[df["time"] == year].set_index("geo")["value"]


def latest(df: pd.DataFrame, min_year: int) -> tuple[pd.Series, pd.Series]:
    """Latest value per country from ``min_year`` on, and the year it refers to."""
    d = df[df["time"] >= min_year].sort_values("time").groupby("geo").last()
    return d["value"], d["time"]


def mean_over(df: pd.DataFrame, first: int, last: int, min_obs: int) -> pd.Series:
    d = df[(df["time"] >= first) & (df["time"] <= last)].groupby("geo")["value"]
    m, n = d.mean(), d.count()
    return m[n >= min_obs]


def build() -> tuple[pd.DataFrame, dict]:
    """Return the country table (index: geo codes, EU aggregate included where Eurostat publishes it) and notes."""
    notes: dict = {}
    t = {}

    p = load("prc_ppp_ind")

    def ppp(item: str, cat: str) -> pd.Series:
        return at_year(p[(p["na_item"] == item) & (p["ppp_cat"] == cat)], 2024)

    t["gdp_pc"] = ppp("VI_PPS_EU27_2020_HAB", "GDP")
    t["aic_pc"] = ppp("VI_PPS_EU27_2020_HAB", "A01")
    t["pli"] = ppp("PLI_EU27_2020", "A01")
    t["pli_restaurants"] = ppp("PLI_EU27_2020", "A0111")
    t["pli_housing"] = ppp("PLI_EU27_2020", "A0104")

    t["median_income"], notes["median_income_year"] = latest(load("ilc_di03"), 2023)

    t["life_exp"] = at_year(load("demo_mlexpec"), 2024)
    h = load("hlth_hlye")
    t["healthy_years"] = at_year(h[h["hlth_hle"] == "HLY_Y0"], 2024)

    t["homicide"] = mean_over(load("crim_off_cat"), 2019, 2024, 3)
    t["crime_area"], notes["crime_area_year"] = latest(load("ilc_mddw03"), 2020)

    dd = load("nrg_chdd_a")
    last_dd = int(dd[dd["geo"] == "PT"]["time"].max())
    first_dd = last_dd - 9
    notes["degree_days_years"] = (first_dd, last_dd)
    hdd = mean_over(dd[dd["indic_nrg"] == "HDD"], first_dd, last_dd, 10)
    cdd = mean_over(dd[dd["indic_nrg"] == "CDD"], first_dd, last_dd, 10)
    t["hdd"], t["cdd"] = hdd, cdd
    t["degree_days"] = hdd + cdd

    t["pm25_deaths"] = at_year(load("sdg_11_52"), 2023)

    ls = load("ilc_pw01")
    t["life_sat"], notes["life_sat_year"] = latest(ls, 2024)
    t["life_sat_2013"] = at_year(ls, 2013)
    t["trust"], notes["trust_year"] = latest(load("ilc_pw03"), 2024)

    g = load("demo_gind")
    t["net_migration"] = mean_over(g[g["indic_de"] == "CNMIGRATRT"], 2019, 2024, 5)
    pop = at_year(g[g["indic_de"] == "JAN"], 2024)
    tour = load("tour_occ_ninat")
    t["foreign_nights_pc"] = at_year(tour[tour["c_resid"] == "FOR"], 2024) / pop

    r = load("nrg_ind_ren")
    t["renewable_electricity"] = at_year(r[r["nrg_bal"] == "REN_ELC"], 2024)

    table = pd.DataFrame(t).reindex(COUNTRIES + [EU])
    table.index.name = "geo"
    return table, notes


# How each indicator enters a score: +1 if more is better, -1 if less is better; and whether to take logs first
# (for ratio-scale measures whose spread is driven by a few large values).
DIRECTION = {
    "gdp_pc": 1, "aic_pc": 1, "median_income": 1, "pli": -1, "pli_restaurants": -1, "pli_housing": -1,
    "life_exp": 1, "healthy_years": 1, "homicide": -1, "crime_area": -1, "degree_days": -1, "hdd": -1,
    "pm25_deaths": -1, "life_sat": 1, "trust": 1, "net_migration": 1, "foreign_nights_pc": 1,
    "renewable_electricity": 1,
}  # fmt: skip
LOGGED = {"gdp_pc", "aic_pc", "median_income", "pli", "pli_restaurants", "pli_housing", "homicide", "pm25_deaths"}


def rank_of(table: pd.DataFrame, col: str, geo: str = "PT") -> tuple[int, int]:
    """Rank of ``geo`` among the 30 countries on ``col`` (1 = best), and how many countries have the indicator."""
    s = table.loc[COUNTRIES, col].dropna() * DIRECTION[col]
    r = s.rank(ascending=False, method="min")
    return int(r[geo]), int(s.size)


def scores(table: pd.DataFrame, cols: list[str], method: str = "z") -> pd.DataFrame:
    """Standardised, sign-aligned indicators for the countries that have all ``cols`` (higher is better)."""
    x = table.loc[COUNTRIES, cols].dropna().astype(float).copy()
    for c in cols:
        if c in LOGGED:
            x[c] = np.log(x[c].clip(lower=0.1))
        x[c] = x[c] * DIRECTION[c]
    if method == "z":
        return (x - x.mean()) / x.std(ddof=1)
    if method == "minmax":
        return (x - x.min()) / (x.max() - x.min())
    if method == "rank":
        return x.rank(pct=True)
    raise ValueError(method)
