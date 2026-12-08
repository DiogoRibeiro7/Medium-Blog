"""Read the pinned Masselot and Gasparrini (2023) files from data/ into arrays.

* ``coefs.csv``: five B-spline coefficients per city and age group (20-44, 45-64, 65-74, 75-84, 85+).
* ``metadata.csv``: city name, country, region, population and life expectancy by age.
* ``results.zip`` / ``cityage.csv``: the authors' health impact assessment per city and age group, which
  gives the minimum mortality temperature, the annual deaths and the published heat and cold excess deaths
  used here to check the reconstruction.
* ``additional_data.zip`` / ``era5series.csv``: daily ERA5-Land mean temperature for every city, 1990-2019.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "masselot-gasparrini-2023-eu-city-erf"
AGE_GROUPS = ("20-44", "45-64", "65-74", "75-84", "85+")
# Lower bound of each age group, for life expectancy at the group's mean age of death.
LIFEXP_AGES = np.arange(20, 90, 5)


@dataclass(frozen=True)
class Inputs:
    codes: list[str]
    meta: pd.DataFrame  # one row per city, indexed by URAU_CODE
    cityage: pd.DataFrame  # one row per city and age group, published results
    coefs: np.ndarray  # (n_city, n_age, 5)
    temps: np.ndarray  # (n_city, n_days), float64
    dates: pd.DatetimeIndex
    deaths: np.ndarray  # (n_city, n_age) annual deaths
    mmt: np.ndarray  # (n_city, n_age) published minimum mortality temperature
    yll_per_death: np.ndarray  # (n_city, n_age) remaining life expectancy at the mean age of death


def remaining_life(meta_row: pd.Series, age: float) -> float:
    """Life expectancy at ``age``, linear between the five-year values of the metadata (85+ held flat)."""
    values = np.array([meta_row[f"lifexp_{a:02d}"] for a in LIFEXP_AGES], dtype=float)
    return float(np.interp(age, LIFEXP_AGES, values))


def load(data: Path = DATA) -> Inputs:
    meta = pd.read_csv(data / "metadata.csv").set_index("URAU_CODE")
    with zipfile.ZipFile(data / "results.zip") as z, z.open("cityage.csv") as f:
        cityage = pd.read_csv(f)
    coefs_df = pd.read_csv(data / "coefs.csv")
    with zipfile.ZipFile(data / "additional_data.zip") as z, z.open("era5series.csv") as f:
        era5 = pd.read_csv(f, dtype={"URAU_CODE": str, "era5landtmean": float})
    era5["date"] = pd.to_datetime(era5["date"])
    era5 = era5.sort_values(["URAU_CODE", "date"])

    codes = sorted(meta.index)
    wide = era5.pivot(index="URAU_CODE", columns="date", values="era5landtmean").loc[codes]
    if wide.isna().any().any():
        raise ValueError("missing daily temperatures")
    temps = wide.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(wide.columns)

    coefs_df["agegroup"] = pd.Categorical(coefs_df["agegroup"], AGE_GROUPS, ordered=True)
    coefs_df = coefs_df.sort_values(["URAU_CODE", "agegroup"])
    coefs = coefs_df[[f"b{i}" for i in range(1, 6)]].to_numpy().reshape(len(codes), len(AGE_GROUPS), 5)
    if list(coefs_df["URAU_CODE"].unique()) != codes:
        raise ValueError("coefficient cities do not match the metadata")

    cityage["agegroup"] = pd.Categorical(cityage["agegroup"], AGE_GROUPS, ordered=True)
    cityage = cityage.sort_values(["URAU_CODE", "agegroup"]).reset_index(drop=True)
    if list(cityage["URAU_CODE"].unique()) != codes:
        raise ValueError("published results do not match the metadata")
    deaths = cityage["death"].to_numpy().reshape(len(codes), len(AGE_GROUPS))
    mmt = cityage["mmt"].to_numpy().reshape(len(codes), len(AGE_GROUPS))
    yll = np.array([remaining_life(meta.loc[c], a) for c, a in zip(cityage["URAU_CODE"], cityage["age"], strict=True)]).reshape(
        len(codes), len(AGE_GROUPS)
    )
    return Inputs(codes, meta.loc[codes], cityage, coefs, temps, dates, deaths, mmt, yll)
