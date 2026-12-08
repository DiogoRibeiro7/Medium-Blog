"""Read the pinned files into tidy panels.

Every reader returns a long DataFrame with plain column names. Emissions are in million tonnes of CO2 (Mt), generation
and sales in terawatt-hours (TWh). Nothing here chooses units, donors or periods: that is in the analysis.
"""

from __future__ import annotations

import json
import warnings
from functools import cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"

# US states that ever joined the Regional Greenhouse Gas Initiative, with the years they took part.
RGGI_ALWAYS = ["CT", "DE", "MA", "MD", "ME", "NH", "NY", "RI", "VT"]
RGGI_YEARS = {s: range(2009, 2100) for s in RGGI_ALWAYS} | {
    "NJ": [2009, 2010, 2011, *range(2020, 2100)],
    "VA": [2021, 2022, 2023],
}

# Eurostat geography codes and Ember area names of the European countries used here.
EU_NAMES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "HR": "Croatia", "CY": "Cyprus", "CZ": "Czechia", "DK": "Denmark",
    "EE": "Estonia", "FI": "Finland", "FR": "France", "DE": "Germany", "EL": "Greece", "HU": "Hungary", "IE": "Ireland",
    "IT": "Italy", "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "MT": "Malta", "NL": "Netherlands", "PL": "Poland",
    "PT": "Portugal", "RO": "Romania", "SK": "Slovakia", "SI": "Slovenia", "ES": "Spain", "SE": "Sweden", "NO": "Norway",
    "CH": "Switzerland", "IS": "Iceland", "TR": "Türkiye", "UK": "United Kingdom",
}  # fmt: skip


def _excel(path: Path, **kw) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # openpyxl cannot parse some print headers; harmless
        return pd.read_excel(path, **kw)


@cache
def us_emissions() -> pd.DataFrame:
    """Power-sector CO2 by state and year (EIA estimates), Mt, with coal and gas parts."""
    df = _excel(CACHE / "eia" / "emission_annual.xlsx", sheet_name="State Emissions")
    df.columns = ["year", "state", "producer", "source", "co2", "so2", "nox"]
    df = df[df["producer"].eq("Total Electric Power Industry")]
    wide = df.pivot_table(index=["state", "year"], columns="source", values="co2", aggfunc="sum").fillna(0.0) / 1e6
    out = pd.DataFrame({"co2": wide["All Sources"], "co2_coal": wide["Coal"], "co2_gas": wide["Natural Gas"]}).reset_index()
    out["year"] = out["year"].astype(int)
    return out[out["state"].str.fullmatch(r"[A-Z]{2}")].reset_index(drop=True)


@cache
def us_generation() -> pd.DataFrame:
    """Net generation by state, year and energy source, TWh (total electric power industry)."""
    df = _excel(CACHE / "eia" / "annual_generation_state.xlsx", header=1)
    df.columns = ["year", "state", "producer", "source", "mwh"]
    df = df[df["producer"].eq("Total Electric Power Industry") & df["state"].astype(str).str.fullmatch(r"[A-Z]{2}")]
    df = df.assign(year=df["year"].astype(int), twh=pd.to_numeric(df["mwh"], errors="coerce") / 1e6)
    return df.groupby(["state", "year", "source"], as_index=False)["twh"].sum()


def us_mix() -> pd.DataFrame:
    """Total generation and the coal and gas shares by state and year."""
    g = us_generation().pivot_table(index=["state", "year"], columns="source", values="twh", aggfunc="sum").fillna(0.0)
    out = pd.DataFrame({"gen": g["Total"], "coal_share": g["Coal"] / g["Total"], "gas_share": g["Natural Gas"] / g["Total"]})
    return out.reset_index()


def total_sales_column(sector: pd.Series, measure: pd.Series) -> int:
    """Position of the TOTAL / Sales column in an HS861 sheet, whose sector names fill only the first column of a block."""
    sector = sector.ffill()
    for i, (a, b) in enumerate(zip(sector, measure, strict=True)):
        if a == "TOTAL" and b == "Sales":
            return i
    raise ValueError("no TOTAL / Sales column in this sheet")


@cache
def us_sales() -> pd.DataFrame:
    """Retail sales of electricity, all sectors, by state and year, TWh (Form EIA-861)."""
    parts = []
    for name in ("hs861_1990_2009.xlsx", "hs861_2010_2025.xlsx"):
        raw = _excel(CACHE / "eia" / name, sheet_name="Total Electric Industry", header=None)
        col = total_sales_column(raw.iloc[0], raw.iloc[1])
        body = raw.iloc[3:, [0, 1, col]].copy()
        body.columns = ["year", "state", "mwh"]
        body["year"] = pd.to_numeric(body["year"], errors="coerce")
        body = body.dropna(subset=["year"])
        parts.append(body)
    df = pd.concat(parts)
    df = df[df["state"].astype(str).str.fullmatch(r"[A-Z]{2}") & df["state"].ne("US")]
    return pd.DataFrame(
        {"state": df["state"], "year": df["year"].astype(int), "sales": pd.to_numeric(df["mwh"]) / 1e6}
    ).reset_index(drop=True)


@cache
def uk_power_co2() -> pd.Series:
    """UK CO2 from inventory category 1.A.1.a (public electricity and heat production), Mt, by year (DESNZ)."""
    df = _excel(
        CACHE / "desnz" / "final-greenhouse-gas-emissions-2024-by-source-datasets.xlsx",
        sheet_name="UK_by_source",
        usecols=["GHG", "CRT category", "Year", "Emissions (MtCO2e)"],
    )
    df = df[df["GHG"].eq("CO2") & df["CRT category"].astype(str).str.startswith("1A1a")]
    s = df.groupby(df["Year"].astype(int))["Emissions (MtCO2e)"].sum()
    s.index.name = "year"
    return s.rename("UK")


def jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-empty cell, one column per dimension."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ids, sizes = d["id"], d["size"]
    labels = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda kv: kv[1]) for k in ids]
    rows = []
    for flat, value in d["value"].items():
        rest, pos = int(flat), []
        for size in reversed(sizes):
            rest, p = divmod(rest, size)
            pos.append(p)
        pos.reverse()
        rows.append([labels[i][p][0] for i, p in enumerate(pos)] + [value])
    return pd.DataFrame(rows, columns=[*ids, "value"])


@cache
def eu_power_co2() -> pd.DataFrame:
    """CO2 from category 1.A.1.a by country and year, Mt (Eurostat env_air_gge), one column per geography code."""
    df = jsonstat(CACHE / "eurostat" / "env_air_gge_crf1a1a_co2.json")
    wide = df.assign(year=df["time"].astype(int)).pivot(index="year", columns="geo", values="value")
    return wide.sort_index()


def europe_power_co2() -> pd.DataFrame:
    """Eurostat countries plus the UK (DESNZ), same inventory category and submission year, Mt, 1990-2024."""
    return eu_power_co2().join(uk_power_co2(), how="inner")


@cache
def ember() -> pd.DataFrame:
    """Ember yearly data for the European countries, long format."""
    df = pd.read_csv(CACHE / "ember" / "release_generation_yearly_global.csv", low_memory=False)
    names = {v: k for k, v in EU_NAMES.items()}
    df = df[df["Area"].isin(names)]
    return pd.DataFrame(
        {
            "geo": df["Area"].map(names),
            "year": df["Year"].astype(int),
            "source": df["Electricity source"],
            "twh": df["Generation (TWh)"],
            "mt": df["Emissions (MtCO2e)"],
        }
    ).reset_index(drop=True)


def ember_mix() -> pd.DataFrame:
    """Generation, demand, net imports, coal and gas shares and lifecycle emissions by European country and year."""
    e = ember()
    g = e.pivot_table(index=["geo", "year"], columns="source", values="twh", aggfunc="sum")
    m = e.pivot_table(index=["geo", "year"], columns="source", values="mt", aggfunc="sum")
    out = pd.DataFrame(
        {
            "gen": g["Total generation"],
            "demand": g["Demand"],
            "net_imports": g["Net imports"],
            "coal_share": g["Coal"] / g["Total generation"],
            "gas_share": g["Gas"] / g["Total generation"],
            "lifecycle_mt": m["Total generation"],
        }
    )
    return out.reset_index()
