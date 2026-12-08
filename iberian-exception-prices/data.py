"""Read the pinned files into tidy tables.

Prices are in euros per megawatt-hour (EUR/MWh), generation in terawatt-hours (TWh). Months are indexed by the first
day of the month. Nothing here chooses countries, periods or donors: that is in the analysis.

Two providers:

- Ember publishes day-ahead wholesale prices by country (daily and monthly averages) and monthly generation by source;
- the Spanish competition and markets authority (CNMC) publishes the components of the final price of electricity in
  Spain, month by month, including the cost of the gas price adjustment mechanism (the "Iberian exception"), and the
  hourly unit cost of that mechanism for the energy that was not exempt from paying it.
"""

from __future__ import annotations

import io
import re
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"

ENCODING = "cp1252"  # the CNMC text files are Windows-1252 (the euro sign is byte 0x80)
MONTH_ROW = re.compile(r"^\s*(\d{2})/(\d{4})\s*;")


# --------------------------------------------------------------------------------------------------------------------
# Ember
# --------------------------------------------------------------------------------------------------------------------


@cache
def prices() -> pd.DataFrame:
    """Monthly average day-ahead price by country, EUR/MWh, months x countries."""
    df = pd.read_csv(CACHE / "ember" / "european_wholesale_electricity_price_data_monthly.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.pivot(index="Date", columns="Country", values="Price (EUR/MWhe)").sort_index()


@cache
def daily_prices() -> pd.DataFrame:
    """Daily average day-ahead price by country, EUR/MWh, days x countries.

    Ember repeats a few clock-change days for Ireland and the United Kingdom; the repeated rows are averaged.
    """
    df = pd.read_csv(CACHE / "ember" / "european_wholesale_electricity_price_data_daily.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.pivot_table(index="Date", columns="Country", values="Price (EUR/MWhe)", aggfunc="mean").sort_index()


@cache
def generation() -> pd.DataFrame:
    """Ember monthly electricity data for countries, long: area, month, source, TWh."""
    df = pd.read_csv(
        CACHE / "ember" / "release_generation_monthly_global.csv",
        usecols=["Area", "Date", "Area type", "Electricity source", "Generation (TWh)"],
    )
    df = df[df["Area type"].eq("Country or economy")]
    return pd.DataFrame(
        {
            "area": df["Area"],
            "month": pd.to_datetime(df["Date"]),
            "source": df["Electricity source"],
            "twh": df["Generation (TWh)"],
        }
    ).reset_index(drop=True)


def generation_wide(source: str) -> pd.DataFrame:
    """One source (for example Gas, Hydro, Net imports, Demand, Total generation), TWh, months x countries."""
    g = generation()
    return g[g["source"].eq(source)].pivot(index="month", columns="area", values="twh").sort_index()


# --------------------------------------------------------------------------------------------------------------------
# CNMC: components of the final price (Definitivos_YYYY.zip -> C5_YYYYMM.zip -> PFMMESES_TOD_YYYYMM.zip -> text)
# --------------------------------------------------------------------------------------------------------------------

# Column names by keyword. The files changed their layout in November 2022: the mechanism's cost moved from a column
# called "Mecanismo ajuste coste producción" to "Liquidación otros conceptos (Mecanismo ajuste)", further right.
COLUMNS = {
    "energy_mwh": lambda h: h.startswith("Energía final"),
    "day_ahead": lambda h: h.startswith("Mercado diario"),
    "intraday": lambda h: h.startswith("Mercado intradiario"),
    "adjustment": lambda h: "Mecanismo ajuste" in h,
    "total": lambda h: h.startswith("Total"),
}


def clean(cell: str) -> str:
    """Header cell with its line breaks and repeated spaces collapsed."""
    return re.sub(r"\s+", " ", cell).strip()


def monthly_components(text: str) -> pd.DataFrame:
    """Parse one PFM_MESES text file: one row per month, columns chosen by header keyword.

    The header starts at the line beginning with "Periodo" and runs, across line breaks inside its cells, up to the
    first data row ("MM/YYYY;..."). A missing mechanism column (months before June 2022) is read as zero.
    """
    lines = text.replace("\r", "").split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("Periodo"))
    first = next(i for i in range(start, len(lines)) if MONTH_ROW.match(lines[i]))
    header = [clean(c) for c in " ".join(lines[start:first]).split(";")]
    rows = []
    for line in lines[first:]:
        m = MONTH_ROW.match(line)
        if not m:
            continue
        cells = line.split(";")
        if len(cells) != len(header):
            raise ValueError(f"row has {len(cells)} cells, header has {len(header)}: {line!r}")
        row = {"month": pd.Timestamp(int(m.group(2)), int(m.group(1)), 1)}
        for name, test in COLUMNS.items():
            hits = [i for i, h in enumerate(header) if test(h)]
            if len(hits) > 1:
                raise ValueError(f"several columns match {name}: {[header[i] for i in hits]}")
            value = cells[hits[0]].strip() if hits else ""
            row[name] = float(value) if value else (0.0 if name == "adjustment" else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


def _inner_text(archive: zipfile.ZipFile, prefix: str) -> str | None:
    """Text member (no .htm or .xls) of the zip whose name starts with prefix, inside archive; None if absent."""
    names = [n for n in archive.namelist() if Path(n).name.startswith(prefix) and n.lower().endswith(".zip")]
    if not names:
        return None
    if len(names) > 1:
        raise ValueError(f"several members start with {prefix}: {names}")
    with zipfile.ZipFile(io.BytesIO(archive.read(names[0]))) as inner:
        texts = [n for n in inner.namelist() if not n.lower().endswith((".htm", ".html", ".xls"))]
        if len(texts) != 1:
            raise ValueError(f"expected one text file in {names[0]}, found {texts}")
        return inner.read(texts[0]).decode(ENCODING)


def final_price_components(path: Path) -> pd.DataFrame:
    """Monthly components of the final price for all consumers (TOD) from one Definitivos_YYYY.zip."""
    parts = []
    with zipfile.ZipFile(path) as outer:
        for name in sorted(n for n in outer.namelist() if re.fullmatch(r"C5_\d{6}\.zip", Path(n).name)):
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as month:
                text = _inner_text(month, "PFMMESES_TOD")
            if text is None:
                raise ValueError(f"{name} has no PFMMESES_TOD file")
            parts.append(monthly_components(text))
    return pd.concat(parts).sort_index()


@cache
def cnmc_components() -> pd.DataFrame:
    """Monthly components of the final price in Spain, all consumers, 2022-2023 (EUR/MWh, energy in MWh)."""
    out = pd.concat([final_price_components(CACHE / "cnmc" / f"Definitivos_{y}.zip") for y in (2022, 2023)])
    if out.index.duplicated().any():
        raise ValueError("a month appears twice in the CNMC files")
    return out


def hourly_cost(raw: bytes) -> pd.DataFrame:
    """Tab-separated hourly file: day (DD/MM/YYYY), hour of the day, unit cost with a decimal comma."""
    df = pd.read_csv(io.BytesIO(raw), sep="\t", decimal=",", encoding=ENCODING)
    df.columns = ["day", "hour", "cost"]
    df["day"] = pd.to_datetime(df["day"], format="%d/%m/%Y")
    return df


@cache
def non_exempt_cost() -> pd.DataFrame:
    """Hourly unit cost of the mechanism borne by non-exempt energy, EUR/MWh, as published (2022 and January 2023)."""
    parts = []
    for year in (2022, 2023):
        with zipfile.ZipFile(CACHE / "cnmc" / f"coste_ajuste_no_exenta_{year}.zip") as z:
            texts = [n for n in z.namelist() if n.lower().endswith(".txt")]
            if len(texts) != 1:
                raise ValueError(f"expected one text file in the {year} archive, found {texts}")
            parts.append(hourly_cost(z.read(texts[0])))
    return pd.concat(parts, ignore_index=True)


def non_exempt_monthly() -> pd.DataFrame:
    """Simple mean over the published hours, and the number of hours and days behind it, by month."""
    h = non_exempt_cost()
    g = h.groupby(h["day"].dt.to_period("M"))
    out = pd.DataFrame({"cost": g["cost"].mean(), "hours": g.size(), "days": g["day"].nunique()})
    out.index = out.index.to_timestamp()
    return out
