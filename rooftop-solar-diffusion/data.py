"""Load the three sources and build the yearly adoption series the article fits.

Germany, Marktstammdatenregister extract (one row per unit, codes as published):
- a household rooftop unit is a unit on a building (kind 853) whose building use is household (use 713);
- a plug-in unit is a "balcony" unit (kind 2961);
- a unit is counted in the year of its commissioning month, whatever its status today (87,150 units are now
  permanently closed, but they were adopted); planned units have no commissioning month and are left out.

United States, Tracking the Sun:
- a residential system is one in segments RES, RES_SF or RES_MF that is not flagged as the expansion of an earlier
  system (expansion unknown counts as a new system);
- states enter the US series only if Tracking the Sun holds between 0.8 and 1.2 times the residential photovoltaic
  net-metering count the EIA-861 reports for the state at the end of every year from 2013 to 2025.

EIA-861 net metering: the residential photovoltaic count (headed Customers until 2020, Installations from 2021) of the
utility-level state sheet, summed by state. The sheets reported by third-party owners are not added: they appear to
overlap with the utility counts (California's Tracking the Sun total, which comes from interconnection records, is
close to the utility count alone).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "rooftop-solar-diffusion.json"
CACHE = HERE / ".cache"
DERIVED = HERE / "derived"

HOUSEHOLD_KIND, HOUSEHOLD_USE, PLUGIN_KIND = "853", "713", "2961"
RESIDENTIAL = ("RES", "RES_SF", "RES_MF")
FIRST_YEAR, LAST_YEAR = 2000, 2025
COVERAGE_YEARS = range(2013, 2026)
COVERAGE_BAND = (0.8, 1.2)
MASTR_COLUMNS = ["ags", "commissioned", "registered", "status", "kind", "use", "feed_in", "kw_net", "storage_on_site"]


def contract() -> dict:
    return json.loads(CONTRACT.read_text())


def month_index(s: pd.Series) -> pd.Series:
    """YYYY-MM as months since year 0 (missing stays missing)."""
    y = pd.to_numeric(s.str.slice(0, 4), errors="coerce")
    m = pd.to_numeric(s.str.slice(5, 7), errors="coerce")
    return (y * 12 + m - 1).astype("Int64")


def load_mastr(folder: Path | None = None) -> pd.DataFrame:
    folder = folder or CACHE / "mastr"
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False, usecols=MASTR_COLUMNS) for p in sorted(folder.glob("*.csv.gz"))]
    df = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame(
        {
            "kreis": df["ags"].str.slice(0, 5).replace("", None),
            "land": df["ags"].str.slice(0, 2).replace("", None),
            "cm": month_index(df["commissioned"]),
            "rm": month_index(df["registered"]),
            "status": df["status"],
            "kind": df["kind"],
            "use": df["use"],
            "feed_in": df["feed_in"],
            "kw": pd.to_numeric(df["kw_net"], errors="coerce"),
            "storage": df["storage_on_site"] == "1",
        }
    )
    out["year"] = (out["cm"] // 12).astype("Int64")
    return out


def load_tts(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path or DERIVED / "tts.parquet")
    df["year"] = df["date"].dt.year.astype("Int64")
    return df


def residential_tts(tts: pd.DataFrame) -> pd.DataFrame:
    keep = tts["segment"].isin(RESIDENTIAL) & ~tts["expansion"].fillna(False).astype(bool)
    return tts[keep]


def read_net_metering(book: bytes) -> pd.Series:
    """Residential photovoltaic net-metering count by state from one EIA-861 net-metering workbook."""
    xl = pd.ExcelFile(io.BytesIO(book))
    sheet = next(
        s
        for s in xl.sheet_names
        if s.lower().startswith(("states", "net_metering_states", "utility_level-states")) and "state level" not in s.lower()
    )
    raw = xl.parse(sheet, header=None, dtype=str).fillna("")
    field = next(i for i in range(10) if {"State", "Residential"} <= set(raw.iloc[i].astype(str).str.strip()))
    group = raw.iloc[field - 2].replace("", None).ffill().astype(str)
    sub = raw.iloc[field - 1].replace("", None).ffill().astype(str).str.strip()
    names = raw.iloc[field].astype(str).str.strip()
    cols = [
        j
        for j in range(raw.shape[1])
        if group[j].startswith("Photovoltaic") and sub[j] in ("Customers", "Installations") and names[j] == "Residential"
    ]
    if len(cols) != 1:
        raise ValueError(f"{sheet}: expected one residential photovoltaic count column, found {cols}")
    state_col = list(names).index("State")
    body = raw.iloc[field + 1 :]
    out = pd.DataFrame(
        {"state": body.iloc[:, state_col].astype(str).str.strip(), "n": pd.to_numeric(body.iloc[:, cols[0]], errors="coerce")}
    )
    out = out[out["state"].str.fullmatch(r"[A-Z]{2}")]
    return out.groupby("state")["n"].sum()


def load_eia(folder: Path | None = None) -> pd.DataFrame:
    folder = folder or CACHE / "eia"
    rows = []
    for z in sorted(folder.glob("f861*.zip")):
        year = int(re.search(r"f861(\d{4})", z.name).group(1))
        with zipfile.ZipFile(z) as zz:
            name = next(n for n in zz.namelist() if "net_metering" in n.lower())
            counts = read_net_metering(zz.read(name))
        rows += [{"state": s, "year": year, "eia": float(v)} for s, v in counts.items()]
    return pd.DataFrame(rows)


def yearly(years: pd.Series, first: int = FIRST_YEAR, last: int = LAST_YEAR) -> pd.Series:
    return years.dropna().astype(int).value_counts().reindex(range(first, last + 1), fill_value=0).sort_index()


def coverage(res: pd.DataFrame, eia: pd.DataFrame) -> pd.DataFrame:
    """Tracking the Sun's cumulative residential systems at the end of each year over the EIA-861 count, by state."""
    cum = res.groupby(["state", "year"], observed=True).size().unstack(fill_value=0)
    cum = cum.reindex(columns=range(int(res["year"].min()), LAST_YEAR + 1), fill_value=0).cumsum(axis=1)
    rows = []
    for (state, year), e in eia.set_index(["state", "year"])["eia"].items():
        t = float(cum.loc[state, year]) if state in cum.index else 0.0
        rows.append({"state": state, "year": year, "tts": t, "eia": e, "ratio": t / e if e > 0 else np.nan})
    return pd.DataFrame(rows)


def stable_states(cov: pd.DataFrame) -> list[str]:
    lo, hi = COVERAGE_BAND
    w = cov[cov["year"].isin(COVERAGE_YEARS)].pivot(index="state", columns="year", values="ratio")
    ok = w.notna().all(axis=1) & (w >= lo).all(axis=1) & (w <= hi).all(axis=1)
    return sorted(w.index[ok])
