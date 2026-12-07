"""Readers for the four pinned inputs. Each returns plain pandas objects with explicit units.

Nothing here computes a result. Every reader keeps the provider's codes and drops nothing silently: missing
values stay missing, AMECO forecasts (2026-2028) are cut explicitly, and an OECD zero is read as missing because a
zero percentage is not a ratio.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LAST_OUTTURN = 2025  # AMECO autumn 2026: 2026 to 2028 are Commission forecasts.

# AMECO series used: name -> (code, transformation.aggregation.unit.reference). Unit 0 is national currency.
AMECO_SERIES = {
    "prod": ("RVGDE", "1.1.0.0"),  # real GDP per person employed, 2015 reference levels
    "ls": ("ALCD0", "1.0.0.0"),  # adjusted wage share, % of GDP at current market prices
    "py": ("PVGD", "3.1.0.0"),  # GDP deflator, 2020 = 100
    "pc": ("PCPH", "3.1.0.0"),  # private consumption deflator, 2020 = 100
    "cpi": ("ZCPIN", "3.0.0.0"),  # national consumer price index, 2020 = 100
    "ukct": ("UKCT", "1.0.0.0"),  # consumption of fixed capital, total economy, current prices
    "gdp": ("UVGD", "1.0.0.0"),  # GDP at current market prices
    "rwc": ("RWCDC", "3.1.0.0"),  # real compensation per employee, private consumption deflator (identity check)
    "wsh": ("UWSH", "1.0.0.0"),  # gross wages and salaries received by households
    "wch": ("UWCH", "1.0.0.0"),  # compensation of employees received by households
    "employment": ("NETN", "1.0.0.0"),  # persons employed, total economy, thousands
    "employees": ("NWTD", "1.0.0.0"),  # employees, all domestic industries, thousands
}
# AMECO country codes that differ from ISO 3166 alpha-3 (used by the OECD and the World Bank).
AMECO_TO_ISO = {"ROM": "ROU"}
AMECO_AGGREGATES = {"EU27": "European Union (27)", "EA20": "Euro area (20)"}

WDI_CODES = {
    "py": "NY.GDP.DEFL.ZS",
    "c_cur": "NE.CON.PRVT.CN",
    "c_con": "NE.CON.PRVT.KN",
    "cpi": "FP.CPI.TOTL",
    "prod_ppp": "SL.GDP.PCAP.EM.KD",
}


def ameco(path: Path | None = None) -> dict[str, pd.DataFrame]:
    """AMECO series as {name: DataFrame(country x year)}, years 1960 to LAST_OUTTURN."""
    path = path or DATA / "ameco" / "ameco0.zip"
    wanted = {code: (name, mid) for name, (code, mid) in AMECO_SERIES.items()}
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in AMECO_SERIES}
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            raw = z.read(member).decode("latin-1")
            df = pd.read_csv(io.StringIO(raw), sep=";", dtype=str, keep_default_na=False)
            df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
            parts = df["CODE"].str.split(".")
            df["var"] = parts.str[-1]
            df["mid"] = parts.str[1:-1].str.join(".")
            df["ctry"] = parts.str[0]
            for code, (name, mid) in wanted.items():
                sel = df[(df["var"] == code) & (df["mid"] == mid)]
                if len(sel):
                    frames[name].append(sel)
    years = [str(y) for y in range(1960, LAST_OUTTURN + 1)]
    out: dict[str, pd.DataFrame] = {}
    for name, parts_ in frames.items():
        if not parts_:
            raise ValueError(f"AMECO series not found: {name}")
        df = pd.concat(parts_).drop_duplicates("CODE")
        if df["ctry"].duplicated().any():
            raise ValueError(f"Duplicate country rows for {name}")
        values = df.set_index("ctry")[years].apply(lambda col: pd.to_numeric(col.str.strip().replace({"NA": "", "": None}), errors="coerce"))
        values.columns = values.columns.astype(int)
        out[name] = values.astype(float)
    out["ls"] = out["ls"] / 100.0
    return out


def median_to_mean(path: Path | None = None) -> pd.Series:
    """Median-to-mean earnings ratio of full-time employees, indexed by (ISO3, year).

    MIN2AVE gives the minimum wage as a percentage of the mean (MEAN) and of the median (MEDIAN). Same numerator,
    so MEAN / MEDIAN = median / mean.
    """
    path = path or DATA / "oecd" / "min2ave.csv"
    df = pd.read_csv(path, encoding="utf-8-sig")
    if set(df["MEASURE"]) != {"MR_WG_FT"} or set(df["AGGREGATION_OPERATION"]) != {"MEAN", "MEDIAN"}:
        raise ValueError("Unexpected MIN2AVE content")
    df["OBS_VALUE"] = df["OBS_VALUE"].where(df["OBS_VALUE"] > 0)
    wide = df.pivot_table(index=["REF_AREA", "TIME_PERIOD"], columns="AGGREGATION_OPERATION", values="OBS_VALUE", aggfunc="first")
    ratio = (wide["MEAN"] / wide["MEDIAN"]).dropna()
    ratio.index = ratio.index.set_names(["iso", "year"])
    return ratio.rename("median_to_mean")


def wdi(path: Path | None = None) -> dict[str, pd.DataFrame]:
    """WDI indicators as {name: DataFrame(ISO3 x year)} for economies with an ISO3 code; also the stamp."""
    folder = path or DATA / "wdi"
    out: dict[str, pd.DataFrame] = {}
    stamps = set()
    for name, code in WDI_CODES.items():
        header, rows = json.loads((folder / f"{code}.json").read_text())
        stamps.add(header["lastupdated"])
        recs = [(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows if len(r["countryiso3code"]) == 3]
        df = pd.DataFrame(recs, columns=["iso", "year", "v"])
        if df.duplicated(["iso", "year"]).any():
            raise ValueError(f"Duplicate WDI keys in {code}")
        out[name] = df.pivot(index="iso", columns="year", values="v").astype(float)
    if len(stamps) != 1:
        raise ValueError(f"WDI indicators from different releases: {stamps}")
    out["pc"] = out["c_cur"] / out["c_con"]
    out["pc"] = out["pc"].where(np.isfinite(out["pc"]))
    return out


def pwt(path: Path | None = None) -> pd.DataFrame:
    """Penn World Table 10.01: isocode, country, year, labsh, rgdpna, emp."""
    import rdata

    path = path or DATA / "pwt" / "pwt10.01.rda"
    df = rdata.read_rda(str(path))["pwt10.01"]
    df = pd.DataFrame(df)[["isocode", "country", "year", "labsh", "rgdpna", "emp"]].copy()
    df["isocode"] = df["isocode"].astype(str)
    df["country"] = df["country"].astype(str)
    df["year"] = df["year"].astype(int)
    return df.sort_values(["isocode", "year"]).reset_index(drop=True)
