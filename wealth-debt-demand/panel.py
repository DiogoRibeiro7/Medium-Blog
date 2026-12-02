"""Read the pinned inputs into tidy tables.

Four registry datasets:

* ``ecb-distributional-wealth-accounts-2026-12-01``: the ECB Distributional Wealth Accounts, household net wealth and
  its components by wealth group, euro area (EA21 at fixed composition, code I10) and reporting countries, quarterly
  from 2009-Q1.
* ``oecd-household-distribution-sector-debt-2026-12-01``: the OECD financial dashboard (debt and net lending by
  sector, % of GDP), the distributional household accounts by income quintile, and the wealth distribution database.
* ``eurostat-income-consumption-wealth-2026-12-01``: Eurostat's joint distribution of income, consumption and wealth
  (propensity to consume by income quintile, shares of net wealth by wealth group), 2010, 2015, 2020.
* ``ec-ameco-autumn-2026-2026-11-27``: the AMECO bulk file (adjusted wage share, GDP, private consumption).
"""

from __future__ import annotations

import io
import json
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ECB = DATA / "ecb-distributional-wealth-accounts-2026-12-01" / "raw"
OECD = DATA / "oecd-household-distribution-sector-debt-2026-12-01" / "raw"
ICW = DATA / "eurostat-income-consumption-wealth-2026-12-01" / "raw"
AMECO = DATA / "ec-ameco-autumn-2026-2026-11-27" / "raw" / "ameco0.zip"

# OECD members in the euro area (ISO3), with their ECB/Eurostat two-letter codes.
EA_OECD = {
    "AUT": "AT", "BEL": "BE", "DEU": "DE", "ESP": "ES", "EST": "EE", "FIN": "FI", "FRA": "FR", "GRC": "GR", "IRL": "IE",
    "ITA": "IT", "LTU": "LT", "LUX": "LU", "LVA": "LV", "NLD": "NL", "PRT": "PT", "SVK": "SK", "SVN": "SI",
}  # fmt: skip
NAMES = {
    "AT": "Austria", "BE": "Belgium", "CY": "Cyprus", "DE": "Germany", "EE": "Estonia", "ES": "Spain", "FI": "Finland",
    "FR": "France", "GR": "Greece", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland", "IT": "Italy", "LT": "Lithuania",
    "LU": "Luxembourg", "LV": "Latvia", "MT": "Malta", "NL": "Netherlands", "PT": "Portugal", "SI": "Slovenia",
    "SK": "Slovakia", "I10": "Euro area (21)", "I9": "Euro area (20)", "US": "United States",
}  # fmt: skip


# ECB distributional wealth accounts ------------------------------------------------------------------------------
@cache
def dwa() -> pd.DataFrame:
    """Long table: area, entry, instrument, group, unit, quarter (period string), value (EUR millions or percent)."""
    t = pd.read_csv(ECB / "dwa.csv", dtype=str)
    t["value"] = pd.to_numeric(t["OBS_VALUE"])
    t = t.rename(columns={"REF_AREA": "area", "ACCOUNT_ENTRY": "entry", "INSTR_ASSET": "instr", "DWA_GRP": "group",
                          "UNIT_MEASURE": "unit", "TIME_PERIOD": "period"})  # fmt: skip
    return t[["area", "entry", "instr", "group", "unit", "period", "value"]]


def wealth_shares(area: str) -> pd.DataFrame:
    """Shares of net wealth (%) held by the bottom 50%, top 10% and top 5%, by quarter."""
    t = dwa()
    t = t[(t["area"] == area) & (t["instr"] == "NWA") & (t["unit"] == "PT")]
    return t.pivot_table(index="period", columns="group", values="value")


def holdings(area: str, instr: str, entry: str = "A") -> pd.DataFrame:
    """Holdings of one instrument in EUR millions by wealth group (B50, D6..D10), by quarter."""
    t = dwa()
    t = t[(t["area"] == area) & (t["instr"] == instr) & (t["entry"] == entry) & (t["unit"] == "EUR")]
    return t.pivot_table(index="period", columns="group", values="value")


# OECD ---------------------------------------------------------------------------------------------------------------
@cache
def dashboard() -> pd.DataFrame:
    """Financial dashboard, annual: index (area ISO3, year), columns (measure, unit)."""
    t = pd.read_csv(OECD / "financial_dashboard.csv", low_memory=False)
    t = t[t["FREQ"] == "A"]
    t["year"] = t["TIME_PERIOD"].astype(int)
    return t.pivot_table(index=["REF_AREA", "year"], columns=["MEASURE", "UNIT_MEASURE"], values="OBS_VALUE")


@cache
def quintiles() -> pd.DataFrame:
    """Distributional household accounts in national currency (millions): index (area, year, quintile), columns
    transaction_entry, for example B6G_B (disposable income), B8G_B (saving), D41_C (interest received)."""
    t = pd.read_csv(OECD / "income_by_quintile.csv", low_memory=False)
    t = t[(t["UNIT_MEASURE"] == "XDC") & t["TIME_PERIOD"].notna()]
    t["key"] = t["TRANSACTION"] + "_" + t["ACCOUNTING_ENTRY"]
    t["year"] = t["TIME_PERIOD"].astype(int)
    return t.pivot_table(index=["REF_AREA", "year", "INCOME_GROUP"], columns="key", values="OBS_VALUE")


@cache
def oecd_wealth() -> pd.DataFrame:
    """OECD wealth distribution database: index (area, year), columns (measure, unit, operation)."""
    t = pd.read_csv(OECD / "wealth_distribution.csv", low_memory=False)
    t["year"] = t["TIME_PERIOD"].astype(int)
    return t.pivot_table(index=["REF_AREA", "year"], columns=["MEASURE", "UNIT_MEASURE", "STATISTICAL_OPERATION"], values="OBS_VALUE")


# Eurostat ------------------------------------------------------------------------------------------------------------
def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-missing cell."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ids, sizes = d["id"], d["size"]
    cats = [[c for c, _ in sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1])] for k in ids]
    values = d["value"]
    items = values.items() if isinstance(values, dict) else enumerate(values)
    rows = []
    for flat, v in items:
        if v is None:
            continue
        n = int(flat)
        coords = []
        for s in reversed(sizes):
            coords.append(n % s)
            n //= s
        coords = coords[::-1]
        row = {k: cats[i][c] for i, (k, c) in enumerate(zip(ids, coords, strict=True))}
        row["value"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def propensity_to_consume() -> pd.DataFrame:
    """Aggregate propensity to consume (% of disposable income) by income quintile: index (geo, time)."""
    t = read_jsonstat(ICW / "icw_sr_10.json")
    return t.pivot_table(index=["geo", "time"], columns="quant_inc", values="value")


def wealth_by_wealth_quantile() -> pd.DataFrame:
    """Share (%) of net wealth held by each wealth quantile: index (geo, time), columns quantile."""
    t = read_jsonstat(ICW / "icw_res_01.json")
    t = t[(t["indic_ewb"] == "WLTH_NET") & (t["quant_inc"] == "TOTAL") & (t["quant_expn"] == "TOTAL")]
    return t.pivot_table(index=["geo", "time"], columns="quant_wlth", values="value")


# AMECO ---------------------------------------------------------------------------------------------------------------
@cache
def _ameco_all() -> pd.DataFrame:
    """Every AMECO series, one row per code, from the 18 members of the bulk file."""
    frames = []
    with zipfile.ZipFile(AMECO) as z:
        for member in sorted(z.namelist()):
            t = pd.read_csv(io.BytesIO(z.read(member)), sep=";", encoding="latin-1", low_memory=False)
            t.columns = [c.strip() for c in t.columns]
            frames.append(t)
    return pd.concat(frames, ignore_index=True).drop_duplicates("CODE").set_index("CODE")


def ameco(codes: list[str]) -> pd.DataFrame:
    """Series by full AMECO code (for example 'USA.1.0.0.0.ALCD2'), years 1960-2025 as index, one column per code."""
    years = [str(y) for y in range(1960, 2026)]
    out = _ameco_all().loc[codes, years].apply(pd.to_numeric, errors="coerce").T
    out.index = out.index.astype(int)
    return out
