"""Read the pinned Eurostat responses into tidy tables.

One registry dataset, ``eurostat-government-subsector-accounts-2026-12-01``, holds four exact Eurostat responses:

* ``annual_mio_eur.json``: gov_10a_main, million euro, general government (S13) and its four subsectors
  (S1311 central, S1312 state, S1313 local, S1314 social security funds), EU27, 1995-2025, 25 items.
* ``annual_pc_gdp.json``: the same sectors in percent of GDP for the balance and five items.
* ``quarterly_b9_mio_eur.json``: gov_10q_ggnfa, net lending by sector, million euro, not seasonally adjusted.
* ``economy_d1_gdp.json``: nama_10_gdp, GDP and compensation of employees of the whole economy, million euro.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "eurostat-government-subsector-accounts-2026-12-01" / "raw"

EU27 = "AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
NAMES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "HR": "Croatia", "CY": "Cyprus", "CZ": "Czechia", "DK": "Denmark",
    "EE": "Estonia", "FI": "Finland", "FR": "France", "DE": "Germany", "EL": "Greece", "HU": "Hungary", "IE": "Ireland",
    "IT": "Italy", "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "MT": "Malta", "NL": "Netherlands", "PL": "Poland",
    "PT": "Portugal", "RO": "Romania", "SK": "Slovakia", "SI": "Slovenia", "ES": "Spain", "SE": "Sweden",
}  # fmt: skip


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-missing cell, with its status flag."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ids, sizes = d["id"], d["size"]
    cats = [[c for c, _ in sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1])] for k in ids]
    status = d.get("status", {})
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
        row["flag"] = status.get(str(flat), "") if isinstance(status, dict) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def annual(unit: str = "MIO_EUR") -> pd.DataFrame:
    """Long table geo, sector, na_item, year, value."""
    name = "annual_mio_eur.json" if unit == "MIO_EUR" else "annual_pc_gdp.json"
    t = read_jsonstat(RAW / name)
    t["year"] = t["time"].astype(int)
    return t[["geo", "sector", "na_item", "year", "value", "flag"]]


def balances_pc_gdp() -> pd.DataFrame:
    """Net lending (+) / borrowing (-) in percent of GDP, one column per sector, indexed by geo and year."""
    t = annual("PC_GDP")
    b = t[t["na_item"] == "B9"].pivot_table(index=["geo", "year"], columns="sector", values="value")
    return b


def accounts(geo: str, sector: str) -> pd.DataFrame:
    """Items of one sector of one country in million euro, one column per item, indexed by year."""
    t = annual("MIO_EUR")
    t = t[(t["geo"] == geo) & (t["sector"] == sector)]
    return t.pivot_table(index="year", columns="na_item", values="value")


def quarterly() -> pd.DataFrame:
    t = read_jsonstat(RAW / "quarterly_b9_mio_eur.json")
    return t.pivot_table(index=["geo", "time"], columns="sector", values="value")


def economy() -> pd.DataFrame:
    t = read_jsonstat(RAW / "economy_d1_gdp.json")
    t["year"] = t["time"].astype(int)
    return t.pivot_table(index=["geo", "year"], columns="na_item", values="value")
