"""Read the pinned Eurostat JSON-stat files and build a country-year panel, EU27, 1995-2025.

All fiscal items are general government (S13) in percent of GDP unless the column name says otherwise:

    TR, TE    total revenue and total expenditure
    B9        net lending (+) or net borrowing (-)
    P51G      gross fixed capital formation (gross investment)
    P51C      consumption of fixed capital (depreciation of the public capital stock)
    D41PAY    interest paid
    D9PAY     capital transfers paid (bank recapitalisations and other one-off transfers land here)
    D9REC     capital transfers received
    B9_S1311 ... B9_S1314   net lending of central, state, local government and social security funds
    gdp_meur  nominal GDP, EUR millions;  growth  real GDP growth, percent

Derived columns:

    deficit      -B9
    inet         P51G - P51C (net investment)
    ex_trans     D9PAY - D9REC (net capital transfers paid)
    deficit_ex   deficit - ex_trans (the deficit without net capital transfers)
    g_nom        nominal GDP growth, percent
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPEND = HERE / "data" / "eurostat-government-spending-gdp-2026-11-28" / "raw"
CAPSUB = HERE / "data" / "eurostat-government-capital-subsectors-2026-12-01" / "raw"

EU27 = "AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
NAMES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "HR": "Croatia",
    "CY": "Cyprus",
    "CZ": "Czechia",
    "DK": "Denmark",
    "EE": "Estonia",
    "FI": "Finland",
    "FR": "France",
    "DE": "Germany",
    "EL": "Greece",
    "HU": "Hungary",
    "IE": "Ireland",
    "IT": "Italy",
    "LV": "Latvia",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "MT": "Malta",
    "NL": "Netherlands",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SK": "Slovakia",
    "SI": "Slovenia",
    "ES": "Spain",
    "SE": "Sweden",
}
# Countries that went through the sovereign-debt crisis with market stress or a programme.
PERIPHERY = ["EL", "PT", "ES", "IE", "IT", "CY"]


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into long form with every dimension as a column."""
    d = json.loads(path.read_text(encoding="utf-8"))
    dims = d["id"]
    cats = []
    for dim in dims:
        index = d["dimension"][dim]["category"]["index"]
        cats.append(sorted(index, key=index.get))
    values = d["value"]
    status = d.get("status", {})
    rows = []
    for flat, combo in enumerate(product(*cats)):
        key = str(flat)
        v = values.get(key) if isinstance(values, dict) else values[flat]
        rows.append((*combo, np.nan if v is None else float(v), status.get(key, "")))
    return pd.DataFrame(rows, columns=[*dims, "value", "flag"])


def _wide(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.pivot_table(index=["geo", "time"], columns=column, values="value", aggfunc="first")
    out.columns.name = None
    return out


def build() -> pd.DataFrame:
    fiscal = _wide(read_jsonstat(SPEND / "fiscal.json"), "na_item")
    capital = _wide(read_jsonstat(CAPSUB / "capital.json"), "na_item")
    sub = read_jsonstat(CAPSUB / "subsector_balances.json")
    sub = _wide(sub.assign(sector="B9_" + sub["sector"]), "sector")
    gdp = read_jsonstat(SPEND / "nominal_gdp.json").set_index(["geo", "time"])["value"].rename("gdp_meur")
    growth = read_jsonstat(SPEND / "growth.json").set_index(["geo", "time"])["value"].rename("growth")
    panel = fiscal.join([capital, sub, gdp, growth], how="left").reset_index()
    panel["year"] = panel.pop("time").astype(int)
    panel = panel[panel["geo"].isin(EU27)].sort_values(["geo", "year"]).reset_index(drop=True)
    panel["deficit"] = -panel["B9"]
    panel["inet"] = panel["P51G"] - panel["P51C"]
    panel["ex_trans"] = panel["D9PAY"] - panel["D9REC"]
    panel["deficit_ex"] = panel["deficit"] - panel["ex_trans"]
    panel["g_nom"] = panel.groupby("geo")["gdp_meur"].pct_change() * 100
    return panel


if __name__ == "__main__":
    p = build()
    print(p.shape)
    print(p[p.year == 2025][["geo", "TR", "TE", "B9", "P51G", "P51C", "inet", "D41PAY", "ex_trans", "B9_S1314", "g_nom"]].round(1).to_string())
