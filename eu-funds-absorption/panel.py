"""Read the pinned inputs into tidy tables.

Four registry datasets:

* ``ec-cohesion-absorption-2026-12-01``: the Commission's cohesion open data. EU payments by year for the 2007-2013,
  2014-2020 and 2021-2027 programmes, and planned, selected and spent amounts for the last two.
* ``eurostat-rrf-government-flows-2026-12-01``: Recovery and Resilience Facility funds received by governments and the
  expenditure they financed (Eurostat gov_rrf_fa and gov_rrf_use).
* ``world-bank-wgi-2026-12-01``: Worldwide Governance Indicators (government effectiveness and three others).
* ``ec-ameco-autumn-2026-2026-11-27``: AMECO, for government debt, the budget balance and GDP.

Countries are keyed by the two-letter codes of Eurostat (Greece EL). The cohesion views write Greece as GR before
2021, the WGI uses ISO3, and AMECO writes Romania as ROM.
"""

from __future__ import annotations

import io
import json
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COH = DATA / "ec-cohesion-absorption-2026-12-01" / "raw"
RRF = DATA / "eurostat-rrf-government-flows-2026-12-01" / "raw"
WGI = DATA / "world-bank-wgi-2026-12-01" / "raw"
AMECO = DATA / "ec-ameco-autumn-2026-2026-11-27" / "raw" / "ameco0.zip"

# EU27 (the United Kingdom left during the 2014-2020 period and is not compared). Code -> (ISO3, AMECO, name).
EU27 = {
    "AT": ("AUT", "AUT", "Austria"), "BE": ("BEL", "BEL", "Belgium"), "BG": ("BGR", "BGR", "Bulgaria"), "HR": ("HRV", "HRV", "Croatia"),
    "CY": ("CYP", "CYP", "Cyprus"), "CZ": ("CZE", "CZE", "Czechia"), "DK": ("DNK", "DNK", "Denmark"), "EE": ("EST", "EST", "Estonia"),
    "FI": ("FIN", "FIN", "Finland"), "FR": ("FRA", "FRA", "France"), "DE": ("DEU", "DEU", "Germany"), "EL": ("GRC", "GRC", "Greece"),
    "HU": ("HUN", "HUN", "Hungary"), "IE": ("IRL", "IRL", "Ireland"), "IT": ("ITA", "ITA", "Italy"), "LV": ("LVA", "LVA", "Latvia"),
    "LT": ("LTU", "LTU", "Lithuania"), "LU": ("LUX", "LUX", "Luxembourg"), "MT": ("MLT", "MLT", "Malta"), "NL": ("NLD", "NLD", "Netherlands"),
    "PL": ("POL", "POL", "Poland"), "PT": ("PRT", "PRT", "Portugal"), "RO": ("ROU", "ROM", "Romania"), "SK": ("SVK", "SVK", "Slovakia"),
    "SI": ("SVN", "SVN", "Slovenia"), "ES": ("ESP", "ESP", "Spain"), "SE": ("SWE", "SWE", "Sweden"),
}  # fmt: skip
SOUTH = ["IT", "ES", "PT", "EL", "HR"]
NAMES_2007 = {v[2]: k for k, v in EU27.items()} | {"Czech republic": "CZ"}
# Programme periods: first year, and the funds that make up cohesion policy in each (the YEI is the youth employment
# initiative, the JTF the just transition fund). Rural development and fisheries are left out in every period.
PERIODS = {"2007-13": 2007, "2014-20": 2014, "2021-27": 2021}
FUNDS_2007 = ["ERDF", "CF", "ESF"]
FUNDS_2014 = ["ERDF", "CF", "ESF", "YEI", "YEI ESF Matching Component", "YEI Specific Allocation"]
FUNDS_2021 = ["ERDF", "CF", "ESF+", "JTF"]
LAST_FULL_YEAR = 2025  # the 2021-2027 rows for 2026 are the year to date


def name(code: str) -> str:
    return EU27[code][2]


def _norm(ms: pd.Series) -> pd.Series:
    return ms.replace({"GR": "EL"})


# Cohesion payments ---------------------------------------------------------------------------------------------------
def payments_2007(measure: str = "interim") -> pd.DataFrame:
    """Cumulative EU payments to 2007-2013 programmes as % of the initially planned EU amount, year x country.

    ``interim`` counts interim and final payments (reimbursed expenditure), ``total`` adds advances. Cross-border
    programmes are left out on both sides. Croatia joined in July 2013 and has 2007-2013 money for that year only.
    """
    k = pd.read_csv(COH / "kk86-ceun_payments_2007_2013.csv")
    k = k[(k["fund"] == "TOTAL") & k["country"].isin(NAMES_2007)].copy()
    k["ms"] = k["country"].map(NAMES_2007)
    k["paid"] = k["interim"] + k["final"] if measure == "interim" else k["total_paid"]
    cum = k.pivot_table(index="year", columns="ms", values="paid", aggfunc="sum").reindex(range(2007, 2027)).fillna(0).cumsum()
    a = pd.read_csv(COH / "aqhg-azqx_programmes_2007_2013.csv")
    a = a[a["fund"].isin(FUNDS_2007) & (a["ms"] != "CB")]
    plan = a.groupby(_norm(a["ms"]))["initially_planned_eu_amount"].sum()
    plan = plan[plan.index.isin(EU27.keys())]
    return cum, plan


def absorption(period: str, measure: str = "interim") -> pd.DataFrame:
    """Cumulative EU payments as % of the planned EU amount at the end of each year, year x country, plus an "EU" column
    for all countries together."""
    if period == "2007-13":
        cum, plan = payments_2007(measure)
        out = 100 * cum[plan.index] / plan
        out["EU"] = 100 * cum[plan.index].sum(axis=1) / plan.sum()
        return out[[c for c in [*EU27, "EU"] if c in out]]
    if period == "2014-20":
        g = pd.read_csv(COH / "gayr-92qh_payments_2014_2020.csv")
        g = g[g["fund"].isin(FUNDS_2014) & (g["ms"] != "TC")]
        plan_col = "net_planned_eu_amount"
    else:
        g = pd.read_csv(COH / "pbbz-hmfu_payments_2021_2027.csv")
        g = g[g["fund"].isin(FUNDS_2021) & g["ms"].isin(EU27.keys())]
        plan_col = "actual_plan_eu_amt_latest_adop"
    g = g.assign(ms=_norm(g["ms"]))
    g = g[g["ms"].isin(EU27.keys())]
    paid_col = "net_interim_payments" if measure == "interim" else "total_net_payments"
    s = g.groupby(["year", "ms"])[[plan_col, paid_col]].sum()
    out = (100 * s[paid_col] / s[plan_col]).unstack()
    tot = s.groupby(level="year").sum()
    out["EU"] = 100 * tot[paid_col] / tot[plan_col]
    return out


def at_age(period: str, age: int, measure: str = "interim") -> pd.Series:
    """Absorption at the end of the programme's ``age``-th year after the first (age 4 = end of 2011, 2018, 2025)."""
    return absorption(period, measure).loc[PERIODS[period] + age]


# Selection and spending ----------------------------------------------------------------------------------------------
def selection_spending(period: str) -> pd.DataFrame:
    """Total cost of selected projects and eligible expenditure declared, as % of the planned total (EU plus national),
    by time (year for 2014-2020, reporting cycle YYYYMM for 2021-2027) and country, with an "EU" total."""
    if period == "2014-20":
        t = pd.read_csv(COH / "99js-gm52_planned_selected_spent_2014_2020.csv")
        t = t[t["fund"].isin(["ERDF", "CF", "ESF", "YEI"])]
        key = "year"
    else:
        t = pd.read_csv(COH / "3git-md5z_planned_selected_spent_2021_2027.csv")
        t = t[t["fund"].isin(FUNDS_2021)]
        key = "tod_cycle"
    t = t.assign(ms=_norm(t["ms"]))
    t = t[t["ms"].isin(EU27.keys())]
    s = t.groupby([key, "ms"])[["eu_planned", "total_planned", "total_selected", "total_spent"]].sum()
    tot = s.groupby(level=key).sum().assign(ms="EU").set_index("ms", append=True)
    s = pd.concat([s, tot]).sort_index()
    s["selected"] = 100 * s["total_selected"] / s["total_planned"]
    s["spent"] = 100 * s["total_spent"] / s["total_planned"]
    s["national_share"] = 100 * (1 - s["eu_planned"] / s["total_planned"])
    return s


# RRF -----------------------------------------------------------------------------------------------------------------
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
        row = {k: cats[i][c] for i, (k, c) in enumerate(zip(ids, coords[::-1], strict=True))}
        row["value"] = float(v)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["time"] = out["time"].astype(int)
    return out


@cache
def _rrf(table: str) -> pd.DataFrame:
    return read_jsonstat(RRF / f"{table}.json")


def rrf_grants() -> pd.DataFrame:
    """Grant side of the RRF by country, 2021-2025: cumulative funds received and cumulative expenditure financed, both as
    % of the grant allocation, and the allocation in billion euro."""
    fa = _rrf("gov_rrf_fa")
    rec = fa[(fa["finpos"] == "NET") & (fa["na_item"] == "F2R_F4R") & (fa["fin_typ"] == "GRNT") & (fa["stk_flow"] == "STK")]
    rec_pc = rec[rec["unit"] == "PC_ALLOC"].pivot(index="time", columns="geo", values="value")
    rec_eur = rec[rec["unit"] == "MIO_EUR"].pivot(index="time", columns="geo", values="value")
    use = _rrf("gov_rrf_use")
    use = use[(use["na_item"] == "TOTAL") & (use["fin_typ"] == "GRNT")]
    use_pc = use[use["unit"] == "PC_ALLOC"].pivot(index="time", columns="geo", values="value").fillna(0).cumsum()
    alloc = (rec_eur / rec_pc * 100).loc[LAST_FULL_YEAR] / 1000
    out = pd.DataFrame({"received": rec_pc.loc[LAST_FULL_YEAR], "used": use_pc.loc[LAST_FULL_YEAR], "allocation_bn": alloc})
    out.index = out.index.str.replace("EU27_2020", "EU")
    return out


def rrf_used_by_year() -> pd.DataFrame:
    """Cumulative RRF grant expenditure as % of allocation, year x country."""
    use = _rrf("gov_rrf_use")
    use = use[(use["na_item"] == "TOTAL") & (use["fin_typ"] == "GRNT") & (use["unit"] == "PC_ALLOC")]
    out = use.pivot(index="time", columns="geo", values="value").fillna(0).cumsum()
    return out.rename(columns={"EU27_2020": "EU"})


# WGI -----------------------------------------------------------------------------------------------------------------
@cache
def wgi(series: str = "ge_est") -> pd.DataFrame:
    """One WGI series, year x ISO3 country (territories without a code dropped)."""
    rows = json.loads((WGI / f"wgi_{series}.json").read_text(encoding="utf-8"))[1]
    t = pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows if r["value"] is not None and r["countryiso3code"]],
                     columns=["iso", "year", "value"])  # fmt: skip
    return t.pivot(index="year", columns="iso", values="value")


def wgi_country(code: str, series: str = "ge_est") -> pd.Series:
    return wgi(series)[EU27[code][0]]


# AMECO ---------------------------------------------------------------------------------------------------------------
@cache
def _ameco_all() -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(AMECO) as z:
        for member in sorted(z.namelist()):
            t = pd.read_csv(io.BytesIO(z.read(member)), sep=";", encoding="latin-1", low_memory=False)
            t.columns = [c.strip() for c in t.columns]
            frames.append(t)
    return pd.concat(frames, ignore_index=True).drop_duplicates("CODE").set_index("CODE")


SERIES = {
    "debt": "1.0.319.0.UDGG",  # general government gross debt, % of GDP
    "balance": "1.0.319.0.UBLGE",  # general government net lending, % of GDP
    "gdp_eur": "1.0.99.0.UVGD",  # GDP at current prices, euros
}


def ameco(code: str, name_: str) -> pd.Series:
    key = f"{EU27[code][1]}.{SERIES[name_]}"
    years = [str(y) for y in range(1960, 2026)]
    s = pd.to_numeric(_ameco_all().loc[key, years], errors="coerce")
    s.index = s.index.astype(int)
    return s.rename(name_)


# Fiscal rules --------------------------------------------------------------------------------------------------------
RULES_SUSPENDED = range(2020, 2024)  # the general escape clause, 2020-2023


def rules_pressure(code: str, start: int, years: int = 4) -> float:
    """Share of the first ``years`` years of a period in which the fiscal rules were in force and the previous year's
    deficit exceeded 3% of GDP, the trigger of the excessive deficit procedure."""
    bal = ameco(code, "balance")
    hits = [(t not in RULES_SUSPENDED) and (bal[t - 1] < -3) for t in range(start, start + years)]
    return float(np.mean(hits))
