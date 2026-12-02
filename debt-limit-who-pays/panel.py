"""Read the pinned inputs into tidy tables.

Two registry datasets:

* ``eurostat-debt-adjustment-incidence-2026-12-01``: nine Eurostat tables, every reporting country. EU-SILC income by
  decile, mean income, the Gini coefficient, poverty anchored at 2008 and severe material deprivation; EU-LFS
  unemployment by age and education and by duration; emigration by citizenship; the all-items HICP.
* ``ec-ameco-autumn-2026-2026-11-27``: the AMECO bulk file (output, unemployment, pay, employees, prices, exchange
  rates, current account, government debt, balance, interest and stock-flow adjustment).

Eurostat writes Greece as EL and the United Kingdom as UK, AMECO uses ISO3 codes; ``EIGHT`` maps one to the other.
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
ESTAT = DATA / "eurostat-debt-adjustment-incidence-2026-12-01" / "raw"
AMECO = DATA / "ec-ameco-autumn-2026-2026-11-27" / "raw" / "ameco0.zip"

# The comparison: five euro members that lost market access or needed a programme, and three countries with their own
# currency (Iceland also had an IMF programme, 2008-2011). Eurostat code -> (AMECO code, name, group).
EIGHT = {
    "EL": ("GRC", "Greece", "euro"), "PT": ("PRT", "Portugal", "euro"), "IE": ("IRL", "Ireland", "euro"),
    "ES": ("ESP", "Spain", "euro"), "CY": ("CYP", "Cyprus", "euro"),
    "IS": ("ISL", "Iceland", "own"), "UK": ("GBR", "United Kingdom", "own"), "SE": ("SWE", "Sweden", "own"),
}  # fmt: skip
EURO_GROUP = [g for g, v in EIGHT.items() if v[2] == "euro"]
OWN_GROUP = [g for g, v in EIGHT.items() if v[2] == "own"]

# Cross-section: every EU member and OECD country in AMECO.
CROSS = [
    "AUS", "AUT", "BEL", "BGR", "CAN", "CHE", "CYP", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC",
    "HRV", "HUN", "IRL", "ISL", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "MLT", "NLD", "NOR", "NZL", "POL",
    "PRT", "ROM", "SVK", "SVN", "SWE", "TUR", "USA",
]  # fmt: skip
# No exchange rate of their own during 2008-2013: the euro (members by 2009, Slovakia's rate locked at the end of
# 2008), the currency boards of Bulgaria, Estonia and Lithuania, and Latvia's peg to the euro, held under its 2008
# programme. Denmark (ERM II) and Croatia (managed float) kept a currency they could move; the robustness checks
# count them as pegs too.
HARD_PEG = {
    "AUT", "BEL", "CYP", "DEU", "ESP", "FIN", "FRA", "GRC", "IRL", "ITA", "LUX", "MLT", "NLD", "PRT", "SVN", "SVK",
    "BGR", "EST", "LTU", "LVA",
}  # fmt: skip
SOFT_PEG = {"DNK", "HRV"}
NAMES3 = {
    "AUS": "Australia", "AUT": "Austria", "BEL": "Belgium", "BGR": "Bulgaria", "CAN": "Canada", "CHE": "Switzerland",
    "CYP": "Cyprus", "CZE": "Czechia", "DEU": "Germany", "DNK": "Denmark", "ESP": "Spain", "EST": "Estonia",
    "FIN": "Finland", "FRA": "France", "GBR": "United Kingdom", "GRC": "Greece", "HRV": "Croatia", "HUN": "Hungary",
    "IRL": "Ireland", "ISL": "Iceland", "ITA": "Italy", "JPN": "Japan", "KOR": "South Korea", "LTU": "Lithuania",
    "LUX": "Luxembourg", "LVA": "Latvia", "MEX": "Mexico", "MLT": "Malta", "NLD": "Netherlands", "NOR": "Norway",
    "NZL": "New Zealand", "POL": "Poland", "PRT": "Portugal", "ROM": "Romania", "SVK": "Slovakia", "SVN": "Slovenia",
    "SWE": "Sweden", "TUR": "Turkey", "USA": "United States",
}  # fmt: skip


# Eurostat --------------------------------------------------------------------------------------------------------
def read_jsonstat(path: Path, with_status: bool = False) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-missing cell (optionally with its flag)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ids, sizes = d["id"], d["size"]
    cats = [[c for c, _ in sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1])] for k in ids]
    values = d["value"]
    status = d.get("status", {}) or {}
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
        if with_status:
            row["status"] = status.get(str(flat), "") if isinstance(status, dict) else ""
        rows.append(row)
    out = pd.DataFrame(rows)
    out["time"] = out["time"].astype(int)
    return out


@cache
def table(name: str) -> pd.DataFrame:
    return read_jsonstat(ESTAT / f"{name}.json", with_status=True)


def hicp(geo: str) -> pd.Series:
    """All-items HICP, annual average index (2015 = 100), by year."""
    t = table("prc_hicp_aind")
    t = t[(t["geo"] == geo) & (t["unit"] == "INX_A_AVG")]
    return t.set_index("time")["value"].sort_index()


def income_unit(geo: str) -> str:
    """EUR for euro members (Cyprus reported pounds before 2008), national currency for Iceland, the UK and Sweden."""
    return "NAC" if geo in OWN_GROUP else "EUR"


def decile_means(geo: str) -> pd.DataFrame:
    """Mean equivalised disposable income of each decile, nominal, by survey year: share x 10 x mean income."""
    unit = income_unit(geo)
    s = table("ilc_di01")
    s = s[(s["geo"] == geo) & (s["statinfo"] == "SHARE") & (s["unit"] == unit) & s["quant_inc"].str.fullmatch(r"D\d+")]
    shares = s.pivot_table(index="time", columns="quant_inc", values="value")[[f"D{i}" for i in range(1, 11)]]
    m = table("ilc_di03")
    m = m[(m["geo"] == geo) & (m["statinfo"] == "MEAN_EI") & (m["unit"] == unit)].set_index("time")["value"]
    out = shares.mul(m, axis=0) * 10 / 100
    out["mean"] = m
    return out.dropna()


def real_decile_means(geo: str) -> pd.DataFrame:
    """Decile means in prices of the income year (survey year minus one), deflated by the HICP of that year."""
    nominal = decile_means(geo)
    p = hicp(geo)
    deflator = p.reindex(nominal.index - 1).to_numpy()
    return nominal.div(deflator, axis=0) * 100


def silc_breaks(geo: str, name: str = "ilc_di01") -> list[int]:
    """Survey years flagged as a break in series for this country."""
    t = table(name)
    return sorted(t.loc[(t["geo"] == geo) & t["status"].str.contains("b"), "time"].unique().tolist())


def gini(geo: str) -> pd.Series:
    t = table("ilc_di12")
    return t[(t["geo"] == geo) & (t["age"] == "TOTAL")].set_index("time")["value"].sort_index()


def anchored_poverty(geo: str, age: str = "TOTAL") -> pd.Series:
    """At-risk-of-poverty rate (%) against the 2008 threshold held fixed in real terms."""
    t = table("ilc_li22b")
    return t[(t["geo"] == geo) & (t["age"] == age)].set_index("time")["value"].sort_index()


def deprivation(geo: str, age: str = "TOTAL") -> pd.Series:
    t = table("ilc_mddd11")
    return t[(t["geo"] == geo) & (t["age"] == age)].set_index("time")["value"].sort_index()


def unemployment(geo: str, age: str, isced: str = "TOTAL") -> pd.Series:
    """LFS unemployment rate (%), by year."""
    t = table("lfsa_urgaed")
    return t[(t["geo"] == geo) & (t["age"] == age) & (t["isced11"] == isced)].set_index("time")["value"].sort_index()


def long_term_share(geo: str) -> pd.Series:
    """Share (%) of the unemployed aged 15-74 who had been looking for work for 12 months or more.

    Computed as the total less the four bands under a year (and the unemployed with no duration reported), because
    small countries suppress some of the long bands as unreliable while the short ones are published."""
    t = table("lfsa_ugad")
    t = t[t["geo"] == geo].pivot_table(index="time", columns="duration", values="value")
    nrp = t["NRP"].fillna(0) if "NRP" in t else 0
    short = t[["M_LT1", "M1-2", "M3-5", "M6-11"]].sum(axis=1, min_count=4)
    return (100 * (t["TOTAL"] - nrp - short) / (t["TOTAL"] - nrp)).dropna()


def emigration(geo: str, citizen: str = "NAT", age: str = "TOTAL") -> pd.Series:
    """Emigrants in a year (persons)."""
    t = table("migr_emi1ctz")
    return t[(t["geo"] == geo) & (t["citizen"] == citizen) & (t["age"] == age)].set_index("time")["value"].sort_index()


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


# Series used, by short name -> AMECO code without the country prefix.
SERIES = {
    "gdp_real": "1.1.0.0.OVGD",  # GDP, constant prices
    "gdp_nom": "1.0.0.0.UVGD",  # GDP, current prices, national currency
    "unemp": "1.0.0.0.ZUTN",  # unemployment rate, Eurostat definition
    "pay_nac": "1.0.0.0.HWCDW",  # compensation per employee, national currency
    "pay_eur": "1.0.99.0.HWCDW",  # compensation per employee, euros
    "pay_real": "3.1.0.0.RWCDC",  # real compensation per employee, deflated by private consumption
    "employees": "1.0.0.0.NWTD",  # employees, persons
    "population": "1.0.0.0.NPTD",  # total population, national accounts
    "xne": "1.0.99.0.XNE",  # units of national currency per euro
    "ca": "1.0.310.0.UBCA",  # current account, % of GDP
    "debt": "1.0.319.0.UDGG",  # general government gross debt, % of GDP
    "balance": "1.0.319.0.UBLGE",  # general government net lending, % of GDP
    "primary": "1.0.319.0.UBLGIE",  # net lending excluding interest, % of GDP
    "interest": "1.0.319.0.UYIGE",  # interest paid by general government, % of GDP
    "sfa_nac": "1.0.0.0.UDGGS",  # stock-flow adjustment, national currency
    "long_real": "1.3.0.0.ILRC",  # real long-term interest rate, private consumption deflator
    "short_real": "1.3.0.0.ISRC",  # real short-term interest rate, private consumption deflator
    "long_nom": "1.1.0.0.ILN",  # nominal long-term interest rate
}


def ameco(country: str, name: str) -> pd.Series:
    """One AMECO series for an ISO3 country, years 1960-2025, NaN where missing or not published."""
    code = f"{country}.{SERIES[name]}"
    years = [str(y) for y in range(1960, 2026)]
    a = _ameco_all()
    if code not in a.index:
        return pd.Series(float("nan"), index=range(1960, 2026), name=name)
    s = pd.to_numeric(a.loc[code, years], errors="coerce")
    s.index = s.index.astype(int)
    return s.rename(name)


def ameco_frame(country: str, names: list[str]) -> pd.DataFrame:
    return pd.concat([ameco(country, n) for n in names], axis=1)
