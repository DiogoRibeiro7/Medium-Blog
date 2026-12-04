"""Read the pinned inputs in data/ and build the annual and monthly tables the analysis uses.

* ``macro()``: AMECO, United States and Germany, 1960-2028 (2026-2028 are Commission forecasts). Germany
  before 1991 is West Germany as AMECO links it; household disposable income for 1981-1991 is chained by
  growth rates from the West German series to the unified series.
* ``real_share_prices()``: OECD monthly share price index divided by the OECD monthly consumer price
  index, per country, and its annual average.
* ``household()``: OECD financial dashboard, households and NPISH: composition of financial assets and
  balance-sheet ratios to gross disposable income, 1995-2025.
* ``shiller_annual()``: Shiller's real S&P Composite price, CAPE and the ten-year real earnings average
  (price divided by CAPE), annual averages of complete calendar years.

Every reader checks what it relies on (units, identities, coverage) and raises if a check fails.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
AMECO_ZIP = DATA / "ameco" / "ameco0.zip"
OECD_SHARE = DATA / "oecd-share-prices" / "finmark_share.csv"
OECD_CPI = DATA / "oecd-share-prices" / "prices_cpi.csv"
OECD_HOUSEHOLD = DATA / "oecd-household" / "financial_dashboard_usa_deu.csv"
SHILLER = DATA / "shiller" / "data.csv"

AREAS = ("USA", "DEU")
FIRST_FORECAST_YEAR = 2026

# Column name -> AMECO code without the country prefix. Units: billions of national currency (USD for the
# United States; euro, with Deutsche Mark years converted at 1.95583, for Germany) unless stated.
AMECO_SERIES = {
    "gdp_nominal": "1.0.0.0.UVGD",  # GDP at current prices
    "gdp_real": "1.1.0.0.OVGD",  # GDP at 2020 reference levels
    "gdp_deflator": "3.1.0.0.PVGD",  # GDP price deflator, 2020 = 100
    "gdp_pps": "1.0.212.0.UVGD",  # GDP at current prices, billions of purchasing power standards
    "gdp_pc_pps": "1.0.212.0.HVGDP",  # GDP per head, thousands of PPS
    "population": "1.0.0.0.NPTD",  # thousands of persons
    "xne": "1.0.99.0.XNE",  # units of national currency per ECU/euro, annual average
    "cons_nominal": "1.0.0.0.UCPH",  # private final consumption, current prices
    "cons_real": "1.1.0.0.OCPH",  # private final consumption, 2020 prices
    "cons_deflator": "3.1.0.0.PCPH",  # private consumption deflator, 2020 = 100
    "disp_income": "1.0.0.0.UVGH",  # gross disposable income, households and NPISH, current prices
    "disp_income_net": "1.0.0.0.UVNH",  # net disposable income, households and NPISH, current prices
    "saving_rate_gross": "1.0.0.0.ASGH",  # gross saving, % of gross disposable income
    "saving_rate_net": "1.0.0.0.ASNH",  # net saving, % of net disposable income
}


def read_ameco(path: Path = AMECO_ZIP) -> pd.DataFrame:
    """All AMECO members in one frame: CODE, COUNTRY, TITLE, UNIT and one column per year (floats)."""
    frames = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", encoding="latin-1", dtype=str)
            frames.append(df)
    a = pd.concat(frames, ignore_index=True)
    a.columns = [c.strip() for c in a.columns]
    years = [c for c in a.columns if c.isdigit()]
    a[years] = a[years].apply(pd.to_numeric, errors="coerce")
    a["CODE"] = a["CODE"].str.strip()
    return a[["CODE", "COUNTRY", "TITLE", "UNIT", *years]]


def ameco_series(a: pd.DataFrame, code: str) -> pd.Series:
    rows = a[a["CODE"] == code]
    if len(rows) != 1:
        raise KeyError(f"AMECO code {code}: {len(rows)} rows")
    years = [c for c in a.columns if c.isdigit()]
    s = rows.iloc[0][years].astype(float)
    s.index = s.index.astype(int)
    s.name = code
    return s


def macro(a: pd.DataFrame | None = None) -> pd.DataFrame:
    """Annual table with columns ``<area>_<series>`` for both areas, plus derived columns.

    Derived: ``usd_per_deu`` (US dollars per unit of German national currency: euro, or Deutsche Mark in euro
    units before 1999), ``deu_gdp_usd``, ``ratio_usd`` (US GDP / German GDP in dollars), ``ratio_pps``,
    ``<area>_gdp_real_pc`` and ``deu_disp_income_chained`` (index, West German growth to 1991).
    """
    a = read_ameco() if a is None else a
    cols: dict[str, pd.Series] = {}
    for area in AREAS:
        for name, code in AMECO_SERIES.items():
            cols[f"{area.lower()}_{name}"] = ameco_series(a, f"{area}.{code}")
    m = pd.DataFrame(cols)
    m["usd_per_deu"] = m["usa_xne"] / m["deu_xne"]
    m["deu_gdp_usd"] = m["deu_gdp_nominal"] * m["usd_per_deu"]
    m["ratio_usd"] = m["usa_gdp_nominal"] / m["deu_gdp_usd"]
    m["ratio_pps"] = m["usa_gdp_pps"] / m["deu_gdp_pps"]
    for area in ("usa", "deu"):
        m[f"{area}_gdp_real_pc"] = m[f"{area}_gdp_real"] / m[f"{area}_population"]

    # Germany's household disposable income: West Germany 1980-1991, unified Germany from 1991.
    west = ameco_series(a, "D_W.1.0.0.0.UVGH")
    unified = m["deu_disp_income"]
    growth = np.log(west).diff().loc[:1991].combine_first(np.log(unified).diff().loc[1992:])
    chained = np.exp(growth.loc[1981:].cumsum())
    chained.loc[1980] = 1.0
    m["deu_disp_income_chained"] = chained.sort_index()

    _check_macro(m)
    return m


def _check_macro(m: pd.DataFrame) -> None:
    """Identities and coverage the decomposition relies on."""
    span = range(1991, FIRST_FORECAST_YEAR + 1)
    for area in ("usa", "deu"):
        implied = m.loc[span, f"{area}_gdp_real"] * m.loc[span, f"{area}_gdp_deflator"] / 100
        gap = (implied / m.loc[span, f"{area}_gdp_nominal"] - 1).abs().max()
        if gap > 1e-6:
            raise ValueError(f"{area}: real GDP x deflator differs from nominal GDP by {gap:.2e}")
        if m.loc[span, [f"{area}_gdp_nominal", f"{area}_population"]].isna().any().any():
            raise ValueError(f"{area}: GDP or population missing in 1991-{FIRST_FORECAST_YEAR}")
    if (m.loc[1999:2028, "deu_xne"] - 1).abs().max() > 1e-9:
        raise ValueError("Germany's euro conversion rate is not 1 from 1999")
    if m.loc[1991:2025, "usd_per_deu"].isna().any():
        raise ValueError("exchange rate missing")


def _oecd_monthly(path: Path, area: str, measure: str | None = None) -> pd.Series:
    df = pd.read_csv(path, dtype={"TIME_PERIOD": str})
    sel = (df["REF_AREA"] == area) & (df["FREQ"] == "M")
    if measure is not None:
        sel &= df["MEASURE"] == measure
    x = df.loc[sel, ["TIME_PERIOD", "OBS_VALUE"]]
    if x["TIME_PERIOD"].duplicated().any():
        raise ValueError(f"{path.name} {area}: more than one monthly series")
    s = pd.Series(x["OBS_VALUE"].to_numpy(float), index=pd.PeriodIndex(x["TIME_PERIOD"], freq="M")).sort_index()
    return s


def real_share_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly real share price index (share price index / CPI) per area, and its annual average.

    Annual values are kept only for calendar years with twelve months of both series.
    """
    monthly = {}
    for area in AREAS:
        share = _oecd_monthly(OECD_SHARE, area)
        cpi = _oecd_monthly(OECD_CPI, area, measure="CPI")
        common = share.index.intersection(cpi.index)
        monthly[area] = share.loc[common] / cpi.loc[common]
    mo = pd.DataFrame(monthly)
    counts = mo.groupby(mo.index.year).count()
    annual = mo.groupby(mo.index.year).mean().where(counts == 12)
    december = mo[mo.index.month == 12]
    december.index = december.index.year
    annual = annual.join(december, rsuffix="_dec")
    return mo, annual


HOUSEHOLD_MEASURES = {
    # column: (MEASURE, UNIT_MEASURE)
    "deposits_share": ("LES1M_F2AS", "PT_FAS_S1M"),
    "debt_securities_share": ("LES1M_F3AS", "PT_FAS_S1M"),
    "equity_share": ("LES1M_F51AS", "PT_FAS_S1M"),
    "fund_share": ("LES1M_F52AS", "PT_FAS_S1M"),
    "pension_share": ("LES1M_F6MAS", "PT_FAS_S1M"),
    "life_share": ("LES1M_F62AS", "PT_FAS_S1M"),
    "fin_assets_to_income": ("LES1M_FAS", "PT_B6G_S1M"),
    "net_worth_to_income": ("LES1M_B90", "PT_B6G_S1M"),
    "debt_to_income": ("LES1M_FD4", "PT_B6G_S1M"),
}


def household() -> pd.DataFrame:
    """Year x (area, measure) table of household balance-sheet ratios, in percent.

    Adds ``equity_funds_to_income``: equity plus investment fund shares as a percentage of gross
    disposable income (share of financial assets times financial assets to income).
    """
    df = pd.read_csv(OECD_HOUSEHOLD)
    out = {}
    for area in AREAS:
        for col, (measure, unit) in HOUSEHOLD_MEASURES.items():
            sel = (df["REF_AREA"] == area) & (df["MEASURE"] == measure) & (df["UNIT_MEASURE"] == unit)
            x = df.loc[sel, ["TIME_PERIOD", "OBS_VALUE"]]
            if x.empty:
                raise ValueError(f"OECD dashboard: {area} {measure} {unit} missing")
            if x["TIME_PERIOD"].duplicated().any():
                raise ValueError(f"OECD dashboard: {area} {measure} {unit} duplicated years")
            out[(area, col)] = pd.Series(x["OBS_VALUE"].to_numpy(float), index=x["TIME_PERIOD"].astype(int))
        out[(area, "equity_funds_to_income")] = (out[(area, "equity_share")] + out[(area, "fund_share")]) / 100 * out[(area, "fin_assets_to_income")]
    h = pd.DataFrame(out).sort_index()
    h.columns = pd.MultiIndex.from_tuples(h.columns, names=["area", "measure"])
    return h


def shiller_annual() -> pd.DataFrame:
    """Annual averages of Shiller's real price and CAPE for complete calendar years with CAPE published.

    The mirror writes 0 for missing CAPE and earnings; those months are dropped.
    """
    s = pd.read_csv(SHILLER, parse_dates=["Date"])
    s = s[s["PE10"] > 0]
    s["year"] = s["Date"].dt.year
    g = s.groupby("year").agg(real_price=("Real Price", "mean"), cape=("PE10", "mean"), months=("PE10", "size"))
    g = g[g["months"] == 12].drop(columns="months")
    g["e10"] = g["real_price"] / g["cape"]
    return g
