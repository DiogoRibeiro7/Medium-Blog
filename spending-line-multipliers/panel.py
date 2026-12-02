"""Read the pinned inputs into tidy tables.

Four registry datasets:

* ``eurostat-government-spending-lines-2026-12-02``: general government expenditure by ESA transaction, quarterly,
  not seasonally adjusted, million euro (gov_10q_ggnfa), and GDP, private consumption and the GDP deflator, quarterly,
  seasonally and calendar adjusted (namq_10_gdp).
  The same dataset holds annual social protection spending by function (gov_10a_exp), which splits social benefits in
  cash into pensions, unemployment benefits and the rest.
* ``eurostat-government-subsector-accounts-2026-12-01``: annual government accounts in million euro (gov_10a_main).
* ``eurostat-government-spending-gdp-2026-11-28``: annual government expenditure by transaction in % of GDP, nominal GDP
  and real GDP growth, used for the annual pension test.
* ``ec-ameco-autumn-2026-2026-11-27``: AMECO, for each country's revenue and debt ratios and the GDP outturns.
* ``ec-ameco-vintages-2011-2021``: the Commission's archived AMECO releases, autumn 2011 to autumn 2018, whose
  forecasts give the planned change of each spending line and the growth that was expected with it.

Countries are keyed by Eurostat's two-letter codes (Greece EL). AMECO writes Romania as ROM.
"""

from __future__ import annotations

import io
import json
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from measures import seasonal_adjust

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
QTR = DATA / "eurostat-government-spending-lines-2026-12-02" / "raw"
SUB = DATA / "eurostat-government-subsector-accounts-2026-12-01" / "raw"
SPEND = DATA / "eurostat-government-spending-gdp-2026-11-28" / "raw"
AMECO = DATA / "ec-ameco-autumn-2026-2026-11-27" / "raw" / "ameco0.zip"
VINTAGES = DATA / "ec-ameco-vintages-2011-2021" / "raw" / "vintages"

EU27 = {
    "AT": ("AUT", "Austria"), "BE": ("BEL", "Belgium"), "BG": ("BGR", "Bulgaria"), "HR": ("HRV", "Croatia"), "CY": ("CYP", "Cyprus"),
    "CZ": ("CZE", "Czechia"), "DK": ("DNK", "Denmark"), "EE": ("EST", "Estonia"), "FI": ("FIN", "Finland"), "FR": ("FRA", "France"),
    "DE": ("DEU", "Germany"), "EL": ("GRC", "Greece"), "HU": ("HUN", "Hungary"), "IE": ("IRL", "Ireland"), "IT": ("ITA", "Italy"),
    "LV": ("LVA", "Latvia"), "LT": ("LTU", "Lithuania"), "LU": ("LUX", "Luxembourg"), "MT": ("MLT", "Malta"), "NL": ("NLD", "Netherlands"),
    "PL": ("POL", "Poland"), "PT": ("PRT", "Portugal"), "RO": ("ROM", "Romania"), "SK": ("SVK", "Slovakia"), "SI": ("SVN", "Slovenia"),
    "ES": ("ESP", "Spain"), "SE": ("SWE", "Sweden"),
}  # fmt: skip
EURO = {"AT", "BE", "HR", "CY", "EE", "FI", "FR", "DE", "EL", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PT", "SK", "SI", "ES"}

# The six spending lines asked the same question. Interest (D41) is left out: it is set by past debt and market rates,
# not cut in a package. "other" is every remaining primary expenditure transaction.
LINES = {
    "D1PAY": "Compensation of employees",
    "D62PAY": "Social benefits in cash",
    "D632PAY": "Social transfers in kind (market)",
    "P2": "Intermediate consumption",
    "D3PAY": "Subsidies",
    "P51G": "Gross fixed capital formation",
}
SHORT = {"D1PAY": "Wages", "D62PAY": "Cash benefits", "D632PAY": "In-kind (market)", "P2": "Intermediate", "D3PAY": "Subsidies",
         "P51G": "Investment", "OTHER": "Other primary"}  # fmt: skip
COVID = (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))


def name(code: str) -> str:
    return EU27[code][1]


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-missing cell (time kept as text)."""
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
    return pd.DataFrame(rows)


# Quarterly -------------------------------------------------------------------------------------------------------------
@cache
def government_nsa() -> pd.DataFrame:
    """Expenditure and revenue by transaction, not seasonally adjusted, million euro. Index (geo, quarter)."""
    g = read_jsonstat(QTR / "gov_10q_ggnfa.json")
    g["quarter"] = pd.PeriodIndex(g["time"].str.replace("-", ""), freq="Q")
    return g.pivot_table(index=["geo", "quarter"], columns="na_item", values="value").sort_index()


@cache
def national_accounts() -> pd.DataFrame:
    """Real GDP and private consumption (2020 chain-linked million euro), nominal GDP and the GDP deflator (2020 = 1),
    seasonally and calendar adjusted. Index (geo, quarter)."""
    n = read_jsonstat(QTR / "namq_10_gdp.json")
    n["quarter"] = pd.PeriodIndex(n["time"].str.replace("-", ""), freq="Q")
    w = n.pivot_table(index=["geo", "quarter"], columns=["na_item", "unit"], values="value").sort_index()
    out = pd.DataFrame({
        "gdp": w[("B1GQ", "CLV20_MEUR")], "gdp_nominal": w[("B1GQ", "CP_MEUR")],
        "consumption": w[("P31_S14_S15", "CLV20_MEUR")],
    })  # fmt: skip
    out["deflator"] = out["gdp_nominal"] / out["gdp"]
    return out


@cache
def quarterly_panel(adjust: str = "median") -> pd.DataFrame:
    """One row per country and quarter: real GDP, real private consumption and each spending line, revenue and other
    primary expenditure in 2020 euro (million), deflated by the GDP deflator. The government series are seasonally
    adjusted here (Eurostat publishes them adjusted for four countries only) with a median (``"median"``) or mean
    (``"mean"``) moving seasonal factor, or left raw (``"none"``)."""
    gov = government_nsa()
    na = national_accounts()
    frames = []
    for geo in EU27:
        g = gov.loc[geo]
        cols = list(LINES) + ["TR", "TE", "D41PAY"]
        g = g[cols].dropna()
        g["OTHER"] = g["TE"] - g["D41PAY"] - g[list(LINES)].sum(axis=1)
        keep = list(LINES) + ["TR", "OTHER"]
        if adjust != "none":
            g = pd.DataFrame({c: seasonal_adjust(g[c], method=adjust) for c in keep})
        else:
            g = g[keep]
        a = na.loc[geo]
        f = g.join(a, how="inner")
        for c in keep:
            f[c] = f[c] / f["deflator"]
        f["geo"] = geo
        frames.append(f.reset_index())
    out = pd.concat(frames, ignore_index=True).dropna(subset=["gdp", "consumption", *LINES])
    return out.sort_values(["geo", "quarter"]).reset_index(drop=True)


def quarterly_raw_line(geo: str, line: str) -> pd.Series:
    """Nominal, not seasonally adjusted series for one country and line (for the seasonality figure)."""
    return government_nsa().loc[geo, line].dropna()


# Annual ----------------------------------------------------------------------------------------------------------------
@cache
def cofog_benefits() -> pd.DataFrame:
    """Social benefits in cash (D62) by social protection function, million euro, index (geo, year): pensions (old age
    and survivors, COFOG 10.2 and 10.3), unemployment (10.5), and all of social protection (10)."""
    c = read_jsonstat(QTR / "gov_10a_exp.json")
    c = c[(c["na_item"] == "D62") & (c["sector"] == "S13")]
    c["year"] = c["time"].astype(int)
    w = c.pivot_table(index=["geo", "year"], columns="cofog99", values="value")
    return pd.DataFrame({"pensions": w["GF1002"] + w["GF1003"], "unemployment": w["GF1005"], "social_protection": w["GF10"],
                         "old_age": w["GF1002"]})  # fmt: skip


@cache
def annual_panel() -> pd.DataFrame:
    """Annual, 1995-2024: pensions, unemployment benefits and the other social benefits in cash, compensation of
    employees, intermediate consumption, in-kind transfers, investment, revenue and other primary expenditure, in real
    2015 euro (million) via the GDP deflator, with real GDP and real private consumption (the sum of the four seasonally
    adjusted quarters of namq_10_gdp, rebased to 2015 prices)."""
    a = read_jsonstat(SUB / "annual_mio_eur.json")
    a = a[(a["sector"] == "S13") & (a["unit"] == "MIO_EUR")]
    a["year"] = a["time"].astype(int)
    w = a.pivot_table(index=["geo", "year"], columns="na_item", values="value")
    pc = read_jsonstat(SPEND / "fiscal.json")
    pc["year"] = pc["time"].astype(int)
    pc = pc.pivot_table(index=["geo", "year"], columns="na_item", values="value")
    nom = read_jsonstat(SPEND / "nominal_gdp.json")
    nom["year"] = nom["time"].astype(int)
    nom = nom.set_index(["geo", "year"])["value"]
    grow = read_jsonstat(SPEND / "growth.json")
    grow["year"] = grow["time"].astype(int)
    grow = grow.set_index(["geo", "year"])["value"]
    ben = cofog_benefits()
    na = national_accounts()
    frames = []
    for geo in EU27:
        f = pd.DataFrame(index=pd.Index(range(1995, 2026), name="year"))
        f["gdp_nominal"] = nom.loc[geo].reindex(f.index)
        g = grow.loc[geo].reindex(f.index)
        # Real GDP in 2015 prices: nominal 2015 GDP carried by the chain-linked growth rates.
        idx = (1 + g.fillna(0) / 100).cumprod()
        first = g.first_valid_index()
        idx[idx.index < first - 1] = np.nan
        f["gdp"] = f.loc[2015, "gdp_nominal"] * idx / idx.loc[2015]
        f["deflator"] = f["gdp_nominal"] / f["gdp"]
        wg = w.loc[geo].reindex(f.index)
        b = ben.loc[geo].reindex(f.index)
        f["pensions"] = b["pensions"]
        f["unemployment"] = b["unemployment"]
        f["other_benefits"] = wg["D62PAY"] - b["pensions"] - b["unemployment"]
        f["D1PAY"] = wg["D1PAY"]
        f["P2"] = wg["P2"]
        f["D632PAY"] = wg["D632PAY"]
        f["P51G"] = pc.loc[geo].reindex(f.index)["P51G"] * f["gdp_nominal"] / 100
        f["OTHER"] = wg["TE"] - wg["D41PAY"] - wg[["D62PAY", "D1PAY", "P2", "D632PAY"]].sum(axis=1) - f["P51G"]
        f["TR"] = wg["TR"]
        for c in ["pensions", "unemployment", "other_benefits", "D1PAY", "P2", "D632PAY", "P51G", "OTHER", "TR"]:
            f[c] = f[c] / f["deflator"]
        q = na.loc[geo, ["consumption", "gdp"]].copy()
        q["year"] = q.index.year
        sums = q.groupby("year").agg(consumption=("consumption", "sum"), gdp20=("gdp", "sum"), n=("gdp", "count"))
        sums = sums[sums["n"] == 4].reindex(f.index)
        # Consumption is in 2020 chain-linked euro: rebase to 2015 prices with the ratio of the two GDP measures in 2015.
        f["consumption"] = sums["consumption"] * f.loc[2015, "gdp"] / sums.loc[2015, "gdp20"]
        f["geo"] = geo
        frames.append(f.reset_index())
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["gdp", "pensions", "unemployment", "other_benefits", "D1PAY"]).reset_index(drop=True)


@cache
def benefit_split() -> pd.DataFrame:
    """Shares of social benefits in cash (D62, all of social protection) going to pensions (old age and survivors) and
    to unemployment, %, index (geo, year)."""
    b = cofog_benefits()
    return pd.DataFrame({"pensions": 100 * b["pensions"] / b["social_protection"],
                         "unemployment": 100 * b["unemployment"] / b["social_protection"]})  # fmt: skip


# AMECO ---------------------------------------------------------------------------------------------------------------
def _read_ameco(path: Path) -> pd.DataFrame:
    """Every series of an AMECO bulk file, indexed by code, one numeric column per year."""
    frames = []
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            if not member.upper().endswith(".TXT") or "semi_elasticities" in member:
                continue
            t = pd.read_csv(io.BytesIO(z.read(member)), sep=";", encoding="latin-1", low_memory=False, dtype=str)
            t.columns = [c.strip() for c in t.columns]
            frames.append(t)
    a = pd.concat(frames, ignore_index=True).drop_duplicates("CODE").set_index("CODE")
    years = [c for c in a.columns if c.isdigit()]
    out = a[years].apply(lambda c: pd.to_numeric(c.str.strip(), errors="coerce"))
    out.columns = out.columns.astype(int)
    out["TITLE"] = a["TITLE"]
    return out


@cache
def _ameco_all() -> pd.DataFrame:
    return _read_ameco(AMECO)


@cache
def vintage(release: str) -> pd.DataFrame:
    """One archived AMECO release, e.g. ``autumn2013``."""
    return _read_ameco(VINTAGES / f"ameco_{release}.zip")


SERIES = {
    "debt": "1.0.319.0.UDGG",  # general government gross debt, % of GDP
    "revenue": "1.0.319.0.URTG",  # general government total revenue, % of GDP
}


def ameco(code: str, name_: str) -> pd.Series:
    key = f"{EU27[code][0]}.{SERIES[name_]}"
    return _ameco_all().loc[key, list(range(1960, 2026))].astype(float).rename(name_)


# Forecast design -------------------------------------------------------------------------------------------------------
# AMECO codes of the six lines (levels, national currency): compensation of employees, social benefits other than in
# kind, social transfers in kind via market producers, intermediate consumption, subsidies, gross fixed capital formation.
AMECO_LINES = {"D1PAY": "UWCG", "D62PAY": "UYTGH", "D632PAY": "UYTGM", "P2": "UCTGI", "D3PAY": "UYVG", "P51G": "UIGG0"}
FORECAST_YEARS = range(2012, 2020)  # forecast in autumn t-1 for year t; the archive runs autumn 2011 to autumn 2018


def _series(frame: pd.DataFrame, geo: str, code: str) -> pd.Series:
    key = f"{EU27[geo][0]}.{code}"
    return frame.loc[key].drop("TITLE").astype(float) if key in frame.index else pd.Series(dtype=float)


def forecast_panel(span: int = 1) -> pd.DataFrame:
    """One row per country and target year t (2012-2019, ``span`` = 1) or pair t, t+1 (2012-2018, ``span`` = 2).

    From the Commission's autumn forecast of year t-1: the planned real change of each line over the span, % of the
    year t-1 GDP (the nominal change less what keeping the line constant in real terms at the forecast GDP deflator
    would cost), the same for total revenue, the forecast growth of real GDP and of private consumption, the debt ratio
    in t-1 and the forecast change in the unemployment rate. From the autumn 2026 release: the outturn growth. Forecast
    errors are outturn less forecast, in percentage points over the span.
    """
    now = _ameco_all()
    rows = []
    for t in FORECAST_YEARS:
        if t + span - 1 > 2019:
            continue
        v = vintage(f"autumn{t - 1}")
        end = t + span - 1
        for geo in EU27:
            gdp_n = _series(v, geo, "1.0.0.0.UVGD")
            defl = _series(v, geo, "3.1.0.0.PVGD")
            real = _series(v, geo, "1.1.0.0.OVGD")
            cons = _series(v, geo, "1.1.0.0.OCPH")
            if gdp_n.empty or real.empty or pd.isna(real.get(end)) or pd.isna(real.get(t - 1)):
                continue
            row = {"geo": geo, "year": t}
            infl = defl[end] / defl[t - 1]
            for line, code in AMECO_LINES.items():
                g = _series(v, geo, f"1.0.0.0.{code}")
                row[line] = 100 * (g.get(end, np.nan) - g.get(t - 1, np.nan) * infl) / gdp_n[t - 1] if not g.empty else np.nan
            r = _series(v, geo, "1.0.0.0.URTG")
            row["TR"] = 100 * (r.get(end, np.nan) - r.get(t - 1, np.nan) * infl) / gdp_n[t - 1] if not r.empty else np.nan
            row["forecast_growth"] = 100 * (real[end] / real[t - 1] - 1)
            row["forecast_consumption"] = 100 * (cons[end] / cons[t - 1] - 1) if not cons.empty else np.nan
            row["debt_lag"] = _series(v, geo, "1.0.319.0.UDGG").get(t - 1, np.nan)
            u = _series(v, geo, "1.0.0.0.ZUTN")
            row["unemployment_change"] = u.get(end, np.nan) - u.get(t - 1, np.nan) if not u.empty else np.nan
            a_real = _series(now, geo, "1.1.0.0.OVGD")
            a_cons = _series(now, geo, "1.1.0.0.OCPH")
            row["actual_growth"] = 100 * (a_real[end] / a_real[t - 1] - 1)
            row["actual_consumption"] = 100 * (a_cons[end] / a_cons[t - 1] - 1)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["error"] = out["actual_growth"] - out["forecast_growth"]
    out["error_consumption"] = out["actual_consumption"] - out["forecast_consumption"]
    return out
