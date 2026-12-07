"""Engel curves of basic needs from Eurostat's household budget surveys, and the EU-SILC tables beside them.

The functions here know nothing about files except ``load_*``; everything else takes and returns pandas
objects so the tests can check it on constructed data.

Notation. For country *c*, income fifth *q* and survey wave *t*, *w* is the share of a good in the
household's cash budget and *x* is cash consumption per adult equivalent in PPS at 2020 EU prices. The
Working–Leser Engel curve is *w* = *a*(*t*) + *g*(*c*) + *b* · ln *x*: a common slope *b*, a level
*g*(*c*) for each country and a shift *a*(*t*) for each wave. A shift is the change in the share at the
same real spending, the part of the change in a budget that richer households cannot explain.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from jsonstat import read_jsonstat

MEMBERS = [
    "BE", "BG", "CZ", "DK", "DE", "EE", "IE", "EL", "ES", "FR", "HR", "IT", "CY", "LV", "LT",
    "LU", "HU", "MT", "NL", "AT", "PL", "PT", "RO", "SI", "SK", "FI", "SE",
]  # fmt: skip
NAMES = {
    "BE": "Belgium", "BG": "Bulgaria", "CZ": "Czechia", "DK": "Denmark", "DE": "Germany", "EE": "Estonia",
    "IE": "Ireland", "EL": "Greece", "ES": "Spain", "FR": "France", "HR": "Croatia", "IT": "Italy",
    "CY": "Cyprus", "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "HU": "Hungary", "MT": "Malta",
    "NL": "Netherlands", "AT": "Austria", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SI": "Slovenia",
    "SK": "Slovakia", "FI": "Finland", "SE": "Sweden", "EU27_2020": "EU27",
}  # fmt: skip
# Eurostat's 2020 values for these three countries are their 2015 surveys repriced, not new surveys.
REPRICED_2020 = {"CY", "FR", "MT"}
FIFTHS = ["QU1", "QU2", "QU3", "QU4", "QU5"]
WAVES = [1988, 1994, 1999, 2005, 2010, 2015, 2020]
# Waves with a deflator for PPS (the AMECO EU27 private consumption deflator starts in 1995).
REAL_WAVES = [1999, 2005, 2010, 2015, 2020]
AMECO_PCPH_EU27 = "EU27.3.1.0.0.PCPH"

# Cash-basis budget shares: COICOP codes summed in the numerator. Imputed rent (CP042) is taken out of
# the housing division and out of the total.
GOODS: dict[str, list[str]] = {
    "food": ["CP01"],
    "housing": ["CP04", "-CP042"],
    "rent": ["CP041"],
    "energy": ["CP045"],
    "housing_ex_energy": ["CP04", "-CP042", "-CP045"],
    "transport": ["CP07"],
    "comms": ["CP08"],
}


# --------------------------------------------------------------------------------------------- loading


def load_hbs(data: Path) -> pd.DataFrame:
    """Budget structure (per mille of total consumption) by member state, wave and income fifth, one column per COICOP
    code, with consumption per adult equivalent in PPS. The repriced 2020 waves are dropped."""
    s = read_jsonstat(data / "hbs_str_t223.json")
    s = s[s["geo"].isin(MEMBERS) & s["quant_inc"].isin(FIFTHS)]
    wide = s.pivot_table(index=["geo", "time", "quant_inc"], columns="coicop", values="value").reset_index()
    wide.columns.name = None
    x = read_jsonstat(data / "hbs_exp_t133.json")
    x = x[x["geo"].isin(MEMBERS) & x["quant_inc"].isin(FIFTHS) & (x["unit"] == "PPS_AE")]
    wide = wide.merge(
        x[["geo", "time", "quant_inc", "value"]].rename(columns={"value": "pps_ae"}),
        on=["geo", "time", "quant_inc"],
        how="left",
        validate="one_to_one",
    )
    repriced = (wide["time"] == 2020) & wide["geo"].isin(REPRICED_2020)
    return wide.loc[~repriced].rename(columns={"quant_inc": "fifth"}).reset_index(drop=True)


def load_ameco_series(zip_path: Path, code: str) -> pd.Series:
    """One AMECO series (all years with a value) from the bulk zip, as floats indexed by year."""
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            text = io.TextIOWrapper(z.open(name), encoding="latin-1")
            header = text.readline().rstrip("\n").split(";")
            for line in text:
                cells = line.rstrip("\n").split(";")
                if cells[0] == code:
                    out = {int(y): float(v) for y, v in zip(header, cells, strict=False) if y.isdigit() and v not in ("NA", "")}
                    return pd.Series(out, name=code).sort_index()
    raise KeyError(code)


def silc(data: Path, dataset: str, **select: str) -> pd.DataFrame:
    """An EU-SILC table restricted to the given dimension codes, member states and the EU27."""
    d = read_jsonstat(data / f"{dataset}.json")
    for k, v in select.items():
        d = d[d[k] == v]
    return d[d["geo"].isin([*MEMBERS, "EU27_2020"])].drop(columns=list(select)).reset_index(drop=True)


# ------------------------------------------------------------------------------------------ cash shares


def cash_shares(wide: pd.DataFrame) -> pd.DataFrame:
    """Add the cash total (per mille of total consumption, imputed rent taken out) and the cash-basis share of each good.

    A share is missing when imputed rent or any code it needs is missing, so no cell is quietly put on a different basis.
    """
    out = wide.copy()
    out["cash_total"] = 1000.0 - out["CP042"]
    for good, codes in GOODS.items():
        num = pd.Series(0.0, index=out.index)
        for code in codes:
            sign, c = (-1.0, code[1:]) if code.startswith("-") else (1.0, code)
            num = num + sign * out[c]
        out[good] = num / out["cash_total"]
    return out


def real_spending(cells: pd.DataFrame, deflator: pd.Series, base: int = 2020) -> pd.Series:
    """Cash consumption per adult equivalent in PPS at the EU price level of ``base``."""
    level = cells["time"].map(deflator / deflator[base])
    return cells["pps_ae"] * (cells["cash_total"] / 1000.0) / level


# ----------------------------------------------------------------------------------------------- OLS


@dataclass
class OLS:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    n: int
    groups: int
    r2: float
    resid: np.ndarray = field(repr=False)

    def coef(self, name: str) -> float:
        return float(self.beta[self.names.index(name)])

    def stderr(self, name: str) -> float:
        return float(self.se[self.names.index(name)])


def ols(X: np.ndarray, y: np.ndarray, names: list[str], groups: np.ndarray | None = None) -> OLS:
    """Least squares with cluster-robust (CR1) standard errors by ``groups``; with no groups, one cluster per row (HC1).

    CR1 scales the sandwich by G/(G-1) · (n-1)/(n-k); with one observation per cluster this is n/(n-k), HC1.
    """
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    g = np.arange(n) if groups is None else np.asarray(groups)
    labels = np.unique(g)
    meat = np.zeros((k, k))
    for lab in labels:
        s = X[g == lab].T @ e[g == lab]
        meat += np.outer(s, s)
    G = len(labels)
    V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    r2 = 1.0 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return OLS(names, beta, np.sqrt(np.diag(V)), n, G, r2, e)


@dataclass
class EngelFit:
    good: str
    slope: float
    slope_se: float
    curvature: float | None
    waves: dict[int, float]
    waves_se: dict[int, float]
    levels: dict[str, float]
    intercept: float
    n: int
    countries: int
    r2: float
    base: int

    def predict(self, geo: str, wave: int, lnx: np.ndarray | float) -> np.ndarray:
        q = 0.0 if self.curvature is None else self.curvature * (np.asarray(lnx) - LNX_CENTRE) ** 2
        return self.intercept + self.levels.get(geo, 0.0) + self.waves.get(wave, 0.0) + self.slope * np.asarray(lnx) + q


# Centre of ln x for the quadratic term (about 9,000 PPS), so the slope keeps its meaning at typical spending.
LNX_CENTRE = 9.1


def engel_fit(
    cells: pd.DataFrame,
    good: str,
    *,
    country_effects: bool = True,
    quadratic: bool = False,
    base: int | None = None,
) -> EngelFit:
    """Fit w = a(t) + g(c) + b ln x (+ c (ln x - centre)^2) on the cells with both the share and ln x; errors clustered by
    country. ``base`` is the wave whose shift is zero (the earliest wave in the sample by default)."""
    d = cells.dropna(subset=[good, "lnx"]).sort_values(["geo", "time", "fifth"])
    waves = sorted(d["time"].unique())
    base = waves[0] if base is None else base
    geos = sorted(d["geo"].unique())
    cols = [np.ones(len(d)), d["lnx"].to_numpy()]
    names = ["const", "lnx"]
    if quadratic:
        cols.append((d["lnx"].to_numpy() - LNX_CENTRE) ** 2)
        names.append("lnx2")
    for t in waves:
        if t != base:
            cols.append((d["time"] == t).to_numpy(float))
            names.append(f"wave{t}")
    if country_effects:
        for c in geos[1:]:
            cols.append((d["geo"] == c).to_numpy(float))
            names.append(f"geo{c}")
    fit = ols(np.column_stack(cols), d[good].to_numpy(), names, d["geo"].to_numpy())
    wave_eff = {t: (0.0 if t == base else fit.coef(f"wave{t}")) for t in waves}
    wave_se = {t: (0.0 if t == base else fit.stderr(f"wave{t}")) for t in waves}
    levels = {c: fit.coef(f"geo{c}") for c in geos[1:]} if country_effects else {}
    return EngelFit(
        good=good,
        slope=fit.coef("lnx"),
        slope_se=fit.stderr("lnx"),
        curvature=fit.coef("lnx2") if quadratic else None,
        waves=wave_eff,
        waves_se=wave_se,
        levels=levels,
        intercept=fit.coef("const"),
        n=fit.n,
        countries=fit.groups,
        r2=fit.r2,
        base=base,
    )


def decompose(w0: float, w1: float, lnx0: float, lnx1: float, fit: EngelFit, t0: int, t1: int) -> dict[str, float]:
    """Split the change in a cell's share between two waves into the move along the curve (b · Δln x), the shift of the
    curve (a(t1) - a(t0)) and what is left. The three parts add up to the observed change."""
    along = fit.slope * (lnx1 - lnx0)
    shift = fit.waves[t1] - fit.waves[t0]
    change = w1 - w0
    return {"change": change, "along": along, "shift": shift, "rest": change - along - shift}


# --------------------------------------------------------------------------------------------- ranks


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation of two aligned series (average ranks for ties), on the rows where both are present."""
    both = pd.concat([a, b], axis=1).dropna()
    ra, rb = both.iloc[:, 0].rank(), both.iloc[:, 1].rank()
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------------------------- wages and prices

# Net earnings were estimated with the OECD tax-benefit model up to this year and by the JRC (EUROMOD) after it;
# Eurostat flags the next year as a break, so no growth rate may span it.
NET_EARNINGS_LAST_CONSISTENT_YEAR = 2023
WAGE_CASES = {"low": "P1_NCH_AW67", "average": "P1_NCH_AW100"}


def load_net_earnings(data: Path) -> pd.DataFrame:
    """Annual net earnings in national currency (euro-fixed for euro-area members) of a single worker without children,
    one column per case in ``WAGE_CASES``, indexed by (geo, year). Years after the 2024 break are kept and must not be
    compared with years before it."""
    n = read_jsonstat(data / "earn_nt_net.json")
    n = n[(n["currency"] == "NAC") & n["geo"].isin([*MEMBERS, "EU27_2020"])]
    wide = n.pivot_table(index=["geo", "time"], columns="ecase", values="value")
    return wide.rename(columns={v: k for k, v in WAGE_CASES.items()})[list(WAGE_CASES)].rename_axis(index=["geo", "year"])


def annual_minimum_wage(halves: pd.DataFrame) -> pd.Series:
    """Annual gross monthly minimum wage: the mean of January (S1) and July (S2), only for years with both halves.
    ``halves`` has columns geo, time ('1999-S1') and value."""
    h = halves.dropna(subset=["value"]).copy()
    h["year"] = h["time"].str[:4].astype(int)
    g = h.groupby(["geo", "year"])["value"].agg(["mean", "count"])
    return g.loc[g["count"] == 2, "mean"].rename("minimum")


def load_minimum_wage(data: Path) -> pd.Series:
    m = read_jsonstat(data / "earn_mw_cur.json")
    m = m[(m["currency"] == "NAC") & m["geo"].isin(MEMBERS)]
    return annual_minimum_wage(m[["geo", "time", "value"]])


def load_prices(eurostat: Path, wages: Path) -> pd.DataFrame:
    """HICP annual averages for all items, food, actual rent and household energy, and the house price index, as
    columns all, food, rent, energy and houses, indexed by (geo, year)."""
    h = read_jsonstat(eurostat / "prc_hicp_aind.json")
    h = h[h["unit"] == "INX_A_AVG"].pivot_table(index=["geo", "time"], columns="coicop", values="value")
    h = h.rename(columns={"CP00": "all", "CP01": "food", "CP041": "rent", "CP045": "energy"})[["all", "food", "rent", "energy"]]
    hp = read_jsonstat(wages / "prc_hpi_a.json")
    hp = hp[(hp["purchase"] == "TOTAL") & (hp["unit"] == "I15_A_AVG")].set_index(["geo", "time"])["value"].rename("houses")
    return h.join(hp, how="outer").rename_axis(index=["geo", "year"])


def purchasing_power_change(wage: pd.Series, price: pd.Series, t0: int, t1: int) -> float:
    """Change in what a wage buys of one good between two years: (W1 / W0) / (P1 / P0) - 1. Missing if any of the four
    values is missing."""
    try:
        w0, w1, p0, p1 = wage[t0], wage[t1], price[t0], price[t1]
    except KeyError:
        return float("nan")
    if any(pd.isna(v) for v in (w0, w1, p0, p1)):
        return float("nan")
    return float((w1 / w0) / (p1 / p0) - 1.0)


def purchasing_power_path(wage: pd.Series, price: pd.Series, base: int, years: list[int]) -> pd.Series:
    """Index (base year = 100) of what a wage buys of one good, for each of ``years``."""
    return pd.Series({t: 100.0 * (1.0 + purchasing_power_change(wage, price, base, t)) for t in years})
