"""Build the country-year panel and the American survey series from the pinned raw files in data/external/.

Country panel (1960 onwards; one row per country and year):
    top1       share of pre-tax national income received by the top 1%, per cent (WID, via the
               Our World in Data mirror of WID's pre-tax distributional national accounts)
    top1_fisc  top 1% share of fiscal income, per cent (World Wealth and Income Database 2018 file,
               same mirror); used only as a check on top1
    wage       adjusted wage share, per cent of GDP at market prices (AMECO ALCD0); West Germany
               (D_W) up to 1990 and Germany from 1991
    unemp      unemployment rate, per cent of the labour force (AMECO ZUTN), same German splice
    union      trade union density, per cent of employees (OECD DF_TUD)
    life       life expectancy at birth, both sexes, years (OECD DF_LE)

American survey series: ANES cumulative file 1948-2016 (weighted shares by year) and the GSS
interpersonal-trust series 1972-2018 as published in the Our World in Data mirror.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXT = HERE / "data" / "external"

TREATED = ["USA", "GBR"]
# Continental and Nordic Western Europe: the countries that kept a coordinated postwar settlement
# and had democratic governments throughout 1960-1979 (so Spain, Portugal and Greece are out).
EUROPE = ["AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "ITA", "NLD", "NOR", "SWE", "CHE"]
COUNTRIES = TREATED + EUROPE
NAMES = {
    "USA": "United States",
    "GBR": "United Kingdom",
    "AUT": "Austria",
    "BEL": "Belgium",
    "DNK": "Denmark",
    "FIN": "Finland",
    "FRA": "France",
    "DEU": "Germany",
    "ITA": "Italy",
    "NLD": "Netherlands",
    "NOR": "Norway",
    "SWE": "Sweden",
    "CHE": "Switzerland",
}
OWID_NAME_TO_ISO = {v: k for k, v in NAMES.items()}
AMECO_CODES = {"ALCD0": ("1.0.0.0.ALCD0", "wage"), "ZUTN": ("1.0.0.0.ZUTN", "unemp")}


def read_wid(path: Path = EXT / "wid_pretax.csv") -> pd.Series:
    d = pd.read_csv(path, usecols=["Entity", "Year", "P99-P100 - share of the top 1%"])
    d = d[d.Entity.isin(OWID_NAME_TO_ISO)]
    d = d.assign(c=d.Entity.map(OWID_NAME_TO_ISO), y=d.Year.astype(int))
    return d.set_index(["c", "y"])["P99-P100 - share of the top 1%"].rename("top1")


def read_wwid_fiscal(path: Path = EXT / "wwid_top_fiscal.csv") -> pd.Series:
    d = pd.read_csv(path)
    d = d[d.Entity.isin(OWID_NAME_TO_ISO)]
    d = d.assign(c=d.Entity.map(OWID_NAME_TO_ISO), y=d.Year.astype(int))
    # stored as a fraction of one
    return (100 * d.set_index(["c", "y"])["Share of Top 1% in Pre-tax national income"]).rename("top1_fisc")


def read_ameco(path: Path = EXT / "ameco0.zip", last_year: int = 2025) -> pd.DataFrame:
    """ALCD0 and ZUTN for the panel countries; outturns only (forecast years dropped)."""
    wanted = {suffix: name for suffix, name in AMECO_CODES.values()}
    rows = []
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            text = z.read(member).decode("latin-1")
            reader = csv.reader(io.StringIO(text), delimiter=";")
            header = next(reader)
            years = [int(h) for h in header[5:] if h.strip().isdigit()]
            for rec in reader:
                if not rec or "." not in rec[0]:
                    continue
                area, suffix = rec[0].split(".", 1)
                if suffix not in wanted or area not in COUNTRIES + ["D_W"]:
                    continue
                for y, v in zip(years, rec[5 : 5 + len(years)], strict=False):
                    if y > last_year:
                        continue
                    try:
                        rows.append((area, y, wanted[suffix], float(v)))
                    except ValueError:
                        pass
    d = pd.DataFrame(rows, columns=["c", "y", "var", "x"]).pivot_table(index=["c", "y"], columns="var", values="x")
    # Germany: West Germany up to 1990, unified Germany from 1991.
    west = d.loc["D_W"]
    west = west[west.index <= 1990]
    unified = d.loc["DEU"]
    unified = unified[unified.index >= 1991]
    germany = pd.concat([west, unified])
    germany.index = pd.MultiIndex.from_product([["DEU"], germany.index], names=["c", "y"])
    d = pd.concat([d.drop(index=["D_W", "DEU"], level="c"), germany]).sort_index()
    return d


def read_union(path: Path = EXT / "tud.csv") -> pd.Series:
    d = pd.read_csv(path)
    d = d[(d.MEASURE == "TUD") & (d.UNIT_MEASURE == "PT_SAL") & d.REF_AREA.isin(COUNTRIES)]
    return d.set_index([d.REF_AREA.rename("c"), d.TIME_PERIOD.astype(int).rename("y")])["OBS_VALUE"].rename("union")


def read_life(path: Path = EXT / "le.csv") -> pd.Series:
    d = pd.read_csv(path)
    d = d[(d.MEASURE == "LFEXP") & (d.AGE == "Y0") & (d.SEX == "_T") & d.REF_AREA.isin(COUNTRIES)]
    return d.set_index([d.REF_AREA.rename("c"), d.TIME_PERIOD.astype(int).rename("y")])["OBS_VALUE"].rename("life")


def build_panel(first: int = 1960) -> pd.DataFrame:
    parts = [read_wid(), read_wwid_fiscal(), read_ameco(), read_union(), read_life()]
    p = pd.concat(parts, axis=1).sort_index()
    p = p[p.index.get_level_values("y") >= first]
    return p


def balanced_group(panel: pd.DataFrame, var: str, first: int, last: int, pool: list[str] = EUROPE) -> list[str]:
    """Countries in `pool` with no missing value of `var` in first..last."""
    years = range(first, last + 1)
    keep = []
    for c in pool:
        try:
            s = panel.loc[c, var].reindex(years)
        except KeyError:
            continue
        if s.notna().all():
            keep.append(c)
    return keep


def wide(panel: pd.DataFrame, var: str, countries: list[str], first: int, last: int) -> pd.DataFrame:
    """Years x countries for one variable."""
    w = panel[var].unstack("c").reindex(range(first, last + 1))
    return w[countries]


# ---------------------------------------------------------------- American surveys


def read_anes(path: Path = EXT / "timeseries_cum.rda") -> pd.DataFrame:
    import rdata

    parsed = rdata.parser.parse_file(path)
    conv = rdata.conversion.convert(parsed)
    d = conv["timeseries_cum"]
    keep = {
        "VCF0004": "year",
        "VCF0604": "trust",  # 1 never, 2 some of the time, 3 most of the time, 4 just about always, 9 DK
        "VCF0303": "pid3",  # 1 Democrat (incl. leaners), 2 independent, 3 Republican
        "VCF0106": "race",  # 1 white, 2 Black, 3 other
        "VCF0113": "south",  # 1 South (political definition), 2 non-South
        "VCF0704a": "vote",  # two-party presidential vote: 1 Democrat, 2 Republican
        "VCF0009z": "w",
    }
    d = d[list(keep)].rename(columns=keep)
    d = d.apply(pd.to_numeric, errors="coerce")
    d["trust_gov"] = np.where(d.trust.isin([3, 4]), 1.0, np.where(d.trust.isin([1, 2]), 0.0, np.nan))
    d["dem"] = np.where(d.pid3 == 1, 1.0, np.where(d.pid3.isin([2, 3]), 0.0, np.nan))
    d["rep"] = np.where(d.pid3 == 3, 1.0, np.where(d.pid3.isin([1, 2]), 0.0, np.nan))
    d["dem_vote"] = np.where(d.vote == 1, 1.0, np.where(d.vote == 2, 0.0, np.nan))
    return d


def weighted_share(g: pd.DataFrame, col: str) -> float:
    g = g[[col, "w"]].dropna()
    g = g[g.w > 0]
    if g.empty:
        return np.nan
    return float(np.average(g[col], weights=g.w))


ANES_GROUPS = {
    "all": lambda d: d,
    "white_south": lambda d: d[(d.race == 1) & (d.south == 1)],
    "white_nonsouth": lambda d: d[(d.race == 1) & (d.south == 2)],
    "black": lambda d: d[d.race == 2],
}


def anes_series(d: pd.DataFrame) -> pd.DataFrame:
    """Weighted shares by year: trust in government (all) and party identification by group."""
    out = []
    for y, g in d.groupby("year"):
        row = {"year": int(y), "trust_gov": weighted_share(g, "trust_gov")}
        for name, f in ANES_GROUPS.items():
            sub = f(g)
            row[f"dem_{name}"] = weighted_share(sub, "dem")
            row[f"rep_{name}"] = weighted_share(sub, "rep")
            row[f"trust_{name}"] = weighted_share(sub, "trust_gov")
            row[f"vote_{name}"] = weighted_share(sub, "dem_vote")
        out.append(row)
    s = pd.DataFrame(out).set_index("year").sort_index()
    s["south_gap"] = s["dem_white_south"] - s["dem_white_nonsouth"]
    return s


def read_gss_trust(path: Path = EXT / "gss_trust.csv") -> pd.Series:
    """Share answering that most people can be trusted, per cent, GSS 1972-2018."""
    d = pd.read_csv(path)
    d = d[d.Entity == "United States"]
    return d.set_index(d.Year.astype(int).rename("year"))["Interpersonal Trust (%)"].rename("gss_trust")
