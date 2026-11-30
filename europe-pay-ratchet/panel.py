"""Build the country-year panel from the pinned raw files in data/external/.

All series are annual, 1960-2025 (AMECO outturns; the Commission's forecast years are dropped).

    p      100 x ln(real compensation per employee, deflated by the private consumption deflator)
           (AMECO RWCDC, index): what an employee's pay buys
    y      100 x ln(real GDP per person employed) (AMECO RVGDE): output per worker
    g      p - y, the pay-productivity gap
    s      100 x ln(adjusted wage share, per cent of GDP at market prices) (AMECO ALCD0)
    wedge  g - s = 100 x ln(GDP deflator / private consumption deflator) + a constant
    u      unemployment rate, per cent of the labour force (AMECO ZUTN)
    du     change in u from the year before, computed within one source (see the German splice)
    ud     trade union density, per cent of employees (OECD DF_TUD); interior gaps of up to three
           years filled by linear interpolation, longer gaps left missing

The identity g = s + wedge holds exactly because ALCD0 is compensation per employee over nominal GDP
per person employed: (W / Pc) / (Y / Py) = (W / Y) x (Py / Pc).

Germany: AMECO publishes West Germany (D_W) up to 1991 and unified Germany (DEU) from 1991, and links
the DEU index series (RWCDC and the deflators) backwards with West German growth rates. Real GDP per
person employed and the wage share are chained the same way here: West German changes up to 1991,
German changes from 1992. Unemployment levels are West German up to 1990 and German from 1991; its
annual change is West German up to 1991 and German from 1992, so no change crosses the two sources.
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

# The fifteen EU members of 1995 without the United Kingdom (no longer a member), Ireland (GDP per
# worker distorted by multinational accounting since 2015) and Luxembourg (close to half of its
# employees live abroad). All twelve have the six AMECO series for every year 1960-2025.
COUNTRIES = ["AUT", "BEL", "DEU", "DNK", "ESP", "FIN", "FRA", "GRC", "ITA", "NLD", "PRT", "SWE"]
NAMES = {
    "AUT": "Austria",
    "BEL": "Belgium",
    "DEU": "Germany",
    "DNK": "Denmark",
    "ESP": "Spain",
    "FIN": "Finland",
    "FRA": "France",
    "GRC": "Greece",
    "ITA": "Italy",
    "NLD": "Netherlands",
    "PRT": "Portugal",
    "SWE": "Sweden",
}
AMECO_CODES = {
    "1.0.0.0.ZUTN": "u",
    "3.1.0.0.RWCDC": "pay",
    "1.1.0.0.RVGDE": "prod",
    "1.0.0.0.ALCD0": "ws",
    "3.1.0.0.PCPH": "pc",
    "3.1.0.0.PVGD": "py",
}
FIRST, LAST = 1960, 2025
SPLICE = 1991  # last year of the West German series used for changes


def read_ameco(path: Path = EXT / "ameco0.zip") -> pd.DataFrame:
    """The six AMECO series for the panel countries and West Germany, indexed by (country, year)."""
    keep = set(COUNTRIES) | {"D_W"}
    rows = []
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            reader = csv.reader(io.StringIO(z.read(member).decode("latin-1")), delimiter=";")
            header = next(reader)
            years = [int(h) for h in header[5:] if h.strip().isdigit()]
            for rec in reader:
                country, _, code = rec[0].partition(".")
                if country not in keep or code not in AMECO_CODES:
                    continue
                for year, cell in zip(years, rec[5 : 5 + len(years)], strict=False):
                    cell = cell.strip()
                    if FIRST <= year <= LAST and cell not in ("", "NA"):
                        rows.append((country, year, AMECO_CODES[code], float(cell)))
    d = pd.DataFrame(rows, columns=["c", "t", "var", "value"])
    return d.pivot_table(index=["c", "t"], columns="var", values="value").sort_index()


def _chain(west: pd.Series, unified: pd.Series) -> pd.Series:
    """ln level built from West German changes up to SPLICE and German changes after it."""
    dl = np.log(unified).diff()
    dl.loc[:SPLICE] = np.log(west).diff().loc[:SPLICE]
    first = west.first_valid_index()
    out = np.log(west.loc[first]) + dl.loc[first + 1 :].cumsum()
    out.loc[first] = np.log(west.loc[first])
    return out.sort_index()


def country_series(raw: pd.DataFrame, c: str) -> pd.DataFrame:
    years = pd.RangeIndex(FIRST, LAST + 1, name="t")
    d = raw.loc[c].reindex(years)
    if c == "DEU":
        w = raw.loc["D_W"].reindex(years)
        ln_prod = _chain(w["prod"], d["prod"])
        ln_ws = _chain(w["ws"], d["ws"])
        du = d["u"].diff()
        du.loc[:SPLICE] = w["u"].diff().loc[:SPLICE]
        u = pd.concat([w["u"].loc[: SPLICE - 1], d["u"].loc[SPLICE:]])
    else:
        ln_prod, ln_ws, u = np.log(d["prod"]), np.log(d["ws"]), d["u"]
        du = u.diff()
    out = pd.DataFrame(
        {
            "p": 100 * np.log(d["pay"]),
            "y": 100 * ln_prod,
            "s": 100 * ln_ws,
            "u": u,
            "du": du,
            "price_ratio": 100 * np.log(d["py"] / d["pc"]),
        },
        index=years,
    )
    out["g"] = out.p - out.y
    out["wedge"] = out.g - out.s
    return out


def build_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Long panel indexed by (c, t) with p, y, g, s, wedge, u, du and the identity check column."""
    return pd.concat({c: country_series(raw, c) for c in COUNTRIES}, names=["c", "t"])


def identity_error(panel: pd.DataFrame) -> float:
    """Largest deviation of wedge - 100 ln(Py/Pc) from its country mean (zero up to rounding)."""
    dev = panel.wedge - panel.price_ratio
    return float((dev - dev.groupby(level="c").transform("mean")).abs().max())


def fill_short_gaps(s: pd.Series, max_gap: int = 3) -> pd.Series:
    """Linear interpolation of interior gaps of at most max_gap years; longer gaps stay missing."""
    filled = s.interpolate(limit_area="inside")
    run_id = s.notna().cumsum()
    run_len = s.isna().groupby(run_id).transform("sum")
    return filled.mask(s.isna() & (run_len > max_gap))


def read_union(path: Path = EXT / "tud_europe12.csv") -> pd.Series:
    """Trade union density (per cent of employees), short gaps filled, indexed by (c, t)."""
    d = pd.read_csv(path, usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    wide = d.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE").reindex(range(FIRST, LAST + 1))
    wide = wide.reindex(columns=COUNTRIES).apply(fill_short_gaps)
    wide.index.name, wide.columns.name = "t", "c"
    return wide.stack().rename("ud").swaplevel().sort_index()


def europe_average(panel: pd.DataFrame, base: int = 1970) -> pd.DataFrame:
    """Unweighted twelve-country average: mean yearly change of each log series, cumulated and set to
    zero in the base year; unemployment is the mean rate."""
    logs = ["p", "y", "g", "s", "wedge"]
    ch = panel[logs].groupby(level="c").diff().groupby(level="t").mean()
    lvl = ch.fillna(0.0).cumsum()
    lvl = lvl - lvl.loc[base]
    lvl["u"] = panel.u.groupby(level="t").mean()
    lvl["du"] = panel.du.groupby(level="t").mean()
    return lvl


def load(union: bool = True) -> pd.DataFrame:
    panel = build_panel(read_ameco())
    if union:
        panel = panel.join(read_union(), how="left")
    return panel
