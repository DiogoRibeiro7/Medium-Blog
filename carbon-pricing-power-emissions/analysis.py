"""The designs of the article: panels, donor pools, periods and every fit, shared by the numbers and the figures.

United States (RGGI). Treated: the nine states that took part in every year since 2009 (CT, DE, MA, MD, ME, NH, NY,
RI, VT), as one aggregate. Donors: every other state, except the two that joined later or left and came back (NJ, VA),
the one that joined on paper (PA, also a neighbour), the two with their own carbon markets for power (CA from 2013, WA
from 2023), the two islanded grids (AK, HI), DC and Puerto Rico, and any state whose power sector emitted less than
1 Mt a year on average before 2009 (Idaho). Outcome: log of power-sector CO2 (EIA). Pre-period 1990-2008, post 2009-2024.

Europe (UK Carbon Price Support). Treated: the United Kingdom, CO2 from inventory category 1.A.1.a (DESNZ). Donors:
the EU-27 and Norway (all inside the EU ETS), CO2 from the same category (Eurostat), without countries below 1 Mt a year
before 2013. Switzerland, Iceland and Türkiye are outside the EU ETS or linked late and are left out. Pre-period
2000-2012, post 2013-2020 (the UK left the EU ETS for its own UK ETS in 2021, so 2021-2024 is reported on its own).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

import data as D
import methods as M

US_PRE = list(range(1990, 2009))
US_POST = list(range(2009, 2025))
US_EXCLUDED = ["NJ", "VA", "PA", "CA", "WA", "AK", "HI", "DC", "PR"]
UK_PRE = list(range(2000, 2013))
UK_POST = list(range(2013, 2021))
UK_LATER = list(range(2021, 2025))
EU_EXCLUDED = ["EU27_2020", "CH", "IS", "TR", "UK"]
MIN_MT = 1.0
SEED = 20090101
DRAWS = 2000


@dataclass
class Design:
    name: str
    panel: pd.DataFrame  # log outcome, years x units, treated unit first
    treated: str
    pre: list[int]
    post: list[int]

    @property
    def donors(self) -> list[str]:
        return [c for c in self.panel.columns if c != self.treated]

    def fit(self, method: str, pre: list[int] | None = None, post: list[int] | None = None) -> M.Fit:
        return M.ESTIMATORS[method](self.panel[self.treated], self.panel[self.donors], pre or self.pre, post or self.post)


# --------------------------------------------------------------------------------------------------------------------
# United States
# --------------------------------------------------------------------------------------------------------------------


@cache
def us_wide() -> pd.DataFrame:
    """Power-sector CO2 by state, Mt, years x states."""
    return D.us_emissions().pivot(index="year", columns="state", values="co2")


@cache
def us_donors() -> list[str]:
    w = us_wide()
    pool = [s for s in w.columns if s not in US_EXCLUDED + D.RGGI_ALWAYS]
    return [s for s in pool if w.loc[US_PRE, s].mean() >= MIN_MT]


def us_small() -> list[str]:
    w = us_wide()
    return [s for s in w.columns if s not in US_EXCLUDED + D.RGGI_ALWAYS and w.loc[US_PRE, s].mean() < MIN_MT]


def aggregate_panel(wide: pd.DataFrame, treated: list[str], donors: list[str], name: str = "RGGI") -> pd.DataFrame:
    """Log of the treated states' total and log of each donor, years x units."""
    return pd.concat([np.log(wide[treated].sum(axis=1)).rename(name), np.log(wide[donors])], axis=1)


@cache
def rggi() -> Design:
    return Design("RGGI", aggregate_panel(us_wide(), D.RGGI_ALWAYS, us_donors()), "RGGI", US_PRE, US_POST)


def us_long(treated_states: list[str] | None = None) -> pd.DataFrame:
    """State-year panel for two-way fixed effects: RGGI states except Vermont (almost no fossil plants) and donors."""
    treated_states = treated_states or [s for s in D.RGGI_ALWAYS if s != "VT"]
    w = us_wide()
    keep = treated_states + us_donors()
    long = w[keep].rename_axis(index="year", columns="unit").stack().rename("co2").reset_index()
    long["ly"] = np.log(long["co2"])
    long["treated"] = long["unit"].isin(treated_states)
    long["d"] = (long["treated"] & (long["year"] >= 2009)).astype(float)
    long["w"] = long["unit"].map(w.loc[US_PRE, keep].mean())
    return long


def us_series(kind: str) -> pd.DataFrame:
    """Generation or retail sales (TWh), years x states, 1990-2024."""
    if kind == "gen":
        tab = D.us_mix().pivot(index="year", columns="state", values="gen")
    else:
        tab = D.us_sales().pivot(index="year", columns="state", values="sales")
    return tab.loc[1990:2024]


def rggi_on(kind: str) -> Design:
    tab = us_series(kind)
    return Design(f"RGGI {kind}", aggregate_panel(tab, D.RGGI_ALWAYS, us_donors()), "RGGI", US_PRE, US_POST)


def new_jersey() -> Design:
    w = us_wide()
    panel = pd.concat([np.log(w["NJ"]).rename("NJ"), np.log(w[us_donors()])], axis=1)
    return Design("NJ", panel, "NJ", US_PRE, US_POST)


# --------------------------------------------------------------------------------------------------------------------
# Europe
# --------------------------------------------------------------------------------------------------------------------


@cache
def eu_wide() -> pd.DataFrame:
    return D.europe_power_co2()


@cache
def eu_donors(pre: tuple[int, ...] = tuple(UK_PRE)) -> list[str]:
    w = eu_wide()
    pool = [c for c in w.columns if c not in EU_EXCLUDED]
    return [c for c in pool if w.loc[list(pre), c].mean() >= MIN_MT]


def eu_small() -> list[str]:
    w = eu_wide()
    return [c for c in w.columns if c not in EU_EXCLUDED and w.loc[UK_PRE, c].mean() < MIN_MT]


@cache
def uk() -> Design:
    w = eu_wide()
    panel = pd.concat([np.log(w["UK"]), np.log(w[eu_donors()])], axis=1)
    return Design("UK", panel, "UK", UK_PRE, UK_POST)


def uk_from(start: int) -> Design:
    pre = list(range(start, 2013))
    w = eu_wide()
    panel = pd.concat([np.log(w["UK"]), np.log(w[eu_donors(tuple(pre))])], axis=1)
    return Design(f"UK from {start}", panel, "UK", pre, UK_POST)


def uk_lifecycle() -> Design:
    """Same design with Ember's lifecycle emissions (generation times fixed factors) as the outcome."""
    mix = D.ember_mix().pivot(index="year", columns="geo", values="lifecycle_mt")
    donors = [c for c in eu_donors() if c in mix.columns]
    panel = np.log(mix[["UK", *donors]].loc[1990:2024])
    return Design("UK lifecycle", panel, "UK", UK_PRE, UK_POST)


def weighted(values: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Donor values combined with synthetic-control weights (for shares, which need no intercept)."""
    return values[weights.index] @ weights


def exposure_panel() -> tuple[pd.DataFrame, pd.Series]:
    """EU ETS exposure design: log 1.A.1.a CO2 of the donors from 2005 and their carbon intensity in 2015-2017."""
    mix = D.ember_mix()
    m = mix[mix["year"].between(2015, 2017)].groupby("geo")[["lifecycle_mt", "gen"]].sum()
    intensity = (m["lifecycle_mt"] / m["gen"]).rename("intensity")  # kg CO2e per kWh
    w = eu_wide()
    donors = eu_donors()
    long = np.log(w[donors]).rename_axis(index="year", columns="unit").stack().rename("ly").reset_index()
    long = long[long["year"] >= 2005].reset_index(drop=True)
    long["dose"] = long["unit"].map(intensity)
    return long, intensity[donors]


def exposure_event(long: pd.DataFrame, ref: int = 2017) -> M.Regression:
    d = long.copy()
    names = []
    for y in sorted(d["year"].unique()):
        if y == ref:
            continue
        n = f"y{y}"
        d[n] = d["dose"] * (d["year"] == y)
        names.append(n)
    return M.twfe(d, "ly", names)
