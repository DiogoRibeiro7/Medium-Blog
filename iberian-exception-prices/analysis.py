"""The designs of the article: panel, donor pool, periods and every fit, shared by the numbers and the figures.

Treated unit: Spain. Outcome: log of the monthly average day-ahead price (Ember). The gas price adjustment mechanism
(the "Iberian exception") applied from 15 June 2022 to the end of 2023 in Spain and Portugal, so June 2022 is a
transition month that belongs to neither period.

Periods. Pre-period: January 2019 to May 2022 (41 months). Post-period: July 2022 to December 2023 (18 months), split
by what the CNMC files show: a binding period (July 2022 to January 2023), when consumers paid a positive adjustment
cost every month, and a slack period (February to December 2023), when the cost was zero or a small settlement because
gas traded below the reference price. If the mechanism is what moved Spain's price, the gap should shrink in the slack
period.

Donors: the other EU member states and Norway with a complete monthly series in Ember, except Portugal (treated as
well, one Iberian market), France (Spain's main export market, whose price the mechanism may have moved) and Luxembourg
(the same bidding zone as Germany, hence the same price). Countries outside the EU's internal electricity market rules
(Switzerland, the United Kingdom after 2020, the Western Balkans) are left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

import data as D
import methods as M

TREATED = "Spain"
START = pd.Timestamp("2019-01-01")
PRE_END = pd.Timestamp("2022-05-01")
TRANSITION = pd.Timestamp("2022-06-01")
BINDING = list(pd.date_range("2022-07-01", "2023-01-01", freq="MS"))
SLACK = list(pd.date_range("2023-02-01", "2023-12-01", freq="MS"))
POST = BINDING + SLACK
END = POST[-1]
START_DAY = pd.Timestamp("2022-06-15")  # first delivery day under the mechanism

EU_NO = [
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark", "Estonia", "Finland", "France", "Germany",
    "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland",
    "Portugal", "Romania", "Slovakia", "Slovenia", "Spain", "Sweden", "Norway",
]  # fmt: skip
LEFT_OUT = {"Portugal": "treated as well", "France": "export market", "Luxembourg": "same bidding zone as Germany"}
WINDOWS = {"post": POST, "binding": BINDING, "slack": SLACK}


def months(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS"))


PRE = months(START, PRE_END)


@dataclass
class Design:
    name: str
    panel: pd.DataFrame  # log outcome, months x units, treated unit first
    treated: str
    pre: list[pd.Timestamp]
    post: list[pd.Timestamp]

    @property
    def donors(self) -> list[str]:
        return [c for c in self.panel.columns if c != self.treated]

    def fit(self, method: str, post: list[pd.Timestamp] | None = None) -> M.Fit:
        return M.ESTIMATORS[method](self.panel[self.treated], self.panel[self.donors], self.pre, post or self.post)


@cache
def complete(start: pd.Timestamp = START) -> list[str]:
    """EU member states and Norway with a monthly price in every month from start to December 2023."""
    p = D.prices().loc[months(start, END)]
    return [c for c in EU_NO if c in p.columns and p[c].notna().all()]


def donors(include_france: bool = False, start: pd.Timestamp = START) -> list[str]:
    left = set(LEFT_OUT) - ({"France"} if include_france else set())
    return [c for c in complete(start) if c != TREATED and c not in left]


def design(
    treated: str = TREATED,
    start: pd.Timestamp = START,
    include_france: bool = False,
    outcome: pd.Series | None = None,
    name: str | None = None,
) -> Design:
    """Log monthly prices from start to December 2023, treated unit first; outcome replaces the treated series."""
    pool = [c for c in donors(include_france, start) if c != treated]  # Spain and Portugal are never donors
    p = D.prices().loc[months(start, END)]
    y1 = p[treated] if outcome is None else outcome.loc[months(start, END)]
    panel = np.log(pd.concat([y1.rename(treated), p[pool]], axis=1))
    return Design(name or treated, panel, treated, months(start, PRE_END), POST)


@cache
def spain() -> Design:
    return design()


# --------------------------------------------------------------------------------------------------------------------
# Prices with the mechanism's cost added back
# --------------------------------------------------------------------------------------------------------------------


def all_in(kind: str = "all") -> pd.Series:
    """Spain's day-ahead price plus the mechanism's unit cost, EUR/MWh, monthly.

    kind "all": the cost averaged over all consumers (CNMC final-price components, every month of 2022 and 2023);
    kind "non_exempt": the simple mean of the hourly cost paid by non-exempt energy (published for June 2022 to
    January 2023 only; later months are missing). Before June 2022 both equal the day-ahead price.
    """
    p = D.prices()[TREATED].copy()
    if kind == "all":
        add = D.cnmc_components()["adjustment"]
    elif kind == "non_exempt":
        add = D.non_exempt_monthly()["cost"]
    else:
        raise ValueError(kind)
    out = p.copy()
    out.loc[out.index >= TRANSITION] = np.nan
    out.loc[add.index] = p.loc[add.index] + add
    return out


# --------------------------------------------------------------------------------------------------------------------
# Daily check around 15 June 2022
# --------------------------------------------------------------------------------------------------------------------


def daily_gap(weights: pd.Series) -> pd.Series:
    """Log of Spain's daily price over the weighted mean of the donors' daily prices, with the monthly SC weights.

    A weighted arithmetic mean (not a weighted mean of logs, as in the monthly fit) because a few donor days have a
    zero or negative average price. Only differences of this gap over time are used, so its level does not matter.
    """
    d = D.daily_prices().loc[START : END + pd.offsets.MonthEnd(0)]
    used = weights[weights > 1e-3]
    return np.log(d[TREATED] / (d[used.index] @ (used / used.sum())))


def jump(gap: pd.Series, day: pd.Timestamp, before: int = 14, after: int = 16) -> float:
    """Mean gap over [day, day + after) minus mean gap over [day - before, day)."""
    a = gap.loc[day : day + pd.Timedelta(days=after - 1)]
    b = gap.loc[day - pd.Timedelta(days=before) : day - pd.Timedelta(days=1)]
    return float(a.mean() - b.mean())


def placebo_jumps(gap: pd.Series, before: int = 14, after: int = 16) -> pd.Series:
    """The same jump at every day whose two windows fall inside the pre-period (January 2019 to May 2022)."""
    first = START + pd.Timedelta(days=before)
    last = PRE_END + pd.offsets.MonthEnd(0) - pd.Timedelta(days=after - 1)
    days = pd.date_range(first, last, freq="D")
    return pd.Series([jump(gap, d, before, after) for d in days], index=days)


# --------------------------------------------------------------------------------------------------------------------
# Generation, trade and demand
# --------------------------------------------------------------------------------------------------------------------


def year_earlier(window: list[pd.Timestamp]) -> list[pd.Timestamp]:
    return [m - pd.DateOffset(years=1) for m in window]


def twh(source: str, area: str, window: list[pd.Timestamp]) -> float:
    """Total over the months of window; a source a country does not report (Portugal has no nuclear) counts as zero."""
    w = D.generation_wide(source)
    return float(w.loc[window, area].sum()) if area in w.columns else 0.0


def donor_twh(source: str, window: list[pd.Timestamp], pool: list[str] | None = None) -> float:
    pool = pool or donors()
    return float(D.generation_wide(source).reindex(columns=pool, fill_value=0.0).loc[window].sum().sum())
