"""Small, tested building blocks: splicing, weighted aggregation, group shares and propensities to consume."""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ["B50", "D6", "D7", "D8", "D9", "D10"]
GROUP_LABELS = {"B50": "Bottom 50%", "MID40": "Middle 40% (deciles 6 to 9)", "D10": "Top 10%"}


def splice(early: pd.Series, late: pd.Series, year: int) -> pd.Series:
    """Join two series of the same concept: ``late`` from ``year`` on, ``early`` before it, rescaled so that the two
    agree in ``year`` (the ratio of their values in that year)."""
    ratio = late.loc[year] / early.loc[year]
    out = early.loc[: year - 1] * ratio
    return pd.concat([out, late.loc[year:]]).dropna()


def weighted_ratio(numerator_pct: pd.DataFrame, base: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a ratio across countries. ``numerator_pct`` holds each country's value in percent of ``base`` (for
    example household debt in % of disposable income), ``denominator`` the level the aggregate is expressed against
    (for example GDP). Returns, by year, 100 x sum(numerator) / sum(denominator) over the countries with both, and the
    share of the denominator those countries cover."""
    level = numerator_pct / 100 * base
    ok = level.notna() & denominator.notna()
    num = level.where(ok).sum(axis=1)
    den = denominator.where(ok).sum(axis=1)
    return pd.DataFrame({"value": 100 * num / den, "coverage": den / denominator.sum(axis=1)})


def group_shares(row: pd.Series) -> pd.Series:
    """Shares (%) of a holding across the bottom 50%, the middle 40% (deciles 6 to 9) and the top 10%."""
    tot = row[GROUPS].sum()
    return pd.Series({"B50": row["B50"], "MID40": row[["D6", "D7", "D8", "D9"]].sum(), "D10": row["D10"]}) / tot * 100


def propensities(quint: pd.DataFrame) -> pd.Series:
    """From one country-year of the distributional accounts (rows QG1..QG5, columns B6G_B disposable income, B8G_B
    saving, D1_C compensation of employees, D4_C property income received), the average propensity to consume of each
    quintile (1 - saving / disposable income) and the propensity to consume of a euro of wages and of a euro of property
    income, each weighted by how that income is spread across quintiles."""
    q = quint.loc[["QG1", "QG2", "QG3", "QG4", "QG5"]]
    apc = 1 - q["B8G_B"] / q["B6G_B"]
    out = {f"apc_{g}": v for g, v in apc.items()}
    out["apc_wages"] = float((q["D1_C"] / q["D1_C"].sum() * apc).sum())
    out["apc_property"] = float((q["D4_C"] / q["D4_C"].sum() * apc).sum())
    out["apc_all"] = float((q["B6G_B"] / q["B6G_B"].sum() * apc).sum())
    out["top_share_saving"] = float(q.loc["QG5", "B8G_B"] / q["B8G_B"].sum())
    out["top_share_property"] = float(q.loc["QG5", "D4_C"] / q["D4_C"].sum())
    out["top_share_wages"] = float(q.loc["QG5", "D1_C"] / q["D1_C"].sum())
    return pd.Series(out)


def change_over(series: pd.Series, horizon: int) -> pd.Series:
    """Change in a series over the previous ``horizon`` periods (x_t - x_{t-h})."""
    return series - series.shift(horizon)


def log_growth(series: pd.Series, horizon: int) -> pd.Series:
    """100 x log growth over the next ``horizon`` periods, dated at the start (log x_{t+h} - log x_t)."""
    return 100 * (np.log(series.shift(-horizon)) - np.log(series))
