"""Where a social security surplus comes from, and how it changed.

The balance of the social security funds splits exactly into

    B9 = contributions + transfers from the rest of government + property income + other revenue
         - social benefits - transfers to the rest of government - other expenditure

with contributions = D61REC, transfers within general government received and paid = D73REC and D73PAY (current
transfers between subsectors), property income = D4REC, social benefits = D62PAY plus social transfers in kind bought
on the market (D632PAY). "Other" revenue and expenditure are what is left of total revenue (TR) and expenditure (TE),
so the identity holds by construction and the published balance is reproduced.
"""

from __future__ import annotations

import pandas as pd

COMPONENTS = ["contributions", "transfers_in", "property_income", "other_revenue", "benefits", "transfers_out", "other_expenditure"]
SIGN = {"contributions": 1, "transfers_in": 1, "property_income": 1, "other_revenue": 1, "benefits": -1, "transfers_out": -1, "other_expenditure": -1}


def components(acc: pd.DataFrame) -> pd.DataFrame:
    """Components of the balance by year from a sector's accounts (columns are Eurostat item codes)."""
    a = acc.fillna(0.0)
    out = pd.DataFrame(index=acc.index)
    out["contributions"] = a["D61REC"]
    out["transfers_in"] = a["D73REC"]
    out["property_income"] = a["D4REC"]
    out["other_revenue"] = a["TR"] - out["contributions"] - out["transfers_in"] - out["property_income"]
    out["benefits"] = a["D62PAY"] + a.get("D632PAY", 0.0)
    out["transfers_out"] = a["D73PAY"]
    out["other_expenditure"] = a["TE"] - out["benefits"] - out["transfers_out"]
    out["balance"] = sum(SIGN[c] * out[c] for c in COMPONENTS)
    return out


def change(comp: pd.DataFrame, start: int, end: int) -> pd.Series:
    """Signed contribution of each component to the change in the balance between two years; they add up to it."""
    d = comp.loc[end] - comp.loc[start]
    out = pd.Series({c: SIGN[c] * d[c] for c in COMPONENTS})
    out["balance"] = d["balance"]
    return out


def own_balance(comp: pd.DataFrame) -> pd.Series:
    """Balance without the net transfers received from the rest of government."""
    return comp["balance"] - comp["transfers_in"] + comp["transfers_out"]
