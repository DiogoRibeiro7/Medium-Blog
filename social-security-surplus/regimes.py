"""Who produces a general government surplus: four regimes for a country-year.

With *b* the general government balance and *s* the balance of the social security funds (both in percent of GDP),
the rest of government has the balance *b* - *s*. A country-year falls in one of four regimes:

* ``surplus_without_ss``: *b* >= 0 and *b* - *s* >= 0, the rest of government is in surplus or balance on its own;
* ``surplus_from_ss``: *b* >= 0 and *b* - *s* < 0, the headline surplus exists only because of social security;
* ``deficit_cushioned``: *b* < 0 and *s* > 0, a deficit that would be larger without social security;
* ``deficit_both``: *b* < 0 and *s* <= 0.

A missing social security balance leaves the year unclassified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORDER = ["surplus_without_ss", "surplus_from_ss", "deficit_cushioned", "deficit_both"]
LABELS = {
    "surplus_without_ss": "Surplus, rest of government in surplus too",
    "surplus_from_ss": "Surplus only because of social security",
    "deficit_cushioned": "Deficit, smaller thanks to social security",
    "deficit_both": "Deficit, social security not in surplus",
}


def classify(general: float, social: float) -> str | None:
    if general is None or social is None or np.isnan(general) or np.isnan(social):
        return None
    if general >= 0:
        return "surplus_without_ss" if general - social >= 0 else "surplus_from_ss"
    return "deficit_cushioned" if social > 0 else "deficit_both"


def classify_frame(b: pd.DataFrame) -> pd.Series:
    """Regime for every row of a frame with columns S13 and S1314."""
    return pd.Series([classify(g, s) for g, s in zip(b["S13"], b["S1314"], strict=True)], index=b.index, name="regime")


def rest_of_government(b: pd.DataFrame) -> pd.Series:
    """General government balance without the social security funds."""
    return b["S13"] - b["S1314"]
