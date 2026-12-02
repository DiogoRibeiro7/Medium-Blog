"""Repeated buyer-supplier pairs: against the cumulative cap of article 113(2), and against the market.

Two questions, kept apart:

* **The cap.** After 1 January 2018 a firm may not be invited to a value-based direct award if, in the
  current year and the two previous calendar years, the same buyer already gave it value-based direct awards
  "of the same type or identical" whose prices add up to the direct-award limit (EUR 20,000 for goods and
  services, EUR 30,000 for works). Direct awards and prior consultations are counted separately (IMPIC
  technical guidance 01/CCP/2018). "Same type" has no field in the data; it is proxied by the first *k*
  digits of the CPV code. The rule bites at invitation, the data have signing dates, so the check is an
  approximation and a flag is a pattern, not a finding of breach.

* **The market.** A buyer that keeps returning to the same supplier may simply face a thin local market.
  For each direct award the expected probability that the supplier is one the buyer already used in the same
  market is the sum of those suppliers' shares of the market's contracts among *other* buyers. Observed
  repetition minus that expectation is repetition the market does not explain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cap_flags(df: pd.DataFrame, *, limit_of: dict[str, float], cpv_digits: int = 3) -> pd.DataFrame:
    """Flag value-based direct awards whose pair had already reached the cap before the contract.

    ``df`` columns: ``buyer``, ``supplier``, ``family``, ``cpv`` (8-digit string), ``signed`` (datetime64),
    ``price`` and ``value_direct`` (bool, the contract is a value-based direct award). Only value-based
    direct awards count towards the cap and only they are flagged. Returns the value-based direct awards
    with ``prior`` (cumulative price of earlier same-type awards in the window) and ``over_cap``.
    """
    d = df.loc[df["value_direct"]].copy()
    d["type"] = d["cpv"].str[:cpv_digits]
    d["year"] = d["signed"].dt.year
    d = d.sort_values(["buyer", "supplier", "family", "type", "signed"], kind="stable").reset_index(drop=True)
    # One sorted numeric key per (pair, type) group and day, so every window bound is a single searchsorted.
    g = d.groupby(["buyer", "supplier", "family", "type"], sort=False).ngroup().to_numpy(dtype=np.int64)
    day = (d["signed"].to_numpy(dtype="datetime64[D]") - np.datetime64("1970-01-01", "D")).astype(np.int64)
    jan1 = (pd.to_datetime((d["year"] - 2).astype(str) + "-01-01").to_numpy(dtype="datetime64[D]") - np.datetime64("1970-01-01", "D")).astype(
        np.int64
    )
    span = 1_000_000
    key = g * span + day
    cs = np.concatenate([[0.0], np.cumsum(d["price"].to_numpy(dtype=float))])
    before = np.searchsorted(key, key, side="left")  # first contract of the same group on the same day
    start = np.searchsorted(key, g * span + jan1, side="left")
    prior = cs[before] - cs[np.minimum(start, before)]
    d["prior"] = prior
    d["limit"] = d["family"].map(limit_of)
    d["over_cap"] = d["prior"] >= d["limit"]
    return d


def same_day_splits(df: pd.DataFrame, *, limit_of: dict[str, float], cpv_digits: int = 3, days: int = 0) -> pd.DataFrame:
    """Groups of value-based direct awards between the same pair, same type, signed within ``days`` of each
    other (0 = same day), each below the limit but together at or above it."""
    d = df.loc[df["value_direct"]].copy()
    d["type"] = d["cpv"].str[:cpv_digits]
    d["day"] = d["signed"].dt.floor("D")
    if days > 0:
        d["day"] = d["day"].dt.to_period(f"{days}D").dt.start_time
    g = d.groupby(["buyer", "supplier", "family", "type", "day"]).agg(n=("price", "size"), total=("price", "sum"))
    g = g.reset_index()
    g["limit"] = g["family"].map(limit_of)
    return g.loc[(g["n"] >= 2) & (g["total"] >= g["limit"])]


def repetition_vs_market(df: pd.DataFrame, *, lookback_days: int = 365) -> pd.DataFrame:
    """Observed and expected repetition for each contract.

    ``df`` columns: ``buyer``, ``supplier``, ``market`` (hashable, e.g. CPV division x district), ``signed``.
    For contract *j* of buyer *b* in market *m*, ``repeat`` is 1 if *b* used the same supplier in market *m*
    in the previous ``lookback_days``. ``expected`` is the share of market *m*'s contracts in *j*'s calendar
    year held, among buyers other than *b*, by the suppliers *b* used in that period: the chance of a repeat
    if *b* drew its supplier the way other buyers in the market do. Contracts with no earlier contract of the
    buyer in the window have no expectation (``has_history`` False).
    """
    d = df.reset_index(drop=True).copy()
    d["mkey"] = d["market"].astype(str)
    d["skey"] = d["mkey"] + "|" + d["signed"].dt.year.astype(str)
    tot = d.groupby("skey").size().to_dict()
    sup = d.groupby(["skey", "supplier"]).size().to_dict()
    own_tot = d.groupby(["skey", "buyer"]).size().to_dict()
    own_sup = d.groupby(["skey", "buyer", "supplier"]).size().to_dict()

    def share(skey, buyer, u):
        others = tot[skey] - own_tot[(skey, buyer)]
        if others <= 0:
            return float("nan")
        return (sup.get((skey, u), 0) - own_sup.get((skey, buyer, u), 0)) / others

    s = d.sort_values(["buyer", "mkey", "signed"], kind="stable")
    repeat = np.full(len(s), np.nan)
    expected = np.full(len(s), np.nan)
    window = np.timedelta64(lookback_days, "D")
    for (buyer, _), idx in s.groupby(["buyer", "mkey"], sort=False).indices.items():
        g = s.iloc[idx]
        dates = g["signed"].to_numpy()
        sups = g["supplier"].to_numpy()
        skeys = g["skey"].to_numpy()
        counts: dict = {}  # suppliers of contracts in [lo, hi): strictly earlier days, within the lookback
        lo = hi = 0
        cache: dict = {}
        for i in range(len(g)):
            while hi < i and dates[hi] < dates[i]:
                counts[sups[hi]] = counts.get(sups[hi], 0) + 1
                hi += 1
            while lo < hi and dates[lo] < dates[i] - window:
                counts[sups[lo]] -= 1
                if counts[sups[lo]] == 0:
                    del counts[sups[lo]]
                lo += 1
            if not counts:
                continue
            key = skeys[i]
            total = 0.0
            for u in counts:
                v = cache.get((key, u))
                if v is None:
                    v = cache[(key, u)] = share(key, buyer, u)
                total += v
            repeat[idx[i]] = float(sups[i] in counts)
            expected[idx[i]] = total
    out = d.drop(columns=["mkey", "skey"])
    out.loc[s.index, "repeat"] = repeat
    out.loc[s.index, "expected"] = expected
    out["has_history"] = out["expected"].notna()
    return out
