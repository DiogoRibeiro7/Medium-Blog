"""Read the pinned inputs into tidy tables.

Two inputs, both fetched and checked by ``fetch.py``:

* The registry dataset ``pioneers-and-followers-2026-12-08`` (``data/entrants``): one row per entry of
  a firm into a product category, with the year of entry, the first year it led, the year it lost the
  lead, the year it left, the last year its status is confirmed, the leader when it entered, and two
  codes: ``money`` (its parent had more revenue than the leader's parent that year) and ``assets`` (it
  already owned a channel, a default position or a catalogue reaching the category's buyers).
* Fortune 500 list files from cmusam/fortune500 at a fixed commit (``data/fortune500``), used to
  recompute the money code wherever both firms are US companies in scope of the list.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ENTRANTS = DATA / "entrants" / "entrants.csv"
F500_DIR = DATA / "fortune500"
F500_FIRST, F500_LAST = 1955, 2019

YEAR_COLUMNS = ("entry_year", "leader_year", "lost_lead_year", "exit_year", "observed_until")

# Fortune 500 names of the firms the dataset keys, as they appear in the list files (the files use
# some later names: Philip Morris is "Altria Group", Adolph Coors "Molson Coors Brewing").
F500_NAMES: dict[str, str] = {
    "IBM": r"^(?:Intl\. Business Machines|International Business Machines|IBM)$",
    "Xerox": r"^Xerox",
    "Eastman Kodak": r"^Eastman Kodak$",
    "Polaroid": r"^Polaroid$",
    "Coca-Cola": r"^Coca-Cola$",
    "PepsiCo": r"^PepsiCo$",
    "Royal Crown": r"^Royal Crown",
    "Philip Morris": r"^(?:Altria Group|Philip Morris)",
    "Anheuser-Busch": r"^Anheuser-Busch",
    "Coors": r"^(?:Molson Coors Brewing|Adolph Coors)",
    "Rheingold": r"^Rheingold",
    "Meister Brau": r"Meister",
    "General Electric": r"^General Electric$",
    "Boeing": r"^Boeing$",
    "Douglas Aircraft": r"^Douglas Aircraft$",
    "General Dynamics": r"^General Dynamics$",
    "Microsoft": r"^Microsoft$",
    "Apple": r"^Apple(?: Computer)?$",
    "Google": r"^(?:Google|Alphabet)$",
    "Amazon": r"^Amazon",
    "Netflix": r"^Netflix$",
    "Walt Disney": r"^(?:Walt )?Disney",
    "Time Warner": r"^Time Warner$",
    "Hewlett-Packard": r"^Hewlett-Packard$",
    "Barnes & Noble": r"^Barnes & Noble$",
    "Digital Equipment": r"^Digital Equipment$",
    "Facebook": r"^Facebook$",
    "Yahoo": r"^Yahoo",
    "America Online": r"^(?:America Online|AOL)",
    "Slack": r"^Slack",
    "SONICblue": r"(?i)sonicblue",
}


def entrants() -> pd.DataFrame:
    """The entries table with nullable integer years and 0/1 codes."""
    df = pd.read_csv(ENTRANTS, dtype=str, keep_default_na=False)
    for c in YEAR_COLUMNS:
        df[c] = pd.to_numeric(df[c].replace("", np.nan)).astype("Int64")
    for c in ("money", "assets", "contested"):
        df[c] = pd.to_numeric(df[c].replace("", np.nan)).astype("Int64")
    return df


def fortune500(list_year: int) -> pd.DataFrame:
    """One Fortune 500 list: rank, company and revenue in millions of US dollars of fiscal year list_year - 1."""
    df = pd.read_csv(F500_DIR / f"fortune500-{list_year}.csv")
    df = df.rename(columns={"revenue ($ millions)": "revenue", "profit ($ millions)": "profit"})
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    return df[["rank", "company", "revenue"]]


def list_year_for(entry_year: int) -> int:
    """The list covering fiscal year entry_year is published the next year; the files stop at 2019."""
    return int(min(max(entry_year + 1, F500_FIRST), F500_LAST))


def f500_revenue(lst: pd.DataFrame, key: str) -> float | None:
    """Revenue of the firm keyed ``key`` in a list, or None if it is not on it."""
    hit = lst[lst["company"].str.contains(F500_NAMES[key], regex=True)]
    if len(hit) > 1:
        raise ValueError(f"{key} matches {len(hit)} companies")
    return None if hit.empty else float(hit["revenue"].iloc[0])


def f500_money(entry_year: int, entrant_key: str, incumbent_key: str) -> dict | None:
    """Recompute the money code from the Fortune 500 list that covers the entry year.

    Both firms on the list: compare revenues. Only one on it (both are US firms in scope of the list):
    the listed firm is the larger, because the other is below the 500th company. Neither: no code.
    """
    if not entrant_key or not incumbent_key:
        return None
    year = list_year_for(entry_year)
    lst = fortune500(year)
    e, i = f500_revenue(lst, entrant_key), f500_revenue(lst, incumbent_key)
    if e is None and i is None:
        return None
    if e is not None and i is not None:
        code, basis = int(e > i), "fortune500"
    else:
        code, basis = int(e is not None), "fortune500_one_listed"
    return {
        "list_year": year,
        "entrant_revenue": e,
        "incumbent_revenue": i,
        "cutoff_revenue": float(lst["revenue"].min()),
        "money": code,
        "basis": basis,
    }


def follower_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Followers with time from entry to the first of: leading (cause 1) or leaving without leading (cause 2).

    A follower that has done neither by its last confirmed year is censored there (cause 0).
    """
    f = df[df["role"] == "follower"].copy()
    led = f["leader_year"].notna()
    left = f["exit_year"].notna() & ~led
    f["cause"] = np.where(led, 1, np.where(left, 2, 0))
    end = np.where(led, f["leader_year"], np.where(left, f["exit_year"], f["observed_until"]))
    f["time"] = (pd.Series(end, index=f.index).astype(int) - f["entry_year"].astype(int)).astype(float)
    if (f["time"] < 0).any():
        raise ValueError("negative follow-up time")
    # Whom the follower entered against: the pioneer still led in the entry year (including a pioneer that
    # lost the lead that very year), or a follower already led, or nobody did.
    pio = df[df["role"] == "pioneer"].set_index("category_id")
    pio_entry = f["category_id"].map(pio["entry_year"]).astype(int)
    pio_lost = f["category_id"].map(pio["lost_lead_year"])
    f["years_after_pioneer"] = f["entry_year"].astype(int) - pio_entry
    f["against_pioneer"] = [bool(pd.isna(lost) or e <= lost) for e, lost in zip(f["entry_year"].astype(int), pio_lost, strict=True)]
    return f


def pioneer_tenures(df: pd.DataFrame) -> pd.DataFrame:
    """Pioneers with years from entry until another firm led (event) or until the last confirmed year (censored)."""
    p = df[df["role"] == "pioneer"].copy()
    p["lost"] = p["lost_lead_year"].notna()
    end = np.where(p["lost"], p["lost_lead_year"], p["observed_until"])
    p["tenure"] = (pd.Series(end, index=p.index).astype(int) - p["entry_year"].astype(int)).astype(float)
    if (p["tenure"] < 0).any():
        raise ValueError("negative tenure")
    return p


def displacements(df: pd.DataFrame) -> pd.DataFrame:
    """For each category whose pioneer lost the lead, the follower(s) that led first after it.

    Several followers can take the lead in the same year (none here); all are kept.
    """
    rows = []
    for cat, g in df.groupby("category_id", sort=True):
        pio = g[g["role"] == "pioneer"].iloc[0]
        if pd.isna(pio["lost_lead_year"]):
            continue
        fol = g[(g["role"] == "follower") & g["leader_year"].notna()]
        if fol.empty:
            continue
        first = fol["leader_year"].min()
        for _, r in fol[fol["leader_year"] == first].iterrows():
            rows.append(
                {
                    "category_id": cat,
                    "category": r["category"],
                    "domain": r["domain"],
                    "pioneer": pio["firm"],
                    "pioneer_entry": int(pio["entry_year"]),
                    "pioneer_lost": int(pio["lost_lead_year"]),
                    "displacer": r["firm"],
                    "entrant": r["entrant"],
                    "entry_year": int(r["entry_year"]),
                    "leader_year": int(r["leader_year"]),
                    "money": r["money"],
                    "money_basis": r["money_basis"],
                    "assets": r["assets"],
                    "incumbent_firm": r["incumbent_firm"],
                    "contested": r["contested"],
                }
            )
    return pd.DataFrame(rows)


def check_keys() -> None:
    """Every Fortune 500 key in the data has a name pattern here."""
    df = entrants()
    keys = set(df["f500_entrant"]) | set(df["f500_incumbent"])
    keys.discard("")
    missing = sorted(k for k in keys if k not in F500_NAMES)
    if missing:
        raise KeyError(f"no Fortune 500 name pattern for {missing}")
    for k in F500_NAMES:
        re.compile(F500_NAMES[k])
