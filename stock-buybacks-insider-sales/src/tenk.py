"""Ground truth for the recall check: board approval dates of buyback programs as stated in 10-Ks.

A 10-K says, in Item 5 or in the equity note, when the board approved each program ("On September
14, 2021, our Board of Directors approved a share repurchase program of up to $60 billion"). Those
dates come from a different channel than the 8-K search, so they can be used to ask how many
programs the 8-K search found.
"""
import re

from events import AMOUNT, AUTH, BOARD, BUYBACK, clean

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DAY_DATE = re.compile(rf"\b({MONTHS})\s+(\d{{1,2}}),\s+((?:19|20)\d{{2}})\b")
MONTH_DATE = re.compile(rf"\b(?:in|during)\s+({MONTHS})\s+((?:19|20)\d{{2}})\b", re.I)
SHARES = re.compile(r"\b(?:up to\s+)?[\d.,]+\s+(?:million|billion)\s+(?:common\s+)?shares\b", re.I)
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS.split("|"))}
APPROVE = re.compile(r"\b(approved|authorized|authorised|announced|adopted|increased)\b", re.I)


def _iso(y, m, d):
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"


def authorizations(text, min_year=2008):
    """Programs the text says the board approved: list of dicts with date, precision (day or month),
    the amount wording and a snippet. Past-purchase sentences are dropped by requiring approval
    wording, a board mention and either a dollar amount or a share count."""
    t = clean(text)
    out, seen = [], set()
    # one sentence at a time, so a date in the neighbouring sentence is never attached to a program
    sentences = re.split(r"(?<=[.;])\s+(?=[A-Z])", t)
    for w in (x for x in sentences if BUYBACK.search(x)):
        if not (BOARD.search(w) and AUTH.search(w) and APPROVE.search(w)):
            continue
        amt = AMOUNT.search(w) or SHARES.search(w)
        if not amt:
            continue
        for d in DAY_DATE.finditer(w):
            y = int(d.group(3))
            if y < min_year:
                continue
            key = (_iso(y, MONTH_NUM[d.group(1)], d.group(2)), amt.group(0).strip().lower())
            if key in seen:
                continue
            seen.add(key)
            out.append({"auth_date": key[0], "precision": "day", "amount": amt.group(0).strip(), "snippet": w[:300]})
        if not DAY_DATE.search(w):
            for d in MONTH_DATE.finditer(w):
                y = int(d.group(2))
                if y < min_year:
                    continue
                key = (_iso(y, MONTH_NUM[d.group(1).capitalize()], 1), amt.group(0).strip().lower())
                if key in seen:
                    continue
                seen.add(key)
                out.append({"auth_date": key[0], "precision": "month", "amount": amt.group(0).strip(),
                            "snippet": w[:300]})
    return out
