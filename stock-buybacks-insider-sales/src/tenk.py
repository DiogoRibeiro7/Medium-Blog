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


BOARD_ACT = re.compile(
    r"(board of directors|the board|our board|its board)[^.;]{0,80}?\b(approved|authorized|authorised|announced|increased)\b", re.I)
SIZE = re.compile(r"\$\s?[\d.,]+\s*(billion|million|bn)\b|\b[\d.,]+\s+(million|billion)\s+(common\s+)?shares\b", re.I)
NOT_A_DATE = re.compile(r"(ended|ending|as of|through|since|until|after)\s*$", re.I)


def authorizations(text, min_year=2008):
    """Programs the text says the board approved: list of dicts with date, precision (day or month),
    the size wording and a snippet. Anchored on the board's own act: a date shortly before or after
    "the Board ... approved/authorized", followed within 250 characters by buyback wording and a size
    in billions, millions or shares. Fiscal-year-end dates ("year ended June 30") and sizes of
    purchases already made are not programs."""
    t = clean(text)
    out, seen = [], set()
    for m in BOARD_ACT.finditer(t):
        after = t[m.end(): m.end() + 250]
        bb = BUYBACK.search(after)
        if not bb:
            continue
        size = SIZE.search(after[: bb.end() + 160])
        if not size:
            continue
        before = re.split(r"(?<=[.;])\s+(?=[A-Z])", t[max(0, m.start() - 90): m.start()])[-1]
        near = re.split(r"(?<=[.;])\s+(?=[A-Z])", t[m.start(): m.end() + 140])[0]
        found = None
        for src in (before, near):
            for d in DAY_DATE.finditer(src):
                if NOT_A_DATE.search(src[max(0, d.start() - 25): d.start()]):
                    continue
                found = (_iso(d.group(3), MONTH_NUM[d.group(1)], d.group(2)), "day")
            if found:
                break
        if not found:
            for src in (before, near):
                for d in MONTH_DATE.finditer(src):
                    found = (_iso(d.group(2), MONTH_NUM[d.group(1).capitalize()], 1), "month")
                if found:
                    break
        if not found or int(found[0][:4]) < min_year:
            continue
        key = (found[0], size.group(0).strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({"auth_date": found[0], "precision": found[1], "amount": size.group(0).strip(),
                    "snippet": t[max(0, m.start() - 90): m.end() + 250]})
    return out
