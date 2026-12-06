"""Read BOEM's round-by-round results of offshore wind lease sales (PDF) into one row per bidder, round and lease.

BOEM has published the bidding of each sale since 2018 in four different layouts:
- one bid-type column and one price column per lease (ATLW-4A, ATLW-8);
- a block per lease with bid type, imputed price, cash bid and bidding credit (ATLW-9, PACW-1, GOMW-1);
- a block per lease with price, cash bid and bidding credit and no bid type (ATLW-10).
The round number sits on the first line of a round in the first layout and on its last line in the others. It is
read from the left margin and must count up by one (a bidder called "547 Energy LLC" would otherwise open round 547).
Without round numbers, a round ends when a bidder appears a second time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

BID_TYPES = {"Live", "Exit", "Intraround", "Intra-round", "Intraround*"}
LEASE = re.compile(r"^(?:-?\d{3,4}|\d{5})$")


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2


def lines_of(page, tol: float = 2.5) -> list[list[Word]]:
    words = [Word(w["text"], w["x0"], w["x1"], w["top"]) for w in page.extract_words(x_tolerance=1.5)]
    words.sort(key=lambda w: (round(w.top), w.x0))
    out: list[list[Word]] = []
    for w in words:
        if out and abs(out[-1][0].top - w.top) <= tol:
            out[-1].append(w)
        else:
            out.append([w])
    return [sorted(ln, key=lambda w: w.x0) for ln in out]


def number(t: str) -> float | None:
    t = t.replace("$", "").replace(",", "").replace("*", "")
    return float(t) if re.fullmatch(r"\d+(\.\d+)?", t) else None


def header_layout(lines: list[list[Word]]) -> tuple[list[tuple[str, float]], list[float], bool]:
    """Lease identifiers with their x position, the x where each lease's block starts, and whether blocks exist."""
    leases: list[tuple[str, float]] = []
    starts: list[float] = []
    for ln in lines[:12]:
        texts = [w.text for w in ln]
        if not leases:
            ids = [w for i, w in enumerate(ln) if LEASE.match(w.text) and (i == 0 or ln[i - 1].text != "Page")]
            ids = [w for w in ids if any(k in " ".join(texts) for k in ("OCS", "Lease"))]
            if len(ids) >= 1:
                leases = [(w.text.lstrip("-").zfill(4) if len(w.text) < 5 else w.text, w.xc) for w in ids]
        if "Round" in texts and len(starts) == 0:
            types = [ln[i] for i in range(len(ln) - 1) if ln[i].text == "Bid" and ln[i + 1].text == "Type"]
            prices = [w for i, w in enumerate(ln) if w.text == "Price" and (i == 0 or ln[i - 1].text != "Imputed")]
            imputed = [w for w in ln if w.text == "Imputed"]
            if len(types) > 1:
                starts = [w.x0 for w in types]
            elif len(types) == 0 and len(prices) > 1:
                starts = [w.x0 for w in prices]
            elif len(imputed) > 1:
                starts = [w.x0 - 40 for w in imputed]
    blocks = len(starts) == len(leases) and len(leases) > 1
    return leases, starts, blocks


def parse_pdf(path: Path, sale: str) -> pd.DataFrame:
    import pdfplumber

    rows = []
    with pdfplumber.open(path) as pdf:
        paged = [(k, ln) for k, page in enumerate(pdf.pages) for ln in lines_of(page)]
    all_lines = [ln for _, ln in paged]
    leases, starts, blocks = header_layout(all_lines)
    if not leases:
        raise ValueError(f"{path.name}: no lease columns found")
    if len(leases) == 1:
        blocks = False
    lease_x = [x for _, x in leases]
    first_data_x = min(lease_x) - 120

    def lease_of(x: float) -> str:
        if blocks:
            k = max(i for i in range(len(starts)) if x >= starts[i] - 5) if x >= starts[0] - 5 else 0
            return leases[k][0]
        return min(leases, key=lambda lw: abs(lw[1] - x))[0]

    # pass 1: the bid lines, each with the bidder name and the round number printed in the margin (if any)
    bids: list[tuple[list[Word], str, list[tuple[Word, float]], int | None, int]] = []
    for page_no, ln in paged:
        texts = [w.text for w in ln]
        money = [(w, v) for w in ln if (v := number(w.text)) is not None and v >= 100_000]
        has_type = any(t in BID_TYPES for t in texts)
        if not money or (not has_type and not blocks and len(leases) > 1 and "$" not in " ".join(texts)):
            continue
        if texts[0] == "Results":
            break
        if any(t in ("Round", "Price", "Page") for t in texts[:2]):
            continue
        # bidder name: words left of the first bid type or price, without the round number in the margin
        cut = min([w.x0 for w in ln if w.text in BID_TYPES] + [w.x0 for w, _ in money])
        margin = [w for w in ln if w.x0 < first_data_x and re.fullmatch(r"\d+", w.text)]
        label = int(margin[0].text) if margin else None
        expected = 1 + max([b[3] for b in bids if b[3] is not None], default=0)
        if label is not None and label != expected:
            label, margin = None, []
        name_words = [w for w in ln if w.x1 <= cut + 1 and w not in margin]
        name = " ".join(w.text for w in name_words).strip()
        if not name or name.startswith("*"):
            continue
        bids.append((ln, name, money, label, page_no))

    # pass 2: rounds, from the printed numbers when there are any
    labelled = [i for i, b in enumerate(bids) if b[3] is not None]
    rounds: list[int | None] = [None] * len(bids)
    if labelled and labelled[0] == 0:
        current = 0
        for i, b in enumerate(bids):
            current = b[3] if b[3] is not None else current
            rounds[i] = current
    elif labelled:
        # numbers on the last line of each round: lines after the last number (a results block) are dropped
        prev = -1
        for i in labelled:
            for j in range(prev + 1, i + 1):
                rounds[j] = bids[i][3]
            prev = i
        # a round cut by a page break carries its number on the first page, so the lines that open the next
        # page may still belong to it: they do when the bidder has not bid in that round yet and no price on the
        # line is above that round's prices for the lease
        for i in labelled:
            if i + 1 >= len(bids) or bids[i + 1][4] == bids[i][4]:
                continue
            rnd = bids[i][3]
            top: dict[str, float] = {}
            names = {b[1] for j, b in enumerate(bids) if rounds[j] == rnd}
            for j, b in enumerate(bids):
                if rounds[j] == rnd:
                    for w, v in b[2]:
                        top[lease_of(w.xc)] = max(top.get(lease_of(w.xc), 0.0), v)
            j = i + 1
            while j < len(bids) and bids[j][3] is None and bids[j][1] not in names - {bids[j - 1][1]}:
                if any(v > top.get(lease_of(w.xc), -1.0) for w, v in bids[j][2]):
                    break
                rounds[j] = rnd
                names.add(bids[j][1])
                j += 1
    else:
        seen: set[str] = set()
        rnd = 1
        for i, b in enumerate(bids):
            if b[1] in seen:
                rnd += 1
                seen = set()
            seen.add(b[1])
            rounds[i] = rnd

    for (ln, name, money, _, _), rnd in zip(bids, rounds, strict=True):
        if rnd is None:
            continue
        # one bid per lease block: the first money value in the block (the price, or the imputed price)
        used: set[str] = set()
        types = [w for w in ln if w.text in BID_TYPES]
        for w, v in money:
            lease = lease_of(w.xc)
            if lease in used:
                continue
            used.add(lease)
            bt = "Live"
            if types:
                left = [t for t in types if t.x0 <= w.x0]
                bt = (left[-1] if left else types[0]).text
            rows.append({"sale": sale, "round": rnd, "bidder": name, "lease": lease, "bid_type": bt, "price": v})
    return pd.DataFrame(rows)


REGION = {
    "RI-MA": "RI-MA",
    "VA": "VA",
    "MD": "MD",
    "MA": "MA",
    "NJ": "NJ",
    "NY": "NY",
    "NC": "NC",
    "CA": "CA",
    "LA": "GOM",
    "TX": "GOM",
    "C-ATL": "C-ATL",
    "GoME-No.": "GOME",
    "GoME-So.": "GOME",
}
ROW = re.compile(
    r"(?:(?P<date>\d{2}/\d{2}/\d{4})\s+(?P<sale>[A-Z]+W-\d+A?)\s+)?(?P<state>RI-MA|VA|MD|MA|NJ|NY|NC|CA|LA|TX|C-ATL|GoME-No\.|GoME-So\.)"
    r"\s+(?P<lease>[APG]-\d+)\s+(?P<issued>Yes|No)\s+(?P<offered>[\d,]+)\s+(?P<leased>[\d,]+|-)\s+(?P<rent>[\d,]+)"
    r"\s+(?P<minacre>[\d.]+)\s+(?P<minbid>[\d,]+)(?:\s+(?P<high>[\d,]+|-)\s+(?P<cash>[\d,]+|-))?"
)


def parse_swiler(path: Path) -> pd.DataFrame:
    """BOEM's table of every competitive offshore wind lease sale: one row per lease area offered."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        text = pdf.pages[0].extract_text()
    text = re.sub(r"(\d) ,(\d)", r"\1,\2", text)
    rows = []
    for line in text.splitlines():
        m = ROW.search(line)
        if m:
            rows.append(m.groupdict())
    df = pd.DataFrame(rows)
    df["region"] = df["state"].map(REGION)
    group = (df["region"] != df["region"].shift()).cumsum()
    for col in ("date", "sale"):
        df[col] = df.groupby(group)[col].transform(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
    num = ["offered", "leased", "rent", "minbid", "high", "cash"]
    for c in num:
        df[c] = pd.to_numeric(df[c].str.replace(",", ""), errors="coerce")
    df["minacre"] = pd.to_numeric(df["minacre"])
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["lease"] = df["lease"].str.replace("A-", "OCS-A ").str.replace("P-", "OCS-P ").str.replace("G-", "OCS-G ")
    df["issued"] = df["issued"] == "Yes"
    return df[["date", "sale", "state", "lease", "issued", "offered", "leased", "minacre", "minbid", "high", "cash"]]
