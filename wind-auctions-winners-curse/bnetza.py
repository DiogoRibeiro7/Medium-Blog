"""Read the Bundesnetzagentur's statistics of the onshore wind tenders and the realisation rates it publishes."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

MONTHS_DE = {
    "jan": 1,
    "feb": 2,
    "mrz": 3,
    "mär": 3,
    "maer": 3,
    "apr": 4,
    "mai": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "okt": 10,
    "nov": 11,
    "dez": 12,
}
# Column positions in the sheet "Übersicht" (rows from 8, one per bidding date), checked against its header.
OVERVIEW = {
    0: "procedure",
    1: "date",
    2: "price_rule",
    3: "volume_kw",
    4: "ceiling",
    5: "bid_kw",
    6: "n_bids",
    10: "bid_min",
    11: "bid_max",
    12: "bid_mean",
    13: "award_kw",
    14: "n_awards",
    18: "award_bid_min",
    19: "award_bid_max",
    20: "award_mean",
    21: "excluded_kw",
    22: "n_excluded",
    23: "announced",
    24: "deadline_no_penalty",
    25: "deadline_final",
}


def overview(path: Path) -> pd.DataFrame:
    """One row per bidding date: volume, ceiling, bids, awards and bid values (ct/kWh)."""
    raw = pd.read_excel(path, sheet_name="Übersicht", header=None)
    head = " | ".join(str(v) for v in raw.iloc[6].tolist())
    for word in ("Gebotstermin", "Preisregel", "Höchstwert", "Zuschlagswert"):
        if word not in head:
            raise ValueError(f"Übersicht: header changed, '{word}' missing: {head[:300]}")
    rows = raw.iloc[8:]
    rows = rows[rows[0].astype(str).str.startswith("EEG")]
    df = rows[list(OVERVIEW)].rename(columns=OVERVIEW).reset_index(drop=True)
    for c in df.columns:
        if c not in ("procedure", "price_rule", "date", "announced", "deadline_no_penalty", "deadline_final"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("date", "announced", "deadline_no_penalty", "deadline_final"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def bidder_types(path: Path) -> pd.DataFrame:
    """Bid and award volume (kW) of citizen energy companies (BEG) and other bidders, per bidding date."""
    raw = pd.read_excel(path, sheet_name="Übersicht_Bietertyp", header=None)
    rows = raw.iloc[7:, :5]
    rows = rows[pd.to_datetime(rows[0], errors="coerce").notna()]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(rows[0]),
            "bid_beg_kw": pd.to_numeric(rows[1], errors="coerce").fillna(0),
            "bid_other_kw": pd.to_numeric(rows[2], errors="coerce").fillna(0),
            "award_beg_kw": pd.to_numeric(rows[3], errors="coerce").fillna(0),
            "award_other_kw": pd.to_numeric(rows[4], errors="coerce").fillna(0),
        }
    )
    return df.reset_index(drop=True)


def results_page(path: Path) -> pd.DataFrame:
    """Realisation rates and round results from the results page (one table per year, one column per round)."""
    html = path.read_bytes()
    text = html.decode("utf-8", "replace")
    years = [int(y) for y in re.findall(r"Ergebnisse (\d{4})", text)]
    tables = pd.read_html(io.BytesIO(html), decimal=",", thousands=".")
    tables = [t for t in tables if str(t.columns[0]).startswith("Gebotstermin")]
    if len(tables) != len(dict.fromkeys(years)):
        raise ValueError(f"results page: {len(tables)} tables for years {years}")
    out = []
    for year, t in zip(dict.fromkeys(years), tables, strict=True):
        t = t.set_index(t.columns[0])
        for col in t.columns:
            m = re.match(r"([A-Za-zäÄ]+)", str(col))
            month = MONTHS_DE.get(m.group(1)[:3].lower()) if m else None
            if month is None:
                raise ValueError(f"results page {year}: column '{col}'")
            rec = {"date": pd.Timestamp(year=year, month=month, day=1)}
            for label, value in t[col].items():
                lab = str(label)
                if lab.startswith("Realisierungsrate"):
                    rec["realisation"] = pd.to_numeric(str(value).replace(",", "."), errors="coerce")
                    rec["realisation_note"] = lab
                elif lab.startswith("Durchschnittlicher"):
                    rec["award_mean_page"] = pd.to_numeric(value, errors="coerce")
                elif lab.startswith("Zuschlagsmenge"):
                    rec["award_page"] = pd.to_numeric(value, errors="coerce") * (1000 if "(MW)" in lab else 1)
                elif lab.startswith("Eingereichte Gebotsmenge"):
                    rec["bid_page"] = pd.to_numeric(value, errors="coerce") * (1000 if "(MW)" in lab else 1)
                elif lab.startswith("Ausgeschriebene Menge"):
                    rec["volume_page"] = pd.to_numeric(value, errors="coerce") * (1000 if "(MW)" in lab else 1)
                elif lab.startswith("Zulässiger Höchstwert"):
                    rec["ceiling_page"] = pd.to_numeric(value, errors="coerce")
                elif lab.startswith("Eingereichte Gebote"):
                    rec["n_bids_page"] = pd.to_numeric(value, errors="coerce")
            out.append(rec)
    return pd.DataFrame(out).sort_values("date").reset_index(drop=True)
