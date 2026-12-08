"""Turn the sources into analysis tables: daily state SAIDI from EAGLE-I, utility reliability from EIA-861, and the
national SAIDI tables of the CEER benchmarking reports."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_DAY, LAST_DAY = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-12-31")  # 2014 starts in November

STATE_FIPS = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas", "06": "California", "08": "Colorado",
    "09": "Connecticut", "10": "Delaware", "11": "District of Columbia", "12": "Florida", "13": "Georgia",
    "15": "Hawaii", "16": "Idaho", "17": "Illinois", "18": "Indiana", "19": "Iowa", "20": "Kansas", "21": "Kentucky",
    "22": "Louisiana", "23": "Maine", "24": "Maryland", "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
    "28": "Mississippi", "29": "Missouri", "30": "Montana", "31": "Nebraska", "32": "Nevada", "33": "New Hampshire",
    "34": "New Jersey", "35": "New Mexico", "36": "New York", "37": "North Carolina", "38": "North Dakota",
    "39": "Ohio", "40": "Oklahoma", "41": "Oregon", "42": "Pennsylvania", "44": "Rhode Island",
    "45": "South Carolina", "46": "South Dakota", "47": "Tennessee", "48": "Texas", "49": "Utah", "50": "Vermont",
    "51": "Virginia", "53": "Washington", "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming",
}  # fmt: skip
STATE_ABBR = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip
# The time zone of most of each state's customers, for local calendar days (IEEE 1366 counts days in local time).
STATE_TZ = {
    "Alabama": "America/Chicago", "Alaska": "America/Anchorage", "Arizona": "America/Phoenix",
    "Arkansas": "America/Chicago", "California": "America/Los_Angeles", "Colorado": "America/Denver",
    "Connecticut": "America/New_York", "Delaware": "America/New_York", "District of Columbia": "America/New_York",
    "Florida": "America/New_York", "Georgia": "America/New_York", "Hawaii": "Pacific/Honolulu",
    "Idaho": "America/Boise", "Illinois": "America/Chicago", "Indiana": "America/Indiana/Indianapolis",
    "Iowa": "America/Chicago", "Kansas": "America/Chicago", "Kentucky": "America/New_York",
    "Louisiana": "America/Chicago", "Maine": "America/New_York", "Maryland": "America/New_York",
    "Massachusetts": "America/New_York", "Michigan": "America/Detroit", "Minnesota": "America/Chicago",
    "Mississippi": "America/Chicago", "Missouri": "America/Chicago", "Montana": "America/Denver",
    "Nebraska": "America/Chicago", "Nevada": "America/Los_Angeles", "New Hampshire": "America/New_York",
    "New Jersey": "America/New_York", "New Mexico": "America/Denver", "New York": "America/New_York",
    "North Carolina": "America/New_York", "North Dakota": "America/Chicago", "Ohio": "America/New_York",
    "Oklahoma": "America/Chicago", "Oregon": "America/Los_Angeles", "Pennsylvania": "America/New_York",
    "Rhode Island": "America/New_York", "South Carolina": "America/New_York", "South Dakota": "America/Chicago",
    "Tennessee": "America/Chicago", "Texas": "America/Chicago", "Utah": "America/Denver",
    "Vermont": "America/New_York", "Virginia": "America/New_York", "Washington": "America/Los_Angeles",
    "West Virginia": "America/New_York", "Wisconsin": "America/Chicago", "Wyoming": "America/Denver",
}  # fmt: skip


# ----------------------------------------------------------------------------------------------- EAGLE-I


def state_customers(mcc_path: Path) -> pd.Series:
    """Modelled electricity customers per state (EAGLE-I, 2022), from the county file without its total row."""
    m = pd.read_csv(mcc_path, encoding="utf-8-sig", dtype={"County_FIPS": str})
    m = m[m.County_FIPS.str.fullmatch(r"\d+")]
    m["state"] = m.County_FIPS.str.zfill(5).str[:2].map(STATE_FIPS)
    return m.dropna(subset=["state"]).groupby("state").Customers.sum().astype(float)


def eaglei_daily(state_hour: Path, customers: pd.Series, opened: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily SAIDI (minutes per customer) and the day's largest number of customers out, by state and local day.

    Every calendar day from 2015 to 2025 is present; a day without any record counts as zero, which is how EAGLE-I
    marks both a day without outages and a day without data. With ``opened``, outages shorter than three hours are
    cut to their sustained level first (see fetch.opening).
    """
    mcol, pcol = ("customer_minutes_open", "peak_open") if opened else ("customer_minutes", "peak_out")
    h = pd.read_parquet(state_hour)
    h = h[h.state.isin(STATE_TZ)]
    parts_m, parts_p = [], []
    days = pd.date_range(FIRST_DAY, LAST_DAY, freq="D")
    for state, g in h.groupby("state"):
        local = pd.to_datetime(g.hour).dt.tz_localize("UTC").dt.tz_convert(STATE_TZ[state]).dt.tz_localize(None)
        day = local.dt.normalize()
        mins = g[mcol].groupby(day.to_numpy()).sum().reindex(days, fill_value=0.0)
        peak = g[pcol].groupby(day.to_numpy()).max().reindex(days, fill_value=0.0)
        parts_m.append((mins / customers[state]).rename(state))
        parts_p.append(peak.rename(state))
    return pd.concat(parts_m, axis=1), pd.concat(parts_p, axis=1)


def national_events(national: Path, gap_hours: float = 24.0, floor: float = 100_000) -> pd.DataFrame:
    """Group the opened national 15-minute series (customers out sustained for at least three hours) into events:
    runs of snapshots above ``floor``, merged when separated by less than ``gap_hours``. Each event keeps its start,
    end, peak, the peak as recorded, and the customer-minutes above the floor."""
    n = pd.read_parquet(national).sort_values("t")
    n["t"] = pd.to_datetime(n.t)
    n = n[(n.t >= FIRST_DAY) & (n.t <= LAST_DAY + pd.Timedelta(days=1))]
    above = n[n.out_open > floor]
    if above.empty:
        return pd.DataFrame(columns=["start", "end", "peak", "peak_raw", "peak_time", "customer_minutes"])
    ev = (above.t.diff() > pd.Timedelta(hours=gap_hours)).cumsum()
    rows = []
    for _, g in above.groupby(ev):
        i = g.out_open.idxmax()
        rows.append(
            {
                "start": g.t.iloc[0],
                "end": g.t.iloc[-1],
                "peak": float(g.out_open.max()),
                "peak_raw": float(g.out.max()),
                "peak_time": g.t.loc[i],
                "customer_minutes": float(((g.out_open - floor) * 15).sum()),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- EIA-861


def _number(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return np.nan


def eia861(zips: list[Path]) -> pd.DataFrame:
    """Utility reliability under the IEEE standard: SAIDI and SAIFI with and without major event days, customers.

    The IEEE block is found from the headers (one year has an extra column before it), and the first data row is
    the first row whose first cell is a year.
    """
    out = []
    for z in sorted(zips):
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if re.search(r"(?i)reliab", n))
            raw = pd.read_excel(io.BytesIO(zf.read(name)), header=None, dtype=str)
        head = raw.iloc[:3].fillna("").astype(str)
        start = min(c for c in raw.columns if head[c].str.contains("IEEE|All Events").any())
        first = raw.index[raw[0].astype(str).str.fullmatch(r"20\d\d")][0]
        d = raw.iloc[first:].copy()
        out.append(
            pd.DataFrame(
                {
                    "year": d[0].map(_number),
                    "utility": d[1].map(_number),
                    "name": d[2],
                    "state": d[3],
                    "ownership": d[4],
                    "saidi_all": d[start].map(_number),
                    "saifi_all": d[start + 1].map(_number),
                    "saidi_ex": d[start + 3].map(_number),
                    "saifi_ex": d[start + 4].map(_number),
                    "customers": d[start + 9].map(_number),
                }
            )
        )
    df = pd.concat(out, ignore_index=True)
    df = df[df.year.notna() & df.utility.notna()].copy()
    df["year"] = df.year.astype(int)
    ok = df.saidi_all.notna() & df.saidi_ex.notna() & (df.customers > 0) & (df.saidi_all >= df.saidi_ex)
    return df[ok].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- CEER


def _ceer_value(s: str) -> float:
    s = s.strip().replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    return float(s)


def ceer_table(pdf_path: Path, title: str) -> pd.DataFrame:
    """Read one country-by-year table of a CEER report from the positions of its words.

    The page that holds ``title`` followed by a header row of years is found, the years give the column centres,
    each number goes to the nearest year, and the words left of the first year column are the country.
    """
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if title not in (page.extract_text() or ""):
                continue
            table = _ceer_page(page.extract_words(), title)
            if table is not None and not table.empty:
                return table
    raise ValueError(f"{title!r} not found in {pdf_path.name}")


def _is_year(text: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d\d", text))


def _ceer_page(words: list[dict], title: str) -> pd.DataFrame | None:
    rows: dict[float, list[dict]] = {}
    for w in sorted(words, key=lambda w: w["top"]):
        near = [t for t in rows if abs(t - w["top"]) <= 3]
        rows.setdefault(near[0] if near else w["top"], []).append(w)
    tops = sorted(rows)
    lines = {t: " ".join(w["text"] for w in sorted(rows[t], key=lambda w: w["x0"])) for t in tops}
    starts = [t for t in tops if lines[t].startswith(title) or f" {title}" in f" {lines[t]}"]
    if not starts:
        return None
    t0 = starts[0]
    header = next((t for t in tops if t > t0 and sum(_is_year(w["text"]) for w in rows[t]) > 3), None)
    if header is None:
        return None
    cols = {int(w["text"]): (w["x0"] + w["x1"]) / 2 for w in rows[header] if _is_year(w["text"])}
    first_x = min(w["x0"] for w in rows[header] if _is_year(w["text"]))
    out = []
    for t in tops:
        if t <= header:
            continue
        line = sorted(rows[t], key=lambda w: w["x0"])
        label = " ".join(w["text"] for w in line if w["x1"] < first_x - 2).strip()
        if label.upper().startswith(("TABLE", "NOTES", "6TH", "7TH", "ANNEX")) or label.endswith(":"):
            break
        nums = [w for w in line if w["x1"] >= first_x - 2]
        if not label or not nums:
            continue
        for w in nums:
            try:
                v = _ceer_value(w["text"])
            except ValueError:
                continue
            year = min(cols, key=lambda y: abs(cols[y] - (w["x0"] + w["x1"]) / 2))
            out.append({"country": label.rstrip("*").strip(), "year": year, "value": v})
    return pd.DataFrame(out)


COUNTRY_ALIASES = {
    "The Netherlands": "Netherlands",
    "Netherlands, The": "Netherlands",
    "United Kingdom": "Great Britain",
}


def ceer_saidi(pdf_path: Path, all_title: str, excl_title: str) -> pd.DataFrame:
    """Unplanned SAIDI with all events and without exceptional events, by country and year, for one report."""
    a = ceer_table(pdf_path, all_title).rename(columns={"value": "saidi_all"})
    e = ceer_table(pdf_path, excl_title).rename(columns={"value": "saidi_ex"})
    df = a.merge(e, on=["country", "year"], how="outer")
    df["country"] = df.country.replace(COUNTRY_ALIASES)
    return df.sort_values(["country", "year"]).reset_index(drop=True)
