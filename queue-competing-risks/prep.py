"""Project-level tables for the two pipelines, one row per project, ready for competing-risks estimators.

United States (LBNL Queued Up): time from the interconnection request to the first of operation (outcome 1) or
withdrawal (outcome 2). Requests still active or suspended at the end of 2025 are still waiting (outcome 0).

Great Britain (REPD, projects of 1 MW or more): time from the planning application to the first of operation
(1), refusal (2, after any appeal), withdrawal (3, of the application or of the appeal), lapse (4, permission expired
or project abandoned) and replacement by a revised application (5). Projects awaiting a decision, awaiting
construction or under construction are still waiting (0).

Every exclusion is counted in the log, and the GB dates whose meaning is approximate are flagged:
``Planning Permission Expired`` is the scheduled expiry of the permission, and abandoned or revised projects carry no
date of their own, so the date the record was last updated stands in for it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

US_END = pd.Timestamp("2025-12-31")
TIMED_REGIONS = ("CAISO", "MISO", "PJM")  # regions whose operational and withdrawal dates are nearly complete
US_OUTCOMES = {1: "operational", 2: "withdrawn"}
GB_OUTCOMES = {1: "operational", 2: "refused", 3: "withdrawn", 4: "lapsed", 5: "revised"}
GB_MIN_MW = 1.0  # the REPD threshold before 2021; the 150 kW projects added since are left out
GB_COUNTRIES = ("England", "Scotland", "Wales")  # the REPD also covers Northern Ireland, outside the GB system


def us_tech(row: pd.Series) -> str:
    t = str(row["type_clean"])
    if t in ("Solar", "Wind", "Battery", "Gas", "Offshore Wind"):
        return {"Offshore Wind": "Offshore wind"}.get(t, t)
    if t.startswith("Solar+") and "Battery" in t:
        return "Solar+battery"
    return "Other"


def united_states(path: Path, log: list[str]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="03. Complete Queue Data", header=1)
    log.append(f"LBNL: {len(df)} requests, status {df.q_status.value_counts().to_dict()}")
    df = df[df.project_type.isna() | (df.project_type == "Generation")]
    df = df[df.q_status.isin(["operational", "withdrawn", "active", "suspended"])]
    log.append(f"LBNL generation requests with a known status: {len(df)}")
    df = df[df.q_date.notna()].copy()
    event = np.select([df.q_status == "operational", df.q_status == "withdrawn"], [1, 2], 0)
    end = np.where(event == 1, df.on_date, np.where(event == 2, df.wd_date, US_END))
    out = pd.DataFrame(
        {
            "region": df.region.to_numpy(),
            "state": df.state.to_numpy(),
            "entry": df.q_date.to_numpy(),
            "entry_year": df.q_date.dt.year.to_numpy(),
            "end": pd.to_datetime(end),
            "event": event,
            "tech": df.apply(us_tech, axis=1).to_numpy(),
            "mw": df[["mw_1", "mw_2", "mw_3"]].fillna(0).clip(lower=0).sum(axis=1).to_numpy(),
            "ia": df.ia_date.to_numpy(),
        }
    )
    out["dated"] = out.end.notna()
    out["t"] = (out.end - out.entry).dt.days / 365.25
    out["t_ia"] = (pd.to_datetime(out.ia) - out.entry).dt.days / 365.25
    neg = out.dated & (out.t < 0)
    log.append(
        f"LBNL requests with a request date: {len(out)}; without the date of their outcome: "
        f"{int((~out.dated).sum())}; with the outcome dated before the request (dropped): {int(neg.sum())}"
    )
    return out[~neg].reset_index(drop=True)


def us_timed(us: pd.DataFrame, log: list[str] | None = None) -> pd.DataFrame:
    """Requests in the regions whose outcome dates are recorded, and dated."""
    m = us.region.isin(TIMED_REGIONS)
    out = us[m & us.dated].reset_index(drop=True)
    if log is not None:
        miss = us[m & ~us.dated]
        log.append(
            f"US timed sample ({', '.join(TIMED_REGIONS)}): {len(out)} requests; left out for a missing outcome date:"
            f" {len(miss)} ({miss.event.map(US_OUTCOMES).value_counts().to_dict()})"
        )
    return out


def gb_tech(t: str) -> str:
    return {
        "Solar Photovoltaics": "Solar",
        "Wind Onshore": "Wind",
        "Battery": "Battery",
        "Wind Offshore": "Offshore wind",
    }.get(str(t).strip(), "Other")


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip(), format="%d/%m/%Y", errors="coerce")


def great_britain(path: Path, log: list[str], lapse_overdue: bool = False, min_mw: float = GB_MIN_MW) -> pd.DataFrame:
    """REPD projects in Great Britain of 1 MW or more with an application date.

    With ``lapse_overdue``, projects still recorded as awaiting construction whose permission was due to expire
    before the end of the data are counted as lapsed at that date (a sensitivity check).
    """
    r = pd.read_csv(path, encoding="latin-1", low_memory=False)
    cols = {
        "sub": "Planning Application Submitted",
        "wdr": "Planning Application Withdrawn",
        "ref": "Planning Permission Refused",
        "apw": "Appeal Withdrawn",
        "apr": "Appeal Refused",
        "apg": "Appeal Granted",
        "grant": "Planning Permission  Granted",
        "sosr": "Secretary of State - Refusal",
        "sosg": "Secretary of State - Granted",
        "exp": "Planning Permission Expired",
        "uc": "Under Construction",
        "op": "Operational",
        "upd": "Record Last Updated (dd/mm/yyyy)",
    }
    d = pd.DataFrame({k: _date(r[c]) for k, c in cols.items()})
    status = r["Development Status (short)"].astype(str).str.strip()
    mw = pd.to_numeric(r["Installed Capacity (MWelec)"].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    events = ["wdr", "ref", "apw", "apr", "apg", "grant", "sosr", "sosg", "uc", "op", "upd"]
    end_of_data = min(d[events].max().max(), pd.Timestamp("2026-10-31"))
    log.append(f"REPD: {len(r)} projects, last date in the file {end_of_data.date()}")
    keep = (mw >= min_mw) & d["sub"].notna() & ~status.isin(["No Application Required", "No Application Made"])
    in_gb = r["Country"].astype(str).str.strip().isin(GB_COUNTRIES)
    log.append(
        f"REPD projects of {min_mw:g} MW or more with an application date: {int(keep.sum())},"
        f" of which in Great Britain: {int((keep & in_gb).sum())} (Northern Ireland left out)"
    )
    keep = keep & in_gb
    d, status, mw, tech = d[keep], status[keep], mw[keep], r.loc[keep, "Technology Type"].map(gb_tech)
    country = r.loc[keep, "Country"].astype(str).str.strip()

    event = pd.Series(0, index=d.index)
    end = pd.Series(end_of_data, index=d.index)
    approx = pd.Series(False, index=d.index)
    built = status.isin(["Operational", "Decommissioned"])
    event[built], end[built] = 1, d.op[built]
    ref = status.isin(["Application Refused", "Appeal Refused"])
    event[ref] = 2
    end[ref] = d[["ref", "apr", "sosr"]][ref].max(axis=1)
    wd = status.isin(["Application Withdrawn", "Appeal Withdrawn"])
    event[wd] = 3
    end[wd] = d[["wdr", "apw"]][wd].max(axis=1)
    exp = status == "Planning Permission Expired"
    event[exp] = 4
    end[exp] = d.exp[exp].fillna(d.upd[exp])
    ab = status == "Abandoned"
    event[ab], end[ab] = 4, d.upd[ab]
    rev = status == "Revised"
    event[rev], end[rev] = 5, d.upd[rev]
    approx[exp | ab | rev] = True
    if lapse_overdue:
        late = (status == "Awaiting Construction") & d.exp.notna() & (d.exp < end_of_data)
        event[late], end[late], approx[late] = 4, d.exp[late], True
        log.append(f"sensitivity: {int(late.sum())} projects awaiting construction past their expiry counted as lapsed")
    granted = d[["grant", "apg", "sosg"]].min(axis=1)
    out = pd.DataFrame(
        {
            "country": country.to_numpy(),
            "entry": d["sub"].to_numpy(),
            "entry_year": d["sub"].dt.year.to_numpy(),
            "end": end.to_numpy(),
            "event": event.to_numpy(),
            "status": status.to_numpy(),
            "tech": tech.to_numpy(),
            "mw": mw.to_numpy(),
            "granted": granted.to_numpy(),
            "approx_date": approx.to_numpy(),
        }
    )
    out["t"] = (pd.to_datetime(out.end) - out.entry).dt.days / 365.25
    out["t_grant"] = (pd.to_datetime(out.granted) - out.entry).dt.days / 365.25
    bad = out.end.isna() | (out.t < 0)
    log.append(
        f"REPD projects dropped for a missing or earlier-than-application outcome date: {int(bad.sum())}"
        f" ({out[bad].status.value_counts().to_dict()})"
    )
    out = out[~bad].reset_index(drop=True)
    out.attrs["end_of_data"] = end_of_data
    return out


def tec_register(path: Path, log: list[str]) -> pd.DataFrame:
    """NESO TEC register: one row per project stage."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["MW Effective From"] = pd.to_datetime(df["MW Effective From"], format="%d/%m/%Y", errors="coerce")
    log.append(f"TEC register of 4 December 2026: {len(df)} rows, {df['Project ID'].nunique()} projects")
    return df
