"""The two unit tables: every US coal and gas generator in EIA-860 from 2011 to 2025, every German coal and gas unit
in the Bundesnetzagentur list, each with its year of birth, its years at risk inside 2012-2025 and how it left.

Both tables follow the conventions of closures_core: ``born``, ``entry``, ``exit`` and ``event`` (0 = still open).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DERIVED = HERE / "derived"
WINDOW = (2012, 2025)
COAL = {"BIT", "SUB", "LIG", "ANT", "RC", "WC", "SC"}

# How a unit left the fleet
OPEN, RETIRED, CONVERTED, VANISHED = 0, 1, 2, 3
KVBG, ENWG_13B, OTHER = 1, 2, 3
CAUSE_DE = {
    "endgültig stillgelegt nach KVBG": KVBG,
    "endgültig stillgelegt nach § 13b EnWG": ENWG_13B,
    "endgültig stillgelegt ohne § 13b EnWG oder KVBG": OTHER,
}

US_GAS_TECH = {"ST": "steam turbine", "GT": "combustion turbine", "IC": "internal combustion engine"}
US_GAS_TECH.update({pm: "combined cycle" for pm in ("CA", "CT", "CS", "CC")})
DE_GAS_TECH = {
    "GasturbinenmitnachgeschalteterDampfturbine": "combined cycle",
    "GasturbinenmitAbhitzekessel": "gas turbine with heat recovery",
    "GasturbinenohneAbhitzekessel": "open-cycle gas turbine",
    "Verbrennungsmotor": "internal combustion engine",
    "KondensationsmaschinemitEntnahme": "steam turbine",
    "KondensationsmaschineohneEntnahme": "steam turbine",
    "GegendruckmaschinemitEntnahme": "steam turbine",
    "GegendruckmaschineohneEntnahme": "steam turbine",
}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def us_history() -> pd.DataFrame:
    h = pd.read_csv(DERIVED / "us_eia860_history.csv.gz", dtype=str)
    h["plant"] = pd.to_numeric(h.plant, errors="coerce").astype("Int64").astype(str)
    h["gen"] = h.gen.astype(str).str.strip().str.upper()
    h["key"] = h.plant + "|" + h.gen
    for c in ("year", "op_year", "ret_year", "mw"):
        h[c] = _num(h[c])
    for c in ("fuel", "pm", "status"):
        h[c] = h[c].astype(str).str.strip().str.upper()
    return h


def united_states(counts: list[str] | None = None) -> pd.DataFrame:
    """One row per US generator that burned coal or natural gas when first seen operable in 2011-2025.

    ``first_seen`` and ``last_seen`` are the first and last annual files listing it as operable. It enters the risk
    set the year after it is first seen. It leaves by retirement (the year EIA reports), by conversion away from coal
    (the first year its main fuel is no longer coal, almost always gas) or, if it drops out of the files with
    neither, by vanishing (the year after it was last seen). A unit that vanishes while a unit at the same plant, with
    the same first year of operation and a capacity within 10%, appears the next year was renamed: it is censored,
    not closed.
    """
    log = counts if counts is not None else []
    h = us_history()
    op = h[h.sheet == "operable"].sort_values(["key", "year"])
    first = op.groupby("key").first()
    last = op.groupby("key").last()
    u = pd.DataFrame(
        {
            "plant": first.plant,
            "born": first.op_year,
            "first_seen": first.year,
            "last_seen": last.year,
            "fuel0": first.fuel,
            "pm": first.pm,
            "mw": first.mw,
        }
    )
    u = u[u.fuel0.isin(COAL | {"NG"})]
    u["fuel"] = np.where(u.fuel0.isin(COAL), "coal", "gas")
    log.append(f"US generators burning coal or gas when first seen operable, 2011-2025: {len(u)}")

    retired = h[(h.sheet == "retired") & (h.status == "RE")].sort_values("year").groupby("key").ret_year.first()
    u["ret_year"] = retired.reindex(u.index)

    def conversion(g: pd.DataFrame) -> pd.Series:
        f, y = g.fuel.tolist(), g.year.tolist()
        i = next((i for i in range(1, len(f)) if f[i] not in COAL and f[i - 1] in COAL), None)
        return pd.Series({"conv_year": np.nan if i is None else y[i], "conv_fuel": None if i is None else f[i]})

    conv = op[op.key.isin(u.index[u.fuel == "coal"])].groupby("key")[["fuel", "year"]].apply(conversion)
    u = u.join(conv)

    # renamed units: vanished, with a successor at the same plant the next year
    gone = u[u.ret_year.isna() & (u.last_seen < WINDOW[1])]
    later = u[u.first_seen > WINDOW[0] - 1].reset_index()[["key", "plant", "born", "mw", "first_seen"]]
    m = gone.reset_index()[["key", "plant", "born", "mw", "last_seen"]].merge(
        later, on=["plant", "born"], suffixes=("", "_next")
    )
    m = m[(m.first_seen == m.last_seen + 1) & ((m.mw - m.mw_next).abs() <= 0.1 * m.mw + 0.5)]
    u["renamed"] = u.index.isin(set(m.key))

    # a successor carries on from its predecessor, so it is at risk from the year it is first seen
    u["entry"] = np.where(u.index.isin(set(m.key_next)), u.first_seen, u.first_seen + 1)
    u["exit"] = float(WINDOW[1])
    u["event"] = OPEN
    van = u.ret_year.isna() & (u.last_seen < WINDOW[1]) & ~u.renamed
    u.loc[van, ["exit", "event"]] = np.c_[u.last_seen[van] + 1, np.full(van.sum(), VANISHED)]
    ren = u.renamed & u.ret_year.isna()
    u.loc[ren, "exit"] = u.last_seen[ren]
    ret = u.ret_year.notna()
    u.loc[ret, ["exit", "event"]] = np.c_[u.ret_year[ret], np.full(ret.sum(), RETIRED)]
    cv = u.conv_year.notna() & (u.conv_year <= u.exit)
    u.loc[cv, ["exit", "event"]] = np.c_[u.conv_year[cv], np.full(cv.sum(), CONVERTED)]

    steps = [
        ("no year of first operation", u.born.notna()),
        (f"retired before {WINDOW[0]}", ~(u.ret_year < WINDOW[0])),
        (f"renamed in the file for {WINDOW[0]} (the new name carries on)", ~(u.renamed & (u.exit < u.entry))),
        (f"first seen operable in {WINDOW[1]}, so never at risk inside the window", u.first_seen < WINDOW[1]),
        ("closes before it is first at risk", u.exit >= u.entry),
    ]
    keep = pd.Series(True, index=u.index)
    for name, ok in steps:
        drop = keep & ~ok
        log.append(f"  dropped, {name}: {int(drop.sum())} units")
        keep &= ok
    u = u[keep].copy()
    for c in ("born", "entry", "exit", "event"):
        u[c] = u[c].astype(int)
    u["entry"] = np.maximum(u.entry, WINDOW[0])
    u = u[u.entry <= u.exit]
    u["tech"] = np.where(u.fuel == "coal", "coal", u.pm.map(US_GAS_TECH).fillna("other gas"))
    u["log_mw"] = np.log(u.mw.clip(lower=0.1))
    u["coal_rank"] = np.where(
        u.fuel0 == "BIT", "bituminous", np.where(u.fuel0.isin({"SUB", "LIG"}), "sub-bit/lignite", "other")
    )
    log.append(
        f"  renamed later in the window (censored, not closed): {int(u.renamed.sum())}; vanished without a record:"
        f" {int((u.event == VANISHED).sum())}"
    )
    return u


def retirements_missing_from_last_file(u: pd.DataFrame) -> tuple[int, int, float, float]:
    """US coal retirements in the window, and how many of them (and how much capacity) the 2025 file alone lists."""
    h = us_history()
    in2025 = set(h[(h.year == WINDOW[1]) & (h.sheet == "retired") & (h.status == "RE")].key)
    r = u[(u.fuel == "coal") & (u.event == RETIRED)]
    listed = r.index.isin(in2025)
    return len(r), int(listed.sum()), float(r.mw.sum()), float(r.mw[listed].sum())


def germany(counts: list[str] | None = None) -> pd.DataFrame:
    """One row per German coal or gas unit in the BNetzA list (sites of 10 MW or more), at risk in 2012-2025.

    A unit leaves at its year of final closure, by one of three routes: the coal phase-out law (KVBG), a closure
    notified under § 13b EnWG and found not to be needed for system security, or any other final closure. Units in
    a reserve or temporarily closed are still in existence and count as open.
    """
    log = counts if counts is not None else []
    d = pd.read_csv(DERIVED / "de_kraftwerksliste.csv.gz", dtype=str)
    d = d[d.Energietraeger.isin(["Steinkohle", "Braunkohle", "Erdgas"])].copy()
    log.append(f"German coal and gas units in the list: {len(d)}")
    d["born"] = _num(d.Jahr_Inbetriebnahme)
    d["closed"] = _num(d.Jahr_Stilllegung)
    d["cause"] = d.Kraftwerksstatus.map(CAUSE_DE).fillna(OPEN).astype(int)
    d["mw"] = _num(d.Nettonennleistung_MW)
    steps = [
        ("outside Germany (connected to the German grid)", d.Land == "Deutschland"),
        ("no year of commissioning", d.born.notna()),
        ("closed, with no year of closure", ~((d.cause > 0) & d.closed.isna())),
        (f"closed before {WINDOW[0]}", ~((d.cause > 0) & (d.closed < WINDOW[0]))),
        ("no capacity", d.mw.notna() & (d.mw > 0)),
    ]
    keep = pd.Series(True, index=d.index)
    for name, ok in steps:
        drop = keep & ~ok
        log.append(f"  dropped, {name}: {int(drop.sum())} units")
        keep &= ok
    d = d[keep].copy()
    d["born"] = d.born.astype(int)
    d["entry"] = np.maximum(WINDOW[0], d.born + 1)
    after = (d.cause > 0) & (d.closed > WINDOW[1])
    d["event"] = np.where(after, OPEN, d.cause)
    d["exit"] = np.where(d.event > 0, d.closed, WINDOW[1]).astype(int)
    d = d[d.entry <= d.exit].copy()
    d["fuel"] = d.Energietraeger.map({"Steinkohle": "coal", "Braunkohle": "coal", "Erdgas": "gas"})
    d["coal_kind"] = d.Energietraeger.map({"Steinkohle": "hard coal", "Braunkohle": "lignite"})
    d["tech"] = np.where(d.fuel == "coal", "coal", d.Technologie_Stromerzeugung.map(DE_GAS_TECH).fillna("other gas"))
    d["chp"] = (d.Waermeauskopplung_KWK == "Ja").astype(int)
    d["log_mw"] = np.log(d.mw.clip(lower=0.1))
    d["name"] = d.Anzeigename
    return d.set_index("EinheitMastrNummer")


def missing_by_year(u: pd.DataFrame) -> dict[str, list[float]]:
    """US coal capacity retired each year 2012-2025, found in the annual files and listed in the 2025 file alone."""
    h = us_history()
    in2025 = set(h[(h.year == WINDOW[1]) & (h.sheet == "retired") & (h.status == "RE")].key)
    r = u[(u.fuel == "coal") & (u.event == RETIRED)]
    years = list(range(WINDOW[0], WINDOW[1] + 1))
    found = r.groupby("exit").mw.sum().reindex(years, fill_value=0.0)
    listed = r[r.index.isin(in2025)].groupby("exit").mw.sum().reindex(years, fill_value=0.0)
    return {"year": years, "found_mw": found.round(1).tolist(), "listed_mw": listed.round(1).tolist()}


def us_open_coal(coal: pd.DataFrame) -> pd.DataFrame:
    """US coal units open at the end of the window, with their age and any planned retirement year in the 2025 file."""
    c = pd.read_csv(DERIVED / "us_eia860_2025.csv.gz", dtype=str)
    c["key"] = (
        pd.to_numeric(c["Plant Code"], errors="coerce").astype("Int64").astype(str)
        + "|"
        + c["Generator ID"].astype(str).str.strip().str.upper()
    )
    c = c[c.sheet == "Operable"].drop_duplicates("key").set_index("key")
    o = coal[coal.event == OPEN].copy()
    o["planned"] = _num(c["Planned Retirement Year"]).reindex(o.index)
    o["age"] = WINDOW[1] - o.born
    return o
