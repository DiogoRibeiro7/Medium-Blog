"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned files into data/
    python analysis.py > output.txt

Five sections: the sixteen venues and parties (lifespans by kind, closings by period and cause), the dated events,
New York City murders around the club decade, rents in New York and the U.S. in real terms, and the reported
figures with their basis.

Nothing here is a causal estimate. The venue table is the selection of clubs and parties named in the essay, and its
causes are a reading of the cited sources. The murder series shows when crime fell relative to the crackdown on
clubs, not why. The rent index measures tenants' rents across the New York metropolitan area, not the price of the
warehouses the clubs used, so it describes the pressure on space in general.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

GIULIANI = (1994, 2001)
PERIODS = [("before 1994", 1977, 1993), ("Giuliani years 1994-2001", 1994, 2001), ("2002 onward", 2002, 2026)]
CAUSES = ["policing_licensing", "real_estate", "business_other"]
BASE_YEAR = 1990


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def venues() -> pd.DataFrame:
    v = pd.read_csv(DATA / "venues.csv", dtype={"closed": "Int64", "last_documented": "Int64"})
    v["cause_secondary"] = v["cause_secondary"].fillna("")
    v["years_open"] = (v["closed"] - v["opened"]).astype("Int64")
    v["years_documented"] = v["last_documented"].fillna(v["closed"]) - v["opened"]
    return v


def section_venues(v: pd.DataFrame, out: dict) -> None:
    print("1. VENUES AND PARTIES (16 rows, a selection named in the essay, not a census)")
    print("   name                        kind      opened closed years  primary cause        secondary")
    for r in v.itertuples():
        closed = "" if pd.isna(r.closed) else int(r.closed)
        years = "" if pd.isna(r.years_open) else int(r.years_open)
        print(f"   {r.name:<27} {r.kind:<9} {r.opened:>6} {closed!s:>6} {years!s:>5}  {r.cause_primary:<20} {r.cause_secondary}")
    venues_only = v[v.kind != "party"]
    closed = venues_only.dropna(subset=["closed"])
    print(f"   venue runs: {len(venues_only)}, all closed: {len(closed) == len(venues_only)}")
    print(f"   median years open, all venue runs: {closed.years_open.median():.1f} (range {closed.years_open.min()}-{closed.years_open.max()})")
    for kind, g in closed.groupby("kind"):
        print(
            f"   median years open, {kind}: {g.years_open.median():.1f} over {len(g)} runs ({', '.join(f'{n} {int(y)}' for n, y in zip(g.name, g.years_open, strict=True))})"
        )
    parties = v[v.kind == "party"]
    for r in parties.itertuples():
        weekly = "" if pd.isna(r.closed) else f", weekly run {int(r.closed) - r.opened} years ({r.opened}-{int(r.closed)})"
        print(f"   party {r.name}: documented {r.opened}-{int(r.last_documented)}, {int(r.years_documented)} years{weekly}")
    longest = int(closed.years_open.max())
    print(
        f"   the longest venue run ({longest} years, {closed.loc[closed.years_open.idxmax(), 'name']}) against Shelter's documented {int(parties.set_index('name').loc['Shelter', 'years_documented'])} years"
    )

    print("   closings of venue runs and weekly party runs, by period and primary cause:")
    ended = v.dropna(subset=["closed"])
    table = {}
    for label, a, z in PERIODS:
        g = ended[ended.closed.between(a, z)]
        counts = {c: int((g.cause_primary == c).sum()) for c in CAUSES}
        anyp = int(((g.cause_primary == "policing_licensing") | (g.cause_secondary == "policing_licensing")).sum())
        anyr = int(((g.cause_primary == "real_estate") | (g.cause_secondary == "real_estate")).sum())
        table[label] = {"n": len(g), **counts, "any_policing": anyp, "any_real_estate": anyr, "names": list(g.name)}
        print(
            f"   {label:<26} n={len(g):>2}  policing {counts['policing_licensing']}  real estate {counts['real_estate']}  "
            f"business/other {counts['business_other']}  | policing as any cause {anyp}, real estate as any cause {anyr}"
        )
        print(f"      {', '.join(f'{n} ({int(c)})' for n, c in zip(g.name, g.closed, strict=True))}")
    pol = ended[(ended.cause_primary == "policing_licensing") | (ended.cause_secondary == "policing_licensing")]
    rea = ended[(ended.cause_primary == "real_estate") | (ended.cause_secondary == "real_estate")]
    giu = ended[ended.closed.between(*GIULIANI)]
    print(
        f"   closings in the Giuliani years: {len(giu)} of {len(ended)} ({100 * len(giu) / len(ended):.0f}%), in {GIULIANI[1] - GIULIANI[0] + 1} of the {int(ended.closed.max()) - int(ended.closed.min()) + 1} years from the first closing to the last"
    )
    mega = closed[closed.kind == "megaclub"]
    print(
        f"   megaclub runs closed by the end of 2001: {int((mega.closed <= 2001).sum())} of {len(mega)}, the exception: {', '.join(mega[mega.closed > 2001].name)}"
    )
    print(f"   policing or licensing as any cause: {len(pol)} closings, years {', '.join(str(int(y)) for y in sorted(pol.closed))}")
    print(f"   real estate as any cause: {len(rea)} closings, years {', '.join(str(int(y)) for y in sorted(rea.closed))}")
    print(f"   median closing year, policing as any cause: {pol.closed.median():.0f}, real estate as any cause: {rea.closed.median():.0f}")
    wc = v[v.neighbourhood == "West Chelsea"]
    print(f"   West Chelsea rows: {len(wc)} ({', '.join(wc.name)})")
    print(
        f"   rows sharing 530 West 27th Street: {', '.join(v[v.address == '530 West 27th Street'].name)}, rows sharing 6 Hubert Street: {', '.join(v[v.address.str.contains('6 Hubert')].name)}"
    )
    out["venues"] = [
        {
            "name": r.name,
            "kind": r.kind,
            "opened": int(r.opened),
            "closed": None if pd.isna(r.closed) else int(r.closed),
            "last_documented": None if pd.isna(r.last_documented) else int(r.last_documented),
            "cause_primary": r.cause_primary,
            "cause_secondary": r.cause_secondary,
        }
        for r in v.itertuples()
    ]
    out["closings"] = table
    print()


def section_events(e: pd.DataFrame, out: dict) -> None:
    print("2. DATED EVENTS (22 rows, 1926-2023)")
    print("   by category: " + ", ".join(f"{k} {n}" for k, n in e.category.value_counts().sort_index().items()))
    for label, a, z in PERIODS:
        g = e[e.year.between(a, z)]
        print(f"   {label:<26} " + ", ".join(f"{k} {n}" for k, n in g.category.value_counts().sort_index().items()))
    for r in e.itertuples():
        print(f"   {r.year} {'' if pd.isna(r.date) else r.date:<10} [{r.category}] {r.subject}")
    print(f"   Cabaret Law in force: 1926 to 2017, {2017 - 1926} years")
    print(f"   Dia on West 22nd Street (1987) to the West Chelsea rezoning (2005): {2005 - 1987} years, to the High Line (2009): {2009 - 1987} years")
    out["events"] = [{"year": int(r.year), "subject": r.subject, "category": r.category} for r in e.itertuples()]
    print()


def section_murders(m: pd.DataFrame, out: dict) -> None:
    print("3. NEW YORK CITY MURDERS (NYPD historical table, transcribed)")
    s = m.set_index("year")["murders"]
    peak = int(s.loc[1980:2017].idxmax())
    print(f"   peak since 1939: {s[peak]:,} in {peak}")
    for y in (1980, 1985, 1987, 1988, 1990, 1991, 1993, 1994, 1995, 1997, 1998, 2001, 2005, 2010, 2017):
        print(f"   {y}  {s[y]:>5,}")
    a, z = GIULIANI
    before = s[a - 1]
    print(f"   {peak} -> {a - 1} (before the Giuliani years): {s[peak]:,} -> {before:,}, {pct(s[peak], before):+.1f}%")
    print(f"   {a - 1} -> {z} (the two terms): {before:,} -> {s[z]:,}, {pct(before, s[z]):+.1f}%")
    print(f"   {peak} -> 1995 (Sound Factory closes in January): {pct(s[peak], s[1995]):+.1f}%")
    print(f"   {peak} -> 1997 (Nightclub Enforcement Task Force): {s[peak]:,} -> {s[1997]:,}, {pct(s[peak], s[1997]):+.1f}%")
    print(f"   {peak} -> 2001 (Twilo and Tunnel close): {pct(s[peak], s[2001]):+.1f}%")
    total = s[peak] - s[z]
    print(f"   share of the {peak}-{z} fall that came before {a}: {100 * (s[peak] - before) / total:.1f}%")
    print(f"   share of the {peak}-{z} fall that came before 1997: {100 * (s[peak] - s[1996]) / total:.1f}%")
    falls = s.loc[peak:2001].diff().dropna()
    print(f"   consecutive annual falls from {peak}: " + ", ".join(f"{int(y)} {int(d):+d}" for y, d in falls.items()))
    out["murders"] = {"years": [int(y) for y in s.loc[1980:2017].index], "values": [int(x) for x in s.loc[1980:2017].values]}
    print()


def annual(name: str) -> pd.Series:
    d = pd.read_csv(DATA / f"{name}.csv").dropna()
    d["year"] = d.observation_date.str[:4].astype(int)
    return d.groupby("year")[name].mean()


def section_rents(out: dict) -> None:
    print("4. RENT OF PRIMARY RESIDENCE IN REAL TERMS (BLS CPI-U, annual means, deflated by all-items CPI-U)")
    ny, us, cpi = annual("CUUSA101SEHA"), annual("CUUR0000SEHA"), annual("CPIAUCNS")
    counts = pd.read_csv(DATA / "CPIAUCNS.csv").dropna().assign(y=lambda d: d.observation_date.str[:4]).groupby("y").size()
    short = counts[counts < 12]
    print(
        f"   New York rent observations: semiannual, {ny.index.min()}-{ny.index.max()}. Years with fewer than 12 CPI months: {', '.join(f'{y} ({n})' for y, n in short.items())}"
    )
    years = list(range(ny.index.min(), ny.index.max() + 1))
    real_ny = 100 * (ny / cpi.loc[years]) / (ny[BASE_YEAR] / cpi[BASE_YEAR])
    real_us = 100 * (us.loc[years] / cpi.loc[years]) / (us[BASE_YEAR] / cpi[BASE_YEAR])
    ratio = 100 * (ny / us.loc[years]) / (ny[BASE_YEAR] / us[BASE_YEAR])
    print(f"   real rent index, {BASE_YEAR} = 100:  year   New York   U.S.   New York relative to U.S.")
    for y in (1984, 1987, 1990, 1994, 1995, 1997, 2001, 2004, 2005, 2007, 2009, 2010, 2015, 2019, 2020, 2025):
        print(f"   {y:>38}   {real_ny[y]:7.1f}  {real_us[y]:6.1f}   {ratio[y]:6.1f}")
    for a, z in ((1984, 1994), (1990, 1994), (1994, 2001), (1990, 2001), (2001, 2009), (1994, 2009), (1990, 2025), (2001, 2025)):
        print(
            f"   {a} -> {z}: real New York rent {pct(real_ny[a], real_ny[z]):+.1f}%, real U.S. rent {pct(real_us[a], real_us[z]):+.1f}%, New York relative to U.S. {pct(ratio[a], ratio[z]):+.1f}%"
        )
    g_ny, g_us = pct(real_ny[2001], real_ny[2009]), pct(real_us[2001], real_us[2009])
    print(f"   2001 -> 2009: the New York real rise is {g_ny / g_us:.1f} times the U.S. real rise")
    low = int(real_ny.loc[1990:2001].idxmin())
    print(f"   lowest real New York rent in 1990-2001: {real_ny[low]:.1f} in {low}")
    print(f"   nominal New York rent index (1982-84=100): {ny[1990]:.1f} in 1990, {ny[2001]:.1f} in 2001, {ny[2025]:.1f} in 2025")
    out["rents"] = {
        "years": years,
        "real_ny": [round(float(real_ny[y]), 3) for y in years],
        "real_us": [round(float(real_us[y]), 3) for y in years],
        "base_year": BASE_YEAR,
    }
    print()


def section_figures(f: pd.DataFrame, out: dict) -> None:
    print("5. REPORTED FIGURES, WITH THE BASIS OF EACH (none audited)")
    for r in f.itertuples():
        print(f"   {r.year}  {r.subject}: {r.measure} = {r.value:,} {r.unit} [{r.basis}]")
    v = f.set_index(["subject", "measure"])["value"]
    lic, est = v[("New York City", "cabaret_licences")], v[("New York City", "licensed_food_service_establishments")]
    print(f"   cabaret licences per 1,000 licensed food service establishments, 2016: {1000 * lic / est:.1f} (one in {est / lic:.0f})")
    out["figures"] = {f"{r.subject}|{r.measure}": r.value for r in f.itertuples()}
    print()


def main() -> None:
    out: dict = {}
    section_venues(venues(), out)
    section_events(pd.read_csv(DATA / "events.csv"), out)
    section_murders(pd.read_csv(DATA / "nypd_murders_1939_2017.csv"), out)
    section_rents(out)
    section_figures(pd.read_csv(DATA / "reported_figures.csv"), out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
