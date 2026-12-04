"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned files into data/
    python analysis.py > output.txt

Seven sections: AIDS diagnoses and deaths in San Francisco (SFDPH Table 10), the population of Burning Man, rents
in San Francisco and the U.S. in real terms, Ellis Act eviction notices, the twelve venues and parties, the dated
events, and the reported figures with their basis.

Nothing here is a causal estimate. The AIDS table counts residents diagnosed in San Francisco and deaths from any
cause among them, so it measures the loss in the city's population of people with AIDS, not the loss among
dancers. The rent index covers tenants' rents across the San Francisco-Oakland-Hayward area, not the commercial
rents that clubs pay. Ellis Act notices count units, not tenants, and leave out buyouts. The venue table is the
selection of places named in the essay, not a census.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

BASE_YEAR = 1995
CAUSES = ["neighbours_noise", "policing_licensing", "real_estate", "pandemic", "unknown"]


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def section_aids(a: pd.DataFrame, out: dict) -> None:
    print("1. AIDS IN SAN FRANCISCO (SFDPH preliminary annual report 2025, Table 10; 2025 incomplete)")
    s = a.set_index("year")
    print(f"   totals 1980-2025: {s.aids_diagnoses.sum():,} diagnoses, {s.aids_deaths.sum():,} deaths")
    print("   year  diagnoses  deaths  living with AIDS")
    for y in (
        1980,
        1981,
        1982,
        1983,
        1984,
        1985,
        1986,
        1987,
        1988,
        1989,
        1990,
        1991,
        1992,
        1993,
        1994,
        1995,
        1996,
        1997,
        1998,
        2000,
        2005,
        2010,
        2012,
        2013,
        2015,
        2020,
        2024,
        2025,
    ):
        r = s.loc[y]
        print(f"   {y}  {r.aids_diagnoses:>9,}  {r.aids_deaths:>6,}  {r.persons_living_with_aids:>15,}")
    peak = int(s.aids_deaths.idxmax())
    print(f"   peak year of deaths: {peak} with {s.aids_deaths[peak]:,} ({s.aids_deaths[peak] / 52:.1f} a week)")
    peak_dx = int(s.aids_diagnoses.idxmax())
    print(f"   peak year of diagnoses: {peak_dx} with {s.aids_diagnoses[peak_dx]:,}")
    total = s.aids_deaths.sum()
    for a_, z in ((1981, 1986), (1981, 1996), (1987, 1996), (1989, 1994), (1990, 1995), (1997, 2025)):
        d = s.aids_deaths.loc[a_:z].sum()
        print(f"   deaths {a_}-{z}: {d:,} ({100 * d / total:.1f}% of all deaths 1980-2025)")
    print(
        f"   deaths 1995 -> 1996: {pct(s.aids_deaths[1995], s.aids_deaths[1996]):+.1f}%, 1996 -> 1997: {pct(s.aids_deaths[1996], s.aids_deaths[1997]):+.1f}%, "
        f"1995 -> 1997: {pct(s.aids_deaths[1995], s.aids_deaths[1997]):+.1f}%, 1992 -> 1997: {pct(s.aids_deaths[1992], s.aids_deaths[1997]):+.1f}%"
    )
    over = s[s.aids_deaths > s.aids_diagnoses].index
    print(f"   years with more deaths than diagnoses: {', '.join(str(y) for y in over)}")
    living_peak = int(s.persons_living_with_aids.idxmax())
    print(
        f"   persons living with AIDS: {s.persons_living_with_aids[1996]:,} in 1996, peak {s.persons_living_with_aids[living_peak]:,} in {living_peak}, "
        f"{s.persons_living_with_aids[2025]:,} in 2025"
    )
    print(f"   deaths in 1982, the year Patrick Cowley died: {s.aids_deaths[1982]}; in 1988, the year Sylvester died: {s.aids_deaths[1988]:,}")
    cum = s.aids_deaths.cumsum()
    print(f"   cumulative deaths by end of 1988: {cum[1988]:,}; by end of 1992: {cum[1992]:,}; by end of 1996: {cum[1996]:,}")
    out["aids"] = {
        "years": [int(y) for y in s.index],
        "deaths": [int(x) for x in s.aids_deaths],
        "diagnoses": [int(x) for x in s.aids_diagnoses],
    }
    print()


def section_burning_man(b: pd.DataFrame, out: dict) -> None:
    print("2. BURNING MAN POPULATION (Wikipedia event table; estimates before the late 1990s)")
    s = b.set_index("year").population
    for y in (1986, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2005, 2010, 2013, 2019, 2022, 2025):
        print(f"   {y}: {s[y]:>6,}  {b.set_index('year').location[y]}")
    print(f"   1991 -> 1996: x{s[1996] / s[1991]:.0f}; 1996 -> 2000: x{s[2000] / s[1996]:.1f}; 1991 -> 2000: x{s[2000] / s[1991]:.0f}")
    first10k = int(s[s >= 10000].index.min())
    print(f"   first year at 10,000 or more: {first10k}; peak {s.max():,} in {int(s.idxmax())}")
    g = (s[2000] / s[1991]) ** (1 / 9) - 1
    print(f"   compound annual growth 1991-2000: {100 * g:.0f}% a year")
    out["burning_man"] = {"years": [int(y) for y in s.index], "population": [int(x) for x in s]}
    print()


def annual(name: str) -> pd.Series:
    d = pd.read_csv(DATA / f"{name}.csv").dropna()
    d["year"] = d.observation_date.str[:4].astype(int)
    return d.groupby("year")[name].mean()


def section_rents(out: dict) -> None:
    print("3. RENT OF PRIMARY RESIDENCE IN REAL TERMS (BLS CPI-U, annual means, deflated by the U.S. all-items CPI-U)")
    sf, us, cpi = annual("CUUSA422SEHA"), annual("CUUR0000SEHA"), annual("CPIAUCNS")
    print(f"   San Francisco-Oakland-Hayward rent: semiannual, {sf.index.min()}-{sf.index.max()}")
    years = list(range(sf.index.min(), sf.index.max() + 1))
    real_sf = 100 * (sf / cpi.loc[years]) / (sf[BASE_YEAR] / cpi[BASE_YEAR])
    real_us = 100 * (us.loc[years] / cpi.loc[years]) / (us[BASE_YEAR] / cpi[BASE_YEAR])
    ratio = 100 * (sf / us.loc[years]) / (sf[BASE_YEAR] / us[BASE_YEAR])
    print(f"   real rent index, {BASE_YEAR} = 100:  year   San Francisco   U.S.   San Francisco relative to U.S.")
    for y in (
        1984,
        1987,
        1990,
        1993,
        1995,
        1997,
        1999,
        2000,
        2001,
        2002,
        2003,
        2004,
        2005,
        2008,
        2010,
        2012,
        2014,
        2016,
        2019,
        2020,
        2021,
        2023,
        2025,
    ):
        print(f"   {y:>38}   {real_sf[y]:12.1f}  {real_us[y]:6.1f}   {ratio[y]:6.1f}")
    for a_, z in (
        (1984, 1995),
        (1995, 2001),
        (2001, 2004),
        (2004, 2010),
        (2010, 2016),
        (2010, 2019),
        (2019, 2021),
        (1995, 2019),
        (1995, 2025),
        (1984, 2025),
    ):
        print(
            f"   {a_} -> {z}: real SF rent {pct(real_sf[a_], real_sf[z]):+.1f}%, real U.S. rent {pct(real_us[a_], real_us[z]):+.1f}%, "
            f"SF relative to U.S. {pct(ratio[a_], ratio[z]):+.1f}%"
        )
    for a_, z in ((1995, 2001), (2010, 2019)):
        g_sf, g_us = pct(real_sf[a_], real_sf[z]), pct(real_us[a_], real_us[z])
        print(f"   {a_} -> {z}: the SF real rise is {g_sf / g_us:.1f} times the U.S. real rise")
    peak = int(ratio.loc[1995:2005].idxmax())
    print(f"   SF relative to U.S. peaks in 1995-2005 in {peak} at {ratio[peak]:.1f}; overall peak in {int(ratio.idxmax())} at {ratio.max():.1f}")
    print(
        f"   nominal SF rent index (1982-84=100): {sf[1984]:.1f} in 1984, {sf[1995]:.1f} in 1995, {sf[2001]:.1f} in 2001, "
        f"{sf[2019]:.1f} in 2019, {sf[2025]:.1f} in 2025"
    )
    print(
        f"   nominal SF rent 1995 -> 2001: {pct(sf[1995], sf[2001]):+.1f}%; 2010 -> 2019: {pct(sf[2010], sf[2019]):+.1f}%; "
        f"1984 -> 2025: x{sf[2025] / sf[1984]:.1f}"
    )
    out["rents"] = {
        "years": years,
        "real_sf": [round(float(real_sf[y]), 3) for y in years],
        "real_us": [round(float(real_us[y]), 3) for y in years],
        "base_year": BASE_YEAR,
    }
    print()


def section_ellis(e: pd.DataFrame, out: dict) -> None:
    print("4. ELLIS ACT EVICTION NOTICES BY RENT BOARD YEAR (March to February; units, not tenants)")
    for r in e.itertuples():
        el = "missing" if pd.isna(r.ellis_notices) else f"{int(r.ellis_notices):>4}"
        extra = (
            ""
            if pd.isna(r.owner_move_in_notices)
            else (f"  owner move-in {int(r.owner_move_in_notices):>5,}  no-fault {int(r.no_fault_notices):>5,}  total {int(r.total_notices):>5,}")
        )
        print(f"   {r.rent_board_year}  Ellis {el}{extra}  [{r.source_kind}]")
    s = e.set_index("rent_board_year").ellis_notices
    print(f"   1997-98 -> 1999-2000: {int(s['1997-98'])} -> {int(s['1999-00'])}")
    boom = s[["1998-99", "1999-00", "2000-01", "2001-02"]].sum()
    second = s[["2012-13", "2013-14", "2014-15", "2015-16", "2016-17"]].sum()
    print(f"   notices in the four Rent Board years 1998-99 to 2001-02: {int(boom)}; in the five years 2012-13 to 2016-17: {int(second)}")
    print(f"   2009-10 (trough) {int(s['2009-10'])} -> 2013-14 {int(s['2013-14'])}: x{s['2013-14'] / s['2009-10']:.1f}")
    recent = s[["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]]
    print(f"   mean of 2020-21 to 2025-26: {recent.mean():.0f}")
    known = e.dropna(subset=["ellis_notices"])
    print(f"   total of the {len(known)} known years: {int(known.ellis_notices.sum()):,}")
    nf = e.dropna(subset=["no_fault_notices"]).set_index("rent_board_year")
    print(
        f"   owner move-in notices peak {int(nf.owner_move_in_notices.max()):,} in {nf.owner_move_in_notices.idxmax()}; "
        f"no-fault peak {int(nf.no_fault_notices.max()):,} in {nf.no_fault_notices.idxmax()}"
    )
    out["ellis"] = {
        "end_years": [int(x) for x in e.end_year],
        "labels": list(e.rent_board_year),
        "notices": [None if pd.isna(x) else int(x) for x in e.ellis_notices],
    }
    print()


def section_venues(v: pd.DataFrame, out: dict) -> None:
    print("5. VENUES AND PARTIES (12 rows, a selection named in the essay, not a census)")
    v = v.copy()
    v["cause_secondary"] = v["cause_secondary"].fillna("")
    for r in v.itertuples():
        closed = "" if pd.isna(r.closed) else int(r.closed)
        years = "" if pd.isna(r.closed) else int(r.closed) - r.opened
        print(f"   {r.name:<33} {r.kind:<13} {r.opened} {closed!s:>5} {years!s:>3}  {r.status:<8} {r.cause_primary:<18} {r.cause_secondary}")
    ended = v[v.status == "closed"]
    print(f"   rows closed: {len(ended)}, running: {int((v.status == 'running').sum())}")
    counts = {c: int((ended.cause_primary == c).sum()) for c in CAUSES}
    print("   closed rows by primary cause: " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    re_any = ended[(ended.cause_primary == "real_estate") | (ended.cause_secondary == "real_estate")]
    print(f"   real estate as primary or secondary cause: {len(re_any)} ({', '.join(re_any.name)})")
    known = ended.dropna(subset=["closed"])
    runs = known.closed - known.opened
    print(f"   closed rows with both years: {len(known)}, median run {runs.median():.1f} years, range {int(runs.min())}-{int(runs.max())}")
    out["venues"] = {"closed_by_cause": counts}
    print()


def section_events(e: pd.DataFrame, out: dict) -> None:
    print("6. DATED EVENTS")
    for r in e.itertuples():
        d = r.date if isinstance(r.date, str) else str(r.year)
        print(f"   {d:<10} [{r.category}] {r.subject}: {r.detail}")
    print("   events by category: " + ", ".join(f"{k} {n}" for k, n in e.category.value_counts().items()))
    out["events"] = [{"year": int(r.year), "subject": r.subject, "category": r.category} for r in e.itertuples()]
    print()


def section_figures(f: pd.DataFrame, out: dict) -> None:
    print("7. REPORTED FIGURES, WITH THE BASIS OF EACH (none audited)")
    for r in f.itertuples():
        print(f"   {r.year}  {r.subject}: {r.measure} = {r.value:,} {r.unit} [{r.basis}]")
    v = f.set_index(["subject", "measure"])["value"]
    before, after = v[("The Stud", "rent_before_sale")], v[("The Stud", "rent_after_sale")]
    print(f"   the Stud's rent after the 2016 sale: x{after / before:.1f} ({pct(before, after):+.0f}%)")
    cap = v[("I-Beam", "capacity")]
    aids = pd.read_csv(DATA / "sf_aids_by_year_1980_2025.csv").set_index("year").aids_deaths
    print(
        f"   AIDS deaths per I-Beam capacity ({cap:,}): 1988 {aids[1988] / cap:.1f}, 1991 {aids[1991] / cap:.1f}, 1992 {aids[1992] / cap:.1f}, "
        f"1981-1996 {aids.loc[1981:1996].sum() / cap:.0f}"
    )
    out["figures"] = {f"{r.subject}|{r.measure}": r.value for r in f.itertuples()}
    print()


def main() -> None:
    out: dict = {}
    section_aids(pd.read_csv(DATA / "sf_aids_by_year_1980_2025.csv"), out)
    section_burning_man(pd.read_csv(DATA / "burning_man_population.csv"), out)
    section_rents(out)
    section_ellis(pd.read_csv(DATA / "sf_eviction_notices_1997_2026.csv"), out)
    section_venues(pd.read_csv(DATA / "venues.csv", dtype={"closed": "Int64", "last_documented": "Int64"}), out)
    section_events(pd.read_csv(DATA / "events.csv"), out)
    section_figures(pd.read_csv(DATA / "reported_figures.csv"), out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
