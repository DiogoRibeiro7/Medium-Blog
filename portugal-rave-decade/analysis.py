"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned files into data/
    python analysis.py > output.txt

Six sections: live births in Portugal (1960-2025) and the two birth cohorts the article compares, the population
aged 20-29 (1960-2025) as a level and as a share, the age profile on 1 January 1995 and on 1 January 2025 with
the same birth years followed across the thirty years, the dated timeline of the scene and of its revival, the
reported figures with the basis of each, and the pace of the Kaos Records catalogue numbers.

Nothing here is a causal estimate. The demographic sections describe the size of the generation that was young
during the rave decade and the size of the generations that came after it, which is the background of the
article's conjecture, not a test of it. Eurostat flags a break in series on 1 January 2022 (the 2021 census and a
revision of migration), so every comparison that crosses it is labelled. The music tables are a compilation of
dated events and reported claims, and the script prints the basis of every claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

BANDS = ["Y15-19", "Y20-24", "Y25-29", "Y30-34", "Y35-39", "Y40-44", "Y45-49", "Y50-54", "Y55-59", "Y60-64"]
RAVE_DECADE = (1993, 2001)  # Rave On in Coimbra (February 1993) to Touch Me at UK number one (January 2001)
REVIVAL_DECADE = (2016, 2025)  # the Paraíso label (2016) to the Paraíso film (2025)
BREAK_YEAR = 2022
PERIODS = [
    ("before the raves", 1982, 1992),
    ("rave decade", 1993, 2001),
    ("between", 2002, 2015),
    ("revival", 2016, 2026),
]


def twenties_cohort(decade: tuple[int, int]) -> tuple[int, int]:
    """Birth years of everyone who was aged 20-29 at some point during the decade."""
    return decade[0] - 29, decade[1] - 20


def eurostat(name: str, fixed: dict[str, str]) -> tuple[pd.DataFrame, dict[tuple[str, int], str]]:
    """Read a Eurostat JSON-stat response into a frame (rows: time, columns: the free dimension) and the status flags."""
    d = json.loads((DATA / name).read_text())
    dims, size = d["id"], d["size"]
    index = {k: d["dimension"][k]["category"]["index"] for k in dims}
    free = [k for k in dims if k not in fixed and k != "time"]
    cols = sorted(index[free[0]], key=index[free[0]].get) if free else ["value"]
    rows, flags = {}, {}
    for t in sorted(index["time"], key=index["time"].get):
        row = {}
        for c in cols:
            sel = {**fixed, "time": t, **({free[0]: c} if free else {})}
            p = 0
            for k, s in zip(dims, size, strict=True):
                p = p * s + index[k][sel[k]]
            v = d["value"].get(str(p))
            row[c] = None if v is None else int(v)
            f = d.get("status", {}).get(str(p))
            if f:
                flags[(c, int(t))] = f
        rows[int(t)] = row
    return pd.DataFrame.from_dict(rows, orient="index"), flags


def births() -> pd.Series:
    df, _ = eurostat("demo_gind_pt.json", {"freq": "A", "indic_de": "LBIRTH", "geo": "PT"})
    return df["value"].dropna().astype(int)


def age_groups() -> tuple[pd.DataFrame, dict[tuple[str, int], str]]:
    return eurostat("demo_pjangroup_pt.json", {"freq": "A", "unit": "NR", "sex": "T", "geo": "PT"})


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def section_births(b: pd.Series, out: dict) -> None:
    print("1. LIVE BIRTHS IN PORTUGAL, 1960-2025 (Eurostat demo_gind, LBIRTH)")
    print(f"   years available: {b.index.min()}-{b.index.max()}")
    peak = int(b.idxmax())
    print(f"   peak: {b[peak]:,} in {peak}")
    for y in (1960, 1970, 1974, 1976, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024, 2025):
        if y in b.index:
            print(f"   {y}  {b[y]:>7,}")
    low = int(b.loc[2000:].idxmin())
    print(f"   lowest since 2000: {b[low]:,} in {low}")
    rave = twenties_cohort(RAVE_DECADE)
    revival = twenties_cohort(REVIVAL_DECADE)
    cohorts = {}
    for name, decade, (a, z) in (("rave", RAVE_DECADE, rave), ("revival", REVIVAL_DECADE, revival)):
        s = b.loc[a:z]
        cohorts[name] = {"from": a, "to": z, "years": len(s), "total": int(s.sum()), "mean": float(s.mean())}
        print(
            f"   {name} cohort, aged 20-29 at some point in {decade[0]}-{decade[1]}: born {a}-{z} ({len(s)} birth years), "
            f"{s.sum():,} births, {s.mean():,.0f} a year"
        )
    r, v = cohorts["rave"], cohorts["revival"]
    print(f"   revival cohort against rave cohort, births a year: {pct(r['mean'], v['mean']):+.1f}% (ratio {v['mean'] / r['mean']:.2f})")
    print(f"   rave cohort against revival cohort, births a year: {pct(v['mean'], r['mean']):+.1f}% (ratio {r['mean'] / v['mean']:.2f})")
    print(f"   1962 peak against 2024: {pct(b[1962], b[2024]):+.1f}%")
    out["births"] = {"years": [int(y) for y in b.index], "values": [int(v) for v in b.values], "cohorts": cohorts}
    print()


def section_twenties(p: pd.DataFrame, flags: dict, out: dict) -> pd.Series:
    print("2. POPULATION AGED 20-29 ON 1 JANUARY, 1960-2025 (Eurostat demo_pjangroup, 20-24 plus 25-29)")
    broken = sorted({y for (_, y), f in flags.items() if f == "b"})
    print(f"   break-in-series flag 'b' on: {', '.join(str(y) for y in broken)} (every age group)")
    t = p["Y20-24"] + p["Y25-29"]
    share = 100 * t / p["TOTAL"]
    peak = int(t.idxmax())
    print(f"   peak level: {t[peak]:,} in {peak}, {share[peak]:.1f}% of the population")
    speak = int(share.idxmax())
    print(f"   peak share: {share[speak]:.1f}% in {speak} ({t[speak]:,})")
    a, z = RAVE_DECADE
    print(
        f"   rave decade {a}-{z}: mean {t.loc[a:z].mean():,.0f}, range {t.loc[a:z].min():,}-{t.loc[a:z].max():,}, share {share.loc[a:z].min():.1f}%-{share.loc[a:z].max():.1f}%"
    )
    for y in (1960, 1970, 1980, 1985, 1990, 1993, 1995, 2001, 2010, 2016, 2020, 2021, 2022, 2025):
        print(f"   {y}  {t[y]:>9,}  {share[y]:5.1f}%{'   (break in series)' if y in broken else ''}")
    pre = t.loc[: BREAK_YEAR - 1]
    low = int(pre.loc[peak:].idxmin())
    print(f"   lowest before the break: {t[low]:,} in {low}, {pct(t[peak], t[low]):+.1f}% from the {peak} peak, share {share[low]:.1f}%")
    print(f"   2021 -> 2022, across the break: {t[2021]:,} -> {t[2022]:,} ({pct(t[2021], t[2022]):+.1f}%)")
    print(f"   2022 -> 2025, after the break: {t[2022]:,} -> {t[2025]:,} ({pct(t[2022], t[2025]):+.1f}%)")
    print(f"   2025 against the {peak} peak: {pct(t[peak], t[2025]):+.1f}% (crosses the break)")
    print(f"   2025 against 1995: {pct(t[1995], t[2025]):+.1f}%, share {share[1995]:.1f}% -> {share[2025]:.1f}% (crosses the break)")
    for band in ("Y15-19", "Y20-24", "Y25-29"):
        y = int(p[band].loc[: BREAK_YEAR - 1].idxmax())
        print(f"   single band {band}: peak {p[band][y]:,} in {y}")
    out["twenties"] = {
        "years": [int(y) for y in t.index],
        "level": [int(v) for v in t.values],
        "share": [round(float(v), 3) for v in share.values],
        "peak_year": peak,
        "low_year": low,
        "break_year": BREAK_YEAR,
    }
    print()
    return t


def section_profile(p: pd.DataFrame, t: pd.Series, out: dict) -> None:
    print("3. AGE PROFILE, 1 JANUARY 1995 AND 1 JANUARY 2025 (crosses the 2022 break)")
    print("   band      1995        2025     change")
    for band in BANDS:
        print(f"   {band:<7} {p[band][1995]:>9,}   {p[band][2025]:>9,}   {pct(p[band][1995], p[band][2025]):+6.1f}%")
    then = ["Y20-24", "Y25-29", "Y30-34"]
    now = ["Y50-54", "Y55-59", "Y60-64"]
    c95, c25 = int(p.loc[1995, then].sum()), int(p.loc[2025, now].sum())
    print(f"   same birth years (1960-1974): aged 20-34 in 1995 {c95:,}, aged 50-64 in 2025 {c25:,}, {pct(c95, c25):+.1f}%")
    c21 = int(p.loc[2021, ["Y45-49", "Y50-54", "Y55-59"]].sum())
    c91 = int(p.loc[1991, ["Y15-19", "Y20-24", "Y25-29"]].sum())
    print(f"   same birth years (1962-1976), before the break: aged 15-29 in 1991 {c91:,}, aged 45-59 in 2021 {c21:,}, {pct(c91, c21):+.1f}%")
    mid = p["Y45-49"] + p["Y50-54"] + p["Y55-59"]
    ratio = mid / t
    for y in (1995, 2001, 2010, 2016, 2020, 2021, 2025):
        print(f"   ratio of 45-59 to 20-29 in {y}: {mid[y]:,} / {t[y]:,} = {ratio[y]:.2f}")
    hi = int(ratio.loc[: BREAK_YEAR - 1].idxmax())
    print(f"   highest ratio before the break: {ratio[hi]:.2f} in {hi}")
    print(f"   45-59 in 2025: {mid[2025]:,}, {100 * mid[2025] / p['TOTAL'][2025]:.1f}% of {p['TOTAL'][2025]:,}")
    out["profile"] = {
        "bands": BANDS,
        "y1995": [int(p[b][1995]) for b in BANDS],
        "y2025": [int(p[b][2025]) for b in BANDS],
        "cohort_1995": then,
        "cohort_2025": now,
        "ratio_years": [int(y) for y in ratio.index],
        "ratio": [round(float(v), 4) for v in ratio.values],
    }
    print()


def section_timeline(tl: pd.DataFrame, out: dict) -> None:
    print("4. THE DATED TIMELINE (28 rows, a documented list and not a census)")
    print(f"   rows: {len(tl)}, years {tl.year.min()}-{tl.year.max()}")
    print("   by category: " + ", ".join(f"{k} {v}" for k, v in tl.category.value_counts().sort_index().items()))
    for name, a, z in PERIODS:
        s = tl.loc[tl.year.between(a, z)]
        print(f"   {name} ({a}-{z}): {len(s)} rows, {s.year.nunique()} distinct years")
    first_wave = tl.loc[tl.category != "revival"]
    revival = tl.loc[tl.category == "revival"]
    last_record = int(tl.loc[tl.category.isin(["record", "chart"])].year.max())
    first_revival = int(revival.year.min())
    print(
        f"   last record or chart row of the first wave: {last_record}, first revival row: {first_revival}, gap {first_revival - last_record} years"
    )
    gap = tl.loc[tl.year.between(RAVE_DECADE[1] + 1, first_revival - 1)]
    print(f"   rows between {RAVE_DECADE[1] + 1} and {first_revival - 1}: {len(gap)} ({', '.join(gap.subject + ' ' + gap.year.astype(str))})")
    dated = tl.dropna(subset=["date"]).copy()
    dated = dated.loc[dated.date.str.len() == 10].assign(day=lambda d: pd.to_datetime(d.date))
    rave_on = dated.loc[dated.subject == "Rave On", "day"].iloc[0]
    film = dated.loc[dated.subject == "Paraíso (film)", "day"].min()
    print(f"   Rave On ({rave_on.date()}) to the film premiere ({film.date()}): {(film - rave_on).days / 365.25:.1f} years")
    print(f"   Rave On (1993) to the Paraíso label ({first_revival}): {first_revival - 1993} years")
    print(f"   Frágil (1982) to Lux Frágil (1998): {1998 - 1982} years, Kremlin (1988) to its closure (2011): {2011 - 1988} years")
    print(
        f"   first-wave rows: {len(first_wave)}, revival rows: {len(revival)}, of which about the film: {int((revival.subject == 'Paraíso (film)').sum())}"
    )
    out["timeline"] = [
        {"year": int(r.year), "date": None if pd.isna(r.date) else r.date, "subject": r.subject, "category": r.category} for r in tl.itertuples()
    ]
    print()


def section_figures(rf: pd.DataFrame, out: dict) -> None:
    print("5. REPORTED FIGURES, WITH THE BASIS OF EACH (none audited)")
    for r in rf.itertuples():
        year = "    " if pd.isna(r.year) else f"{int(r.year)}"
        print(f"   {year}  {r.subject}: {r.measure} = {int(r.value):,} {r.unit} [{r.basis}]")
    v = rf.set_index(["subject", "measure", "year"])["value"]
    b97 = v[("Boom Festival", "attendance", 1997)]
    b14 = v[("Boom Festival", "attendance", 2014)]
    print(f"   Boom Festival 1997 -> 2014: {int(b97):,} -> {int(b14):,}, x{b14 / b97:.1f}")
    sound = v[("Castelo de Santa Maria da Feira rave", "sound_power", 1994)]
    light = v[("Castelo de Santa Maria da Feira rave", "light_power", 1994)]
    print(f"   Santa Maria da Feira 1994: light power is {light / sound:.1f} times sound power")
    singles = v[("So Get Up", "singles_sold", 1994)]
    comps = v[("So Get Up", "compilation_units", 1994)]
    print(f"   So Get Up: compilation units claimed are {comps / singles:.0f} times the singles claimed")
    gross = v[("Paraíso (film)", "worldwide_gross", 2025)]
    print(f"   Paraíso film gross: ${int(gross):,} worldwide, earliest release 9 October 2025")
    out["reported"] = {f"{r.subject}|{r.measure}": int(r.value) for r in rf.itertuples()}
    print()


def section_catalogue(kc: pd.DataFrame, out: dict) -> None:
    print("6. KAOS RECORDS CATALOGUE MILESTONES (positions in a numbering scheme, not release counts)")
    for r in kc.itertuples():
        title = "" if pd.isna(r.release) else r.release
        print(f"   {r.year}  {r.catalogue_number:<8} {r.format:<11} {title}")
    seq = kc.loc[kc.catalogue_number.str.fullmatch(r"K\d+(CD)?")].copy()
    seq["n"] = seq.catalogue_number.str.extract(r"K(\d+)")[0].astype(int)
    seq = seq.sort_values("year")
    print("   K-sequence only (year-coded numbers excluded):")
    steps = []
    for a, z in zip(seq.itertuples(), seq.iloc[1:].itertuples(), strict=False):
        per_year = (z.n - a.n) / (z.year - a.year)
        steps.append(
            {"from": a.catalogue_number, "to": z.catalogue_number, "years": int(z.year - a.year), "numbers": int(z.n - a.n), "per_year": per_year}
        )
        print(
            f"   {a.catalogue_number} ({a.year}) -> {z.catalogue_number} ({z.year}): {z.n - a.n} number{'s' * (z.n - a.n != 1)} in {z.year - a.year} year{'s' * (z.year - a.year != 1)}, {per_year:.2f} a year (upper bound)"
        )
    k11 = seq.set_index("catalogue_number").loc["K11"]
    k51 = seq.set_index("catalogue_number").loc["K51"]
    k60 = seq.set_index("catalogue_number").loc["K60CD"]
    before = (k51.n - k11.n) / (k51.year - k11.year)
    after = (k60.n - k51.n) / (k60.year - k51.year)
    print(f"   K11 (1997) -> K51 (2000): {before:.1f} numbers a year, K51 (2000) -> K60CD (2004): {after:.2f} a year, ratio {before / after:.1f}")
    out["catalogue"] = steps
    print()


def main() -> None:
    out: dict = {}
    b = births()
    p, flags = age_groups()
    tl = pd.read_csv(DATA / "timeline.csv")
    rf = pd.read_csv(DATA / "reported_figures.csv")
    kc = pd.read_csv(DATA / "kaos_catalogue_milestones.csv")
    section_births(b, out)
    t = section_twenties(p, flags, out)
    section_profile(p, t, out)
    section_timeline(tl, out)
    section_figures(rf, out)
    section_catalogue(kc, out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
