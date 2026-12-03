"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned tables into data/
    python analysis.py > output.txt

Six sections: Detroit's census population (1950-2020), the Love Parade (1989-2010), Berlin's visitors
(1996-2025), the economics of Berlin's clubs (Club Culture Berlin 2019 and Clubkultur Berlin 2026), the
Movement festival set against Berlin, and the public acts that recognised or funded techno on each side.

Nothing here is a causal estimate. Berlin's visitor numbers are not attributed to techno, and the
comparisons between Detroit and Berlin set side by side figures of different kinds, years and methods: the
script prints the units with every number so that none is read as more than it is. Euro and dollar amounts
are never converted. Where the two are compared, one euro is counted as one dollar and the script says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

GERMANY = {"Germany", "Berlin"}


def load() -> dict[str, pd.DataFrame]:
    names = [
        "city_population",
        "love_parade_attendance",
        "berlin_tourism_1996_2025",
        "berlin_club_culture_studies",
        "movement_detroit_figures",
        "recognition_timeline",
    ]
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in names}


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def latest_census(pop: pd.Series, year: int) -> tuple[int, int]:
    """Detroit's population at the last census on or before `year`."""
    y = int(max(c for c in pop.index if c <= year))
    return y, int(pop[y])


def detroit(t: pd.DataFrame, out: dict) -> pd.Series:
    print("1. DETROIT: CENSUS POPULATION, CITY LIMITS")
    s = t.loc[t.city == "Detroit"].set_index("census_year")["population"]
    print("   " + ", ".join(f"{y} {v:,}" for y, v in s.items()))
    print(f"   1950-1990 {pct(s[1950], s[1990]):+.1f}%, 1990-2020 {pct(s[1990], s[2020]):+.1f}%, 1950-2020 {pct(s[1950], s[2020]):+.1f}%")
    print(f"   residents lost 1950-2020: {s[1950] - s[2020]:,}")
    out["detroit"] = {"years": [int(y) for y in s.index], "population": [int(v) for v in s.values]}
    print()
    return s


def love_parade(lp: pd.DataFrame, pop: pd.Series, out: dict) -> None:
    print("2. THE LOVE PARADE: ATTENDANCE AS LISTED (mostly organisers' figures, free entry, no gates)")
    held = lp.dropna(subset=["attendance_as_listed"]).copy()
    held["attendance_as_listed"] = held.attendance_as_listed.astype(int)
    berlin = held.loc[held.city == "Berlin"].set_index("year")["attendance_as_listed"]
    print("   Berlin: " + ", ".join(f"{y} {v:,}" for y, v in berlin.items()))
    first, peak_year = int(berlin.iloc[0]), int(berlin.idxmax())
    print(
        f"   {berlin.index[0]} -> {peak_year}: {first:,} -> {berlin.max():,} ({berlin.max() / first:,.0f} times in {peak_year - berlin.index[0]} years)"
    )
    print(f"   Berlin editions held: {len(berlin)}; listed attendance summed over them: {berlin.sum():,}")
    cancelled = lp.loc[lp.attendance_as_listed.isna(), ["year", "city"]]
    print("   cancelled: " + ", ".join(f"{r.year} ({r.city})" for r in cancelled.itertuples()))
    above = []
    for y, v in berlin.items():
        cy, cp = latest_census(pop, int(y))
        if v > cp:
            above.append((int(y), int(v), cy, cp))
    print("   Berlin editions with a listed crowd larger than Detroit's population at the latest census:")
    for y, v, cy, cp in above:
        print(f"     {y}: {v:,} against Detroit {cp:,} ({cy} census), {v / cp:.2f} times")
    cy, cp = latest_census(pop, 1999)
    print(f"   1999 record against Detroit's {cy} census: {berlin[1999] - cp:+,} people")
    ruhr = held.loc[held.city != "Berlin"]
    print("   after Berlin: " + ", ".join(f"{r.year} {r.city} {r.attendance_as_listed:,}" for r in ruhr.itertuples()))
    out["love_parade"] = {
        "years": [int(y) for y in lp.year],
        "city": list(lp.city),
        "attendance": [None if pd.isna(v) else int(v) for v in lp.attendance_as_listed],
        "detroit_latest_census": [latest_census(pop, int(y))[1] for y in lp.year],
    }
    print()


def visitors(b: pd.DataFrame, out: dict) -> None:
    print("3. BERLIN'S VISITORS: GUESTS AND OVERNIGHT STAYS IN ACCOMMODATION (Senate table, gaps as published)")
    b = b.set_index("year")
    for y, r in b.iterrows():
        print(
            f"   {y}: guests {r.guests:,}, overnight stays {r.overnight_stays:,}, {r.overnight_stays / r.guests:.2f} nights per guest, from abroad {r.foreign_guest_share_pct:.1f}%"
        )
    g = b.guests
    print(
        f"   guests 1996 -> 2019: {g[1996] / 1e6:.2f} -> {g[2019] / 1e6:.2f} million ({g[2019] / g[1996]:.2f} times, {pct(g[1996], g[2019]):+.1f}%)"
    )
    o = b.overnight_stays
    print(f"   overnight stays 1996 -> 2019: {o[1996] / 1e6:.2f} -> {o[2019] / 1e6:.2f} million ({o[2019] / o[1996]:.2f} times)")
    print(f"   2020 against 2019: guests {pct(g[2019], g[2020]):+.1f}%")
    print(f"   2025 against 2019: guests {pct(g[2019], g[2025]):+.1f}%, overnight stays {pct(o[2019], o[2025]):+.1f}%")
    print(
        f"   2024, the year of the heritage listing: {g[2024] / 1e6:.2f} million guests; 2025: {g[2025] / 1e6:.2f} million ({pct(g[2024], g[2025]):+.1f}%)"
    )
    out["berlin_guests"] = {"years": [int(y) for y in g.index], "guests": [int(v) for v in g.values]}
    print()


def club_economy(c: pd.DataFrame, b: pd.DataFrame, out: dict) -> dict[str, float]:
    print("4. THE CLUB ECONOMY: CLUB CULTURE BERLIN 2019 (reference year 2017) AND CLUBKULTUR BERLIN 2026")
    s19 = c.loc[c.study == "Club Culture Berlin 2019"].set_index("metric")["value"]
    tourists, base = s19["club_tourists"], s19["berlin_tourists_base"]
    stay, per_day, total = s19["average_stay"], s19["spending_per_day"], s19["club_tourist_spending"]
    print(f"   club tourists {tourists:.1f} million a year, {stay:.1f} days, EUR {per_day:.0f} a day")
    implied = tourists * stay * per_day / 1000
    print(f"   check: {tourists:.1f} million x {stay:.1f} days x EUR {per_day:.0f} = EUR {implied:.3f} billion (printed: {total:.2f})")
    senate_2017 = int(b.loc[b.year == 2017, "guests"].iloc[0])
    print(
        f"   share of all guests: {100 * tourists / base:.1f}% of the study's {base:.2f} million (printed {s19['club_tourist_share']:.0f}%); Senate 2017 guests {senate_2017:,}"
    )
    turnover = s19["organiser_turnover"]
    print(f"   club tourists' spending against clubs' own gross turnover (EUR {turnover:.0f} million): {1000 * total / turnover:.1f} times")
    print(
        f"   {s19['professional_actors']:.0f} clubs and organisers, {s19['employees']:,.0f} people, {s19['events']:,.0f} events a year ({s19['events'] / 365:.0f} a day)"
    )
    s26 = c.loc[c.study == "Clubkultur Berlin 2026"]
    for metric, g in s26.groupby("metric", sort=False):
        vals = ", ".join(f"{int(r.reference_year)} {r.value:.0f}%" for r in g.sort_values("reference_year").itertuples())
        print(f"   {metric}: {vals}")
    out["club"] = {"club_tourists_m": float(tourists), "spending_bn_eur": float(total), "turnover_m_eur": float(turnover)}
    print()
    return {"spending_bn_eur": float(total), "club_tourists_m": float(tourists)}


def movement(m: pd.DataFrame, club: dict[str, float], lp: pd.DataFrame, out: dict) -> None:
    print("5. DETROIT'S FESTIVAL: MOVEMENT (press reports and the organisers' estimate)")
    for r in m.itertuples():
        rng = f"{r.value_low:,.0f}" if pd.isna(r.value_high) else f"{r.value_low:,.0f}-{r.value_high:,.0f}"
        print(f"   {r.year} {r.metric}: {rng} {r.unit}")
    econ = float(m.loc[m.metric == "economic_activity", "value_low"].iloc[0])
    print(f"   Berlin club tourists' spending EUR {club['spending_bn_eur']:.2f} billion against Movement's USD {econ:.0f} million:")
    print(f"     at parity (one euro counted as one dollar) {1000 * club['spending_bn_eur'] / econ:.0f} times")
    weekend = float(m.loc[m.metric == "attendance_weekend", "value_low"].iloc[0])
    print(
        f"   Berlin's {club['club_tourists_m']:.1f} million club tourists a year against Movement's {weekend:,.0f} weekend attendances: {1e6 * club['club_tourists_m'] / weekend:.0f} times"
    )
    lp99 = float(lp.loc[lp.year == 1999, "attendance_as_listed"].iloc[0])
    print(f"   The 1999 Love Parade ({lp99:,.0f}) against Movement's {weekend:,.0f}: {lp99 / weekend:.1f} times")
    out["movement"] = {"economic_activity_musd": econ, "weekend_attendance": weekend}
    print()


def recognition(r: pd.DataFrame, out: dict) -> None:
    print("6. RECOGNITION: PUBLIC ACTS THAT RECOGNISED OR FUNDED TECHNO (author's documented list, not a census)")
    r = r.copy()
    r["side"] = r.place.map(lambda p: "Germany/Berlin" if p in GERMANY else "Detroit")
    for side, g in r.groupby("side", sort=False):
        print(f"   {side}: {len(g)} acts, {g.year.min()}-{g.year.max()}")
        for row in g.sort_values("date").itertuples():
            amount = "" if pd.isna(row.amount) else f", {row.currency} {row.amount:,.0f}"
            print(f"     {row.date} {row.category} [{row.binding_or_monetary}{amount}] {row.actor}")
        cats = g.category.value_counts()
        print("     by category: " + ", ".join(f"{k} {v}" for k, v in cats.items()))
        yes = int((g.binding_or_monetary == "yes").sum())
        print(f"     changed a tax rate by ruling or committed public money: {yes}; symbolic or non-binding: {len(g) - yes}")
        money = g.loc[g.category == "money", "amount"].sum()
        if money:
            print(
                f"     public money committed in the listed acts: EUR {money:,.0f} (of which the EUR 30 million programme was open to all private cultural businesses)"
            )
    out["recognition"] = [
        {
            "date": row.date,
            "year": int(row.year),
            "side": row.side,
            "category": row.category,
            "binding": row.binding_or_monetary == "yes",
            "amount": None if pd.isna(row.amount) else float(row.amount),
        }
        for row in r.itertuples()
    ]
    print()


def main() -> None:
    t = load()
    out: dict = {}
    pop = detroit(t["city_population"], out)
    love_parade(t["love_parade_attendance"], pop, out)
    visitors(t["berlin_tourism_1996_2025"], out)
    club = club_economy(t["berlin_club_culture_studies"], t["berlin_tourism_1996_2025"], out)
    movement(t["movement_detroit_figures"], club, t["love_parade_attendance"], out)
    recognition(t["recognition_timeline"], out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
