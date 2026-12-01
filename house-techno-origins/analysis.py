"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned tables into data/
    python analysis.py > output.txt

Four sections: the cities (Detroit and Chicago population, 1950-2020), the machines (Roland TR-808, TB-303,
TR-909 and the TB-303's price), who earns now (Forbes' top ten highest-paid DJs, 2012-2019) and who is voted
first (DJ Mag Top 100 number one, 1997-2026). No race or ethnicity is coded anywhere: the presence checks are
exact name matches against the reference list of founding-generation figures in data/founding_figures.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

# Records that made the machines famous, with release years from the sources cited in the article:
# Model 500 'No UFO's' (1985), Phuture 'Acid Tracks' (1987, the TB-303 record), Rhythim Is Rhythim
# 'Strings of Life' (1987), and the compilation 'Techno! The New Dance Sound of Detroit' (1988).
RECORDS = [
    ("Model 500, No UFO's", 1985),
    ("Phuture, Acid Tracks", 1987),
    ("Rhythim Is Rhythim, Strings of Life", 1987),
    ("Techno! The New Dance Sound of Detroit", 1988),
]
# Published Forbes totals used as checks on the transcribed rows (USD million).
PUBLISHED_TOTALS = {2014: 268.0, 2016: 270.5}
EUROPE = {"NLD", "GBR", "SWE", "FRA", "DEU", "BEL"}
NORTH_AMERICA = {"USA", "CAN"}


def load() -> dict[str, pd.DataFrame]:
    names = [
        "city_population",
        "roland_machines",
        "tb303_price_points",
        "forbes_top10_djs_2012_2019",
        "djmag_number_one_1997_2026",
        "founding_figures",
    ]
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in names}


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def cities(t: pd.DataFrame, out: dict) -> None:
    print("1. THE CITIES: CENSUS POPULATION, CITY LIMITS")
    res = {}
    for city, g in t.groupby("city", sort=False):
        s = g.set_index("census_year")["population"]
        print(f"   {city}: " + ", ".join(f"{y} {v:,}" for y, v in s.items()))
        print(f"   {city}: 1950-1980 {pct(s[1950], s[1980]):+.1f}%, 1950-1990 {pct(s[1950], s[1990]):+.1f}%, 1950-2020 {pct(s[1950], s[2020]):+.1f}%")
        print(f"   {city}: residents lost 1950-1980 {s[1950] - s[1980]:,}; 1950-2020 {s[1950] - s[2020]:,}")
        res[city] = {
            "years": [int(y) for y in s.index],
            "population": [int(v) for v in s.values],
            "index_1950": [round(100 * v / s[1950], 2) for v in s.values],
        }
    out["cities"] = res
    print()


def machines(m: pd.DataFrame, p: pd.DataFrame, out: dict) -> None:
    print("2. THE MACHINES")
    for _, r in m.iterrows():
        years = r.production_end - r.production_start + 1
        print(
            f"   {r.model}: {r.kind}, made {r.production_start}-{r.production_end} ({years} calendar years), list USD {r.list_price_usd:,}, about {r.units_made_approx:,} units"
        )
    print(f"   Units of the three machines combined: about {m.units_made_approx.sum():,}")
    last_end = int(m.production_end.max())
    for name, year in RECORDS:
        print(f"   {name}: {year} ({year - last_end:+d} years after the last of the three went out of production in {last_end})")
    tb = m.set_index("model").loc["TB-303"]
    acid = dict(RECORDS)["Phuture, Acid Tracks"]
    print(f"   Acid Tracks ({acid}) came {acid - tb.production_end} years after the TB-303 was discontinued ({tb.production_end})")
    lst = float(p.loc[p.period == "1981", "price"].iloc[0])
    used = float(p.loc[p.period == "mid-1980s", "price"].iloc[0])
    print(
        f"   TB-303 price: list USD {lst:.0f} (1981); second-hand in Chicago as little as USD {used:.0f} (mid-1980s), {pct(lst, used):.0f}% against list"
    )
    later = p.loc[p.period == "2014"].iloc[0]
    print(f"   TB-303 price: over {later.currency} {later.price:,.0f} second-hand in 2014")
    out["machines"] = {
        "rows": [
            {
                "model": r.model,
                "start": int(r.production_start),
                "end": int(r.production_end),
                "price": int(r.list_price_usd),
                "units": int(r.units_made_approx),
            }
            for _, r in m.iterrows()
        ],
        "records": [{"name": n, "year": y} for n, y in RECORDS],
    }
    print()


def forbes(f: pd.DataFrame, founders: set[str], out: dict) -> None:
    print("3. WHO EARNS: FORBES' TOP TEN HIGHEST-PAID DJs, 2012-2019 (USD million, pre-tax)")
    tot = f.groupby("list_year").earnings_usd_million.sum()
    for y, v in tot.items():
        check = f" (published total {PUBLISHED_TOTALS[y]})" if y in PUBLISHED_TOTALS else ""
        print(f"   {y}: top-ten total {v:.1f}{check}")
    grand = f.earnings_usd_million.sum()
    print(f"   2012-2019: {len(f)} top-ten places, {f.act.nunique()} different acts, combined USD {grand:,.1f} million")
    print(f"   Top-ten total 2012 -> 2017: {tot[2012]:.1f} -> {tot[2017]:.1f} ({tot[2017] / tot[2012]:.2f} times)")
    by_c = f.groupby("country_iso3").earnings_usd_million.sum().sort_values(ascending=False)
    for c, v in by_c.items():
        places = int((f.country_iso3 == c).sum())
        print(f"   {c}: USD {v:,.1f} million ({100 * v / grand:.1f}%), {places} place{'s' if places != 1 else ''}")
    eu = f.loc[f.country_iso3.isin(EUROPE), "earnings_usd_million"].sum()
    na = f.loc[f.country_iso3.isin(NORTH_AMERICA), "earnings_usd_million"].sum()
    print(f"   Europe {100 * eu / grand:.1f}%, North America {100 * na / grand:.1f}%")
    top = f.groupby("act").earnings_usd_million.sum().sort_values(ascending=False).head(3)
    for a, v in top.items():
        print(f"   largest cumulative: {a} USD {v:.1f} million")
    print(f"   these three together: USD {top.sum():.1f} million ({100 * top.sum() / grand:.1f}% of the total)")
    present = sorted(set(f.act) & founders)
    print(f"   Founding-generation figures among the {f.act.nunique()} acts: {len(present)}")
    share = f.pivot_table(index="list_year", columns="country_iso3", values="earnings_usd_million", aggfunc="sum", fill_value=0.0)
    out["forbes"] = {
        "years": [int(y) for y in share.index],
        "by_country": {c: [float(v) for v in share[c]] for c in share.columns},
        "totals": [float(v) for v in tot.values],
        "top3_share": float(top.sum() / grand),
    }
    print()


def djmag(d: pd.DataFrame, founders: set[str], out: dict) -> None:
    print("4. WHO IS VOTED FIRST: DJ MAG TOP 100 NUMBER ONE, 1997-2026")
    print(f"   {len(d)} polls, {d.number_one.nunique()} different number ones")
    for c, n in d.country_iso3.value_counts().items():
        print(f"   {c}: {n} polls")
    print(f"   Polls won by an American DJ: {int((d.country_iso3 == 'USA').sum())}")
    for a, n in d.number_one.value_counts().head(4).items():
        print(f"   most wins: {a} {n}")
    present = sorted(set(d.number_one) & founders)
    print(f"   Founding-generation figures among the number ones: {len(present)}")
    out["djmag"] = {"years": [int(y) for y in d.poll_year], "names": list(d.number_one), "countries": list(d.country_iso3)}
    print()


def main() -> None:
    t = load()
    founders = set(t["founding_figures"].name)
    print(f"Reference list: {len(founders)} founding-generation figures ({', '.join(sorted(t['founding_figures'].city.unique()))})")
    print()
    out: dict = {}
    cities(t["city_population"], out)
    machines(t["roland_machines"], t["tb303_price_points"], out)
    forbes(t["forbes_top10_djs_2012_2019"], founders, out)
    djmag(t["djmag_number_one_1997_2026"], founders, out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
