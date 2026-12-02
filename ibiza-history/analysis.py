"""Print every number used in the article and write results/results.json for the figures.

    python fetch.py                  # once: downloads the pinned tables into data/
    python analysis.py > output.txt

Seven sections: the island's population (1900-2025), tourist lodgings and beds in Ibiza and Formentera
(1960-2000), concentration of hotel beds and the place of Fiesta, the Matutes group (1970-2000), airport
passengers (2000-2025, and by month in 2025), tourism and human pressure in 2023-2024, club ticketing
(2019-2025) in current and constant euros, and the dated timeline of venues, owners and public measures.

Nothing here is a causal estimate. The script prints the series type with every population figure, because
the sources change from implied census counts to register counts to INE's annual census, and growth between
rows of different types mixes a population change with a measurement change. Population before 1978 and all
tourist beds are implied by the sources' own arithmetic, and the script says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

TABLES = [
    "ibiza_town_share_1900_1978",
    "island_population",
    "airport_passengers_2000_2025",
    "airport_monthly_2025",
    "lodging_structure_1960_2000",
    "hotel_top5_companies_1970_2000",
    "hotel_concentration_indices_1970_2000",
    "club_ticketing_ims",
    "tourism_pressure_indicators",
    "timeline",
]
TYPES = ["inns_and_guest_houses", "apartments", "hotels"]


def load() -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in TABLES}


def spain_hicp() -> pd.Series:
    """Annual average all-items HICP for Spain, 2015 = 100, from the pinned Eurostat response."""
    d = json.loads((DATA / "prc_hicp_aind.json").read_text())
    dims, size = d["id"], d["size"]
    index = {k: d["dimension"][k]["category"]["index"] for k in dims}

    def pos(sel: dict[str, str]) -> int:
        p = 0
        for k, s in zip(dims, size, strict=True):
            p = p * s + index[k][sel[k]]
        return p

    out = {}
    for year in index["time"]:
        v = d["value"].get(str(pos({"freq": "A", "unit": "INX_A_AVG", "coicop": "CP00", "geo": "ES", "time": year})))
        if v is not None:
            out[int(year)] = float(v)
    return pd.Series(out).sort_index()


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def cagr(a: float, b: float, years: int) -> float:
    return 100.0 * ((b / a) ** (1 / years) - 1)


def population(t: dict[str, pd.DataFrame], out: dict) -> pd.Series:
    print("1. THE ISLAND'S POPULATION, 1900-2025")
    s = t["ibiza_town_share_1900_1978"].set_index("year")
    implied = (s.ibiza_town_population / (s.share_of_island_pct / 100)).round()
    # Bounds from the two-decimal rounding of the printed share.
    lo = s.ibiza_town_population / ((s.share_of_island_pct + 0.005) / 100)
    hi = s.ibiza_town_population / ((s.share_of_island_pct - 0.005) / 100)
    print("   Implied island population = Ibiza town / town's share (Valles table, 1979 guide):")
    for y in s.index:
        print(
            f"   {y}  {int(implied[y]):>7,}   (town {s.ibiza_town_population[y]:,}, {s.share_of_island_pct[y]:.2f}%, rounding range {lo[y]:,.0f}-{hi[y]:,.0f})"
        )
    p = t["island_population"]
    print("   Dated points from official sources:")
    for _, r in p.iterrows():
        print(f"   {r.year}  {r.population:>7,}   {r.series_type:<18} {r.reference}")
    est78 = int(p.loc[p.series_type == "estimate", "population"].iloc[0])
    print(f"   check: implied 1978 {int(implied[1978]):,} against the guide's own estimate {est78:,}")
    padron23 = int(p.loc[(p.year == 2023) & (p.series_type == "padron"), "population"].iloc[0])
    ine23 = int(p.loc[(p.year == 2023) & (p.series_type == "ine_annual_census"), "population"].iloc[0])
    print(f"   1 January 2023: register {padron23:,} against INE {ine23:,}, a gap of {ine23 - padron23:,} people from the product alone")

    ine = p.loc[p.series_type == "ine_annual_census"].set_index("year")["population"]
    census = p.loc[p.series_type == "census_de_derecho"].set_index("year")["population"]
    p1900, p1950, p1960, p1970 = (int(implied[y]) for y in (1900, 1950, 1960, 1970))
    p2025 = int(ine[2025])
    print(f"   1900-1960: {p1900:,} -> {p1960:,}, x{p1960 / p1900:.2f}, {cagr(p1900, p1960, 60):.2f}% a year")
    falls = [
        f"{a}-{b} {pct(implied[a], implied[b]):+.1f}%" for a, b in zip(implied.index[:-1], implied.index[1:], strict=True) if implied[b] < implied[a]
    ]
    print(f"   falls between consecutive points: {', '.join(falls)}")
    print(f"   1950-1960: {p1950:,} -> {p1960:,}, {pct(p1950, p1960):+.1f}%")
    print(f"   1960-1970: {p1960:,} -> {p1970:,}, {pct(p1960, p1970):+.1f}%")
    print(f"   1960-2025: x{p2025 / p1960:.2f}, {cagr(p1960, p2025, 65):.2f}% a year (implied census count to INE annual census)")
    print(f"   1981-2001 (two censuses): {census[1981]:,} -> {census[2001]:,}, {pct(census[1981], census[2001]):+.1f}%")
    print(f"   2001-2025 (census to INE): {census[2001]:,} -> {p2025:,}, {pct(census[2001], p2025):+.1f}%")
    print(f"   2023-2025 (INE, same product): {pct(ine[2023], ine[2025]):+.2f}% in two years, {pct(ine[2024], ine[2025]):+.2f}% in 2024")
    out["_implied"] = {int(y): int(v) for y, v in implied.items()}
    out["population"] = {
        "implied_years": [int(y) for y in implied.index],
        "implied": [int(v) for v in implied.values],
        "points": [
            {"year": int(r.year), "population": int(r.population), "type": r.series_type} for _, r in p.iterrows() if r.series_type != "estimate"
        ],
    }
    print()
    return ine


def lodgings(t: dict[str, pd.DataFrame], implied: dict[int, int], out: dict) -> pd.DataFrame:
    print("2. TOURIST LODGINGS AND BEDS, IBIZA AND FORMENTERA, 1960-2000 (Cirer Costa 2010, Table 1)")
    lt = t["lodging_structure_1960_2000"].copy()
    lt["beds"] = lt.lodgings * lt.average_beds
    beds = lt.pivot(index="year", columns="lodging_type", values="beds").fillna(0).astype(int)
    lodg = lt.pivot(index="year", columns="lodging_type", values="lodgings").fillna(0).astype(int)
    total_printed = lt.loc[lt.lodging_type == "total"].set_index("year")
    beds["sum"] = beds[TYPES].sum(axis=1)
    print("   year  lodgings  beds (inns, apartments, hotels)        total  avg implied / printed")
    for y in beds.index:
        n = int(lodg.loc[y, TYPES].sum())
        avg = beds.loc[y, "sum"] / n
        print(
            f"   {y}  {n:>5} ({lodg.loc[y, 'total']:>3})  {beds.loc[y, 'inns_and_guest_houses']:>6,} {beds.loc[y, 'apartments']:>7,} {beds.loc[y, 'hotels']:>7,}"
            f"   {beds.loc[y, 'sum']:>7,}   {avg:6.1f} / {total_printed.average_beds[y]}"
        )
    b = beds["sum"]
    print(f"   1960-1970: {b[1960]:,} -> {b[1970]:,} beds, x{b[1970] / b[1960]:.0f}")
    print(f"   1965-1970: {b[1965]:,} -> {b[1970]:,} beds, x{b[1970] / b[1965]:.1f}")
    print(f"   1970-2000: {b[1970]:,} -> {b[2000]:,} beds, x{b[2000] / b[1970]:.2f}, {cagr(b[1970], b[2000], 30):.1f}% a year")
    print(
        f"   1980-1990: {b[1980]:,} -> {b[1990]:,} beds, {pct(b[1980], b[1990]):+.0f}%, apartments {beds.loc[1980, 'apartments']:,} -> {beds.loc[1990, 'apartments']:,}"
    )
    added = b[1990] - b[1980]
    apt_added = beds.loc[1990, "apartments"] - beds.loc[1980, "apartments"]
    print(f"   1980-1990: {added:,} beds added, {apt_added:,} of them in apartments ({100 * apt_added / added:.0f}%)")
    print(f"   1990-2000: {pct(b[1990], b[2000]):+.1f}%")
    for y in (1960, 1970):
        print(
            f"   {y}: {b[y]:,} beds in Ibiza and Formentera against {implied[y]:,} residents of Ibiza: one bed per {implied[y] / b[y]:.1f} residents, {b[y] / implied[y]:.2f} beds per resident"
        )
    hotel_avg = lt.loc[lt.lodging_type == "hotels"].set_index("year")["average_beds"]
    for y in (1970, 1980, 1990, 2000):
        print(f"   hotel share of beds {y}: {100 * beds.loc[y, 'hotels'] / b[y]:.0f}%, {lodg.loc[y, 'hotels']} hotels averaging {hotel_avg[y]} beds")
    print(
        f"   hotels: {lodg.loc[1960, 'hotels']} in 1960, {lodg.loc[1965, 'hotels']} in 1965, {lodg.loc[1970, 'hotels']} in 1970, {lodg.loc[2000, 'hotels']} in 2000"
    )
    out["beds"] = {"years": [int(y) for y in beds.index], **{k: [int(v) for v in beds[k]] for k in TYPES}}
    print()
    return beds


def concentration(t: dict[str, pd.DataFrame], beds: pd.DataFrame, out: dict) -> None:
    print("3. WHO OWNED THE HOTEL BEDS, 1970-2000 (Cirer Costa 2010, Tables 2 and 3)")
    top = t["hotel_top5_companies_1970_2000"]
    ix = t["hotel_concentration_indices_1970_2000"].set_index("year")
    fiesta = top.loc[top.company == "Fiesta"].set_index("year")["share_pct"]
    print("   year  Fiesta  2nd     C5 sum/printed  sum of squares  HHI hotels / all   implied Fiesta beds   equivalent hotel firms 1/HHI")
    for y in ix.index:
        g = top.loc[top.year == y].sort_values("rank")
        ssq = float(((g.share_pct / 100) ** 2).sum())
        second = g.iloc[1]
        fb = fiesta[y] / 100 * beds.loc[y, "hotels"]
        print(
            f"   {y}  {fiesta[y]:>4}%   {second.company} {second.share_pct}%   {g.share_pct.sum():>3} / {ix.c5_printed_pct[y]:>2}"
            f"          {ssq:.4f}        {ix.hhi_hotels[y]:.3f} / {ix.hhi_all_lodgings[y]:.3f}        {fb:>7,.0f}              {1 / ix.hhi_hotels[y]:.1f} ({ix.equivalent_firms_hotels[y]})"
        )
    print("   The squared shares exceed the all-lodgings HHI every year and stay below the hotel HHI: the shares are of hotel beds.")
    rep = (ix.representative_size_hotels_beds * ix.equivalent_firms_hotels).astype(int)
    print(
        "   check, hotel beds = representative size x equivalent firms: "
        + ", ".join(f"{y} {rep[y]:,} vs {beds.loc[y, 'hotels']:,}" for y in ix.index)
    )
    ratio = [f"{y} {fiesta[y] / top.loc[(top.year == y) & (top['rank'] == 2), 'share_pct'].iloc[0]:.2f}" for y in ix.index]
    print(f"   Fiesta's share over the second firm's: {', '.join(ratio)}")
    print(
        f"   Fiesta ranks first in {int((top.loc[top['rank'] == 1, 'company'] == 'Fiesta').sum())} of {ix.shape[0]} years, share {fiesta.min()}-{fiesta.max()}%"
    )
    print(f"   C5 printed: {ix.c5_printed_pct[1970]}% (1970) -> {ix.c5_printed_pct[2000]}% (2000)")
    out["concentration"] = {
        "years": [int(y) for y in ix.index],
        "fiesta": [int(v) for v in fiesta.values],
        "c5": [int(v) for v in ix.c5_printed_pct.values],
        "fiesta_beds": [round(float(fiesta[y] / 100 * beds.loc[y, "hotels"])) for y in ix.index],
    }
    print()


def airport(t: dict[str, pd.DataFrame], ine: pd.Series, out: dict) -> pd.Series:
    print("4. IBIZA AIRPORT, PASSENGERS 2000-2025 (Aena)")
    a = t["airport_passengers_2000_2025"].set_index("year")
    pax, mov = a.passengers, a.aircraft_movements
    print("   " + ", ".join(f"{y} {v / 1e6:.2f}m" for y, v in pax.items()))
    print(f"   2000-2009: {pct(pax[2000], pax[2009]):+.1f}% in nine years (flat)")
    print(f"   2009-2019: {pct(pax[2009], pax[2019]):+.1f}%, {cagr(pax[2009], pax[2019], 10):.1f}% a year")
    print(f"   2015-2016: {pct(pax[2015], pax[2016]):+.1f}%, the largest rise before the pandemic")
    jumps = pax.pct_change().mul(100).loc[2001:2019]
    print(f"   largest pre-pandemic rise: {int(jumps.idxmax())} {jumps.max():+.1f}%")
    print(
        f"   2020: {pct(pax[2019], pax[2020]):+.1f}% on 2019; 2021: {100 * pax[2021] / pax[2019]:.1f}% of 2019; 2022: {pax[2022]:,}, {pct(pax[2019], pax[2022]):+.3f}% on 2019"
    )
    print(
        f"   2025: {pax[2025]:,}, {pct(pax[2024], pax[2025]):+.2f}% on 2024, {pct(pax[2019], pax[2025]):+.1f}% on 2019, x{pax[2025] / pax[2000]:.2f} on 2000"
    )
    print(f"   2023-2025: {pct(pax[2023], pax[2025]):+.2f}% in two years")
    print(
        f"   passengers per aircraft movement: 2000 {pax[2000] / mov[2000]:.0f}, 2019 {pax[2019] / mov[2019]:.0f}, 2025 {pax[2025] / mov[2025]:.0f}"
    )
    print(f"   passengers per resident, 2025: {pax[2025] / ine[2025]:.1f} (INE resident population 1 January 2025)")
    m = t["airport_monthly_2025"].set_index("period_start")
    assert int(m.passengers.sum()) == int(pax[2025])
    per_month = m.passengers / m.months
    summer = int(m.loc[["2025-06", "2025-07", "2025-08", "2025-09"], "passengers"].sum())
    print("   2025 by month: " + ", ".join(f"{k} {v:,}" for k, v in m.passengers.items()) + " (2025-01 is January-May combined)")
    print(f"   June-September: {summer:,}, {100 * summer / pax[2025]:.1f}% of the year in four months")
    print(
        f"   August {m.passengers['2025-08']:,} against December {m.passengers['2025-12']:,}: x{m.passengers['2025-08'] / m.passengers['2025-12']:.1f}"
    )
    print(f"   August against the January-May monthly average ({per_month['2025-01']:,.0f}): x{m.passengers['2025-08'] / per_month['2025-01']:.1f}")
    print(
        f"   November-December: {int(m.loc[['2025-11', '2025-12'], 'passengers'].sum()):,}, {100 * m.loc[['2025-11', '2025-12'], 'passengers'].sum() / pax[2025]:.1f}% of the year"
    )
    out["airport"] = {"years": [int(y) for y in pax.index], "passengers": [int(v) for v in pax.values]}
    print()
    return pax


def tourism(t: dict[str, pd.DataFrame], ine: pd.Series, out: dict) -> pd.DataFrame:
    print("5. TOURISM AND HUMAN PRESSURE, 2023-2024")
    tp = t["tourism_pressure_indicators"]
    v = tp.set_index(["year", "area", "indicator"])["value"]
    tourists = v[(2024, "Eivissa-Formentera", "tourists")]
    nights = v[(2024, "Eivissa-Formentera", "overnight_stays")]
    spend = v[(2024, "Eivissa-Formentera", "tourist_spending")]
    uk = v[(2024, "Eivissa-Formentera", "tourists_from_uk")]
    print(
        f"   2024, Eivissa-Formentera (provisional): {tourists:,.0f} tourists, {nights:,.0f} nights, {nights / tourists:.1f} nights each, EUR {spend:,.1f} million"
    )
    print(
        f"   spending per tourist EUR {spend * 1e6 / tourists:,.0f}, per night EUR {spend * 1e6 / nights:,.0f}; UK tourists {uk:,.0f} ({100 * uk / tourists:.1f}%)"
    )
    tpr = tp.loc[tp.indicator == "tourist_pressure"].set_index("year")["value"]
    print(
        f"   tourist pressure, Ibiza: {tpr[2023]:,.0f} visitors per 100 residents (2023), {tpr[2024]:,.0f} (2024), {pct(tpr[2023], tpr[2024]):+.1f}%"
    )
    peak = tp.loc[tp.indicator == "peak_human_pressure"].set_index("year")["value"]
    for y in (2023, 2024):
        print(f"   busiest day {y}: {peak[y]:,.0f} people on the island, {peak[y] / ine[y]:.2f} per resident on 1 January (INE {ine[y]:,})")
    print(f"   record busiest day (series from 2016): {peak[2017]:,.0f} in 2017; 2024 is {pct(peak[2017], peak[2024]):+.1f}% below it")
    out["tourism"] = {"tourists_2024": int(tourists), "spending_2024_eur_m": float(spend)}
    print()
    return tp


def tickets(t: dict[str, pd.DataFrame], hicp: pd.Series, spend_2024: float, tourists_2024: float, out: dict) -> None:
    print("6. CLUB TICKETING, 2019-2025 (IMS Business Reports, tickets only)")
    c = t["club_ticketing_ims"].set_index("year")
    rev = c.ticket_revenue_eur_m
    real = rev * hicp[2025] / hicp.loc[rev.index]
    print(
        f"   Spain HICP (2015 = 100): 2019 {hicp[2019]}, 2022 {hicp[2022]}, 2023 {hicp[2023]}, 2024 {hicp[2024]}, 2025 {hicp[2025]}; 2019-2025 {pct(hicp[2019], hicp[2025]):+.1f}%"
    )
    for y in rev.index:
        e = c.events_per_venue[y]
        print(f"   {y}  EUR {rev[y]:>4.0f}m nominal  EUR {real[y]:6.1f}m in 2025 euros   events per venue {'' if pd.isna(e) else int(e)}")
    print(f"   2019-2025: nominal x{rev[2025] / rev[2019]:.2f} ({pct(rev[2019], rev[2025]):+.0f}%), real {pct(real[2019], real[2025]):+.1f}%")
    print(f"   2023-2025: nominal {pct(rev[2023], rev[2025]):+.1f}%, real {pct(real[2023], real[2025]):+.1f}%")
    e = c.events_per_venue
    print(
        f"   events per venue: 2019 {int(e[2019])}, 2023 {int(e[2023])}, 2024 {int(e[2024])}, 2025 {int(e[2025])}; 2023-2025 {pct(e[2023], e[2025]):+.1f}%, 2019-2025 {pct(e[2019], e[2025]):+.1f}%"
    )
    rpe = real / e
    print(
        f"   real revenue per unit of events-per-venue (constant venue count assumed): 2019 {rpe[2019]:.3f}, 2025 {rpe[2025]:.3f}, {pct(rpe[2019], rpe[2025]):+.0f}%"
    )
    p22, p23 = c.avg_ticket_price_eur[2022], c.avg_ticket_price_eur[2023]
    print(f"   average ticket: EUR {p22:.0f} (2022) -> EUR {p23:.0f} (2023), {pct(p22, p23):+.1f}%, HICP {pct(hicp[2022], hicp[2023]):+.1f}%")
    print(
        f"   revenue / tickets: 2019 EUR {rev[2019] / c.tickets_m[2019]:.1f}, 2022 EUR {rev[2022] / c.tickets_m[2022]:.1f} (printed average for 2022: EUR {p22:.0f}, inconsistent)"
    )
    print(
        f"   2022 tickets x printed average price: {c.tickets_m[2022]:.1f}m x EUR {p22:.0f} = EUR {c.tickets_m[2022] * p22:.0f}m against EUR {rev[2022]:.0f}m printed"
    )
    print(
        f"   2024 tickets as a share of 2024 tourist spending in Eivissa-Formentera: {100 * rev[2024] / spend_2024:.1f}% (tickets only, a lower bound for clubs)"
    )
    print(f"   2024 ticket revenue per tourist: EUR {rev[2024] * 1e6 / tourists_2024:.0f}")
    out["tickets"] = {
        "years": [int(y) for y in rev.index],
        "nominal": [float(v) for v in rev.values],
        "real_2025": [round(float(v), 1) for v in real.values],
        "events_years": [int(y) for y in e.dropna().index],
        "events": [int(v) for v in e.dropna().values],
    }
    print()


def timeline(t: dict[str, pd.DataFrame], out: dict) -> None:
    print("7. TIMELINE OF VENUES, OWNERS AND PUBLIC MEASURES, 1966-2025")
    tl = t["timeline"]
    print(f"   {len(tl)} dated events: " + ", ".join(f"{k} {v}" for k, v in tl.event.value_counts().sort_index().items()))
    decade = (tl.year // 10 * 10).value_counts().sort_index()
    print("   by decade: " + ", ".join(f"{d}s {n}" for d, n in decade.items()))
    for _, r in tl.iterrows():
        owner = "" if pd.isna(r.owner_or_operator) else f"  [{r.owner_or_operator}]"
        print(f"   {r.year}  {r.subject}: {r.event}{owner}")
    matutes = tl.loc[tl.owner_or_operator.fillna("").str.contains("Matutes|Ushuaia Entertainment")]
    print(f"   events with a Matutes-linked owner or operator: {', '.join(f'{r.year} {r.subject}' for _, r in matutes.iterrows())}")
    space_closed = int(tl.loc[(tl.subject == "Space") & (tl.event == "closed"), "year"].iloc[0])
    hi_opened = int(tl.loc[tl.subject == "Hi Ibiza", "year"].iloc[0])
    priv_closed = int(tl.loc[(tl.subject == "Privilege") & (tl.event == "closed"), "year"].iloc[0])
    unvrs = int(tl.loc[tl.subject == "[UNVRS]", "year"].iloc[0])
    print(
        f"   Space closed {space_closed}, reopened as Hi Ibiza {hi_opened}; Privilege's last season {priv_closed}, reopened as [UNVRS] {unvrs} ({unvrs - priv_closed - 1} summers dark)"
    )
    print()


def main() -> None:
    t = load()
    hicp = spain_hicp()
    out: dict = {}
    ine = population(t, out)
    beds = lodgings(t, out.pop("_implied"), out)
    concentration(t, beds, out)
    airport(t, ine, out)
    tp = tourism(t, ine, out)
    v = tp.set_index(["year", "indicator"])["value"]
    tickets(t, hicp, float(v[(2024, "tourist_spending")]), float(v[(2024, "tourists")]), out)
    timeline(t, out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
