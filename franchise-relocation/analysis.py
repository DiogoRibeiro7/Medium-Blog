"""Every number in the article, printed in the order the article uses them.

    python fetch.py && python analysis.py > output.txt

Writes results/results.json for figures.py.
"""

from __future__ import annotations

import json
import pathlib

import panel as P

ERAS = [(1950, 1969), (1970, 1999), (2000, 2025)]


def main() -> None:
    relo = P.relocations()
    out: dict = {}

    print("1. The two leagues compared")
    us_relo = sum(P.relocation_count(lg) for lg in P.US_LEAGUES)
    us_fs = sum(P.franchise_seasons(lg) for lg in P.US_LEAGUES)
    eu_fs = sum(P.franchise_seasons(lg) for lg in P.EU_LEAGUES)
    eu_top = P.top_flight_eu_relocations()
    print(f"  US major leagues (NFL, NBA, MLB, NHL, MLS), 1950-2025: {us_relo} metropolitan relocations in {us_fs:,} franchise-seasons")
    print(f"    = {1000 * us_relo / us_fs:.2f} per 1,000 franchise-seasons; one relocation every {us_fs / us_relo:.0f} franchise-seasons")
    print(f"  European top divisions (big five + Portugal), 1950-2025: {eu_top} top-flight relocations in {eu_fs:,} club-seasons")
    print("    the one professional city move in this window (Wimbledon to Milton Keynes, 2003) happened in the second tier")
    out["totals"] = {"us_relocations": us_relo, "us_franchise_seasons": us_fs, "eu_club_seasons": eu_fs, "eu_top_flight_relocations": eu_top}

    print("\n2. Relocation rate by league")
    out["by_league"] = []
    for lg in P.US_LEAGUES:
        rc, fs = P.relocation_count(lg), P.franchise_seasons(lg)
        rate = 1000 * rc / fs
        print(f"  {lg:4s}: {rc:2d} relocations, {fs:,} franchise-seasons, {rate:5.2f} per 1,000, one every {fs / rc:.0f}")
        out["by_league"].append({"league": lg, "kind": "US", "relocations": rc, "seasons": fs, "rate": rate})
    for lg in P.EU_LEAGUES:
        rc, fs = P.relocation_count(lg), P.franchise_seasons(lg)
        top = 0 if lg == "ENG football" else rc  # the English row is a second-tier move
        print(f"  {P.EU_NAME[lg]:8s}: {top} top-flight relocations, {fs:,} club-seasons, {1000 * top / fs:.2f} per 1,000")
        out["by_league"].append({"league": P.EU_NAME[lg], "kind": "EU", "relocations": top, "seasons": fs, "rate": 1000 * top / fs})

    print("\n3. US relocations never stopped")
    out["by_era"] = []
    for lo, hi in ERAS:
        c = sum(1 for r in relo if r["country"] in ("USA", "CAN") and lo <= r["year"] <= hi)
        print(f"  {lo}-{hi}: {c} US/Canada relocations")
        out["by_era"].append({"from": lo, "to": hi, "count": c})
    recent = sorted((r for r in relo if r["country"] in ("USA", "CAN") and r["year"] >= 2008), key=lambda r: r["year"])
    print("  Since 2008: " + "; ".join(f"{r['from_metro']} to {r['to_metro']} ({r['league']}, {r['year']})" for r in recent))
    out["relocations"] = [
        {"league": r["league"], "year": r["year"], "from": r["from_metro"], "to": r["to_metro"], "country": r["country"], "note": r["official_note"]}
        for r in relo
    ]

    print("\n4. Where the moves went: cities that lost and gained")
    la = sum(1 for r in relo if "Los Angeles" in r["to_metro"])
    left_la = sum(1 for r in relo if r["from_metro"].startswith("Los Angeles"))
    print(f"  Los Angeles was a relocation destination {la} times and an origin {left_la} times")
    multi = {}
    for r in relo:
        if r["country"] in ("USA", "CAN"):
            multi[r["from_metro"]] = multi.get(r["from_metro"], 0) + 1
    repeat = sorted(((c, n) for c, n in multi.items() if n >= 2), key=lambda x: -x[1])
    print("  Cities that lost a top-tier team more than once: " + ", ".join(f"{c} ({n})" for c, n in repeat))

    print("\n5. The guardrails against relocation (score 0-6)")
    out["guardrails"] = []
    for lg in P.US_LEAGUES:
        g = P.guardrail_row(lg)
        have = [k for k in P.GUARDRAILS if g[k] == "1"]
        print(f"  {lg:4s}: {P.guardrail_index(lg)}/6  ({', '.join(have) if have else 'none'})")
        out["guardrails"].append({"entity": lg, "kind": "US", "index": P.guardrail_index(lg), **{k: int(g[k]) for k in P.GUARDRAILS}})
    for c in ["England", "Spain", "Italy", "Germany", "France", "Portugal"]:
        g = P.guardrail_row(c)
        have = [k for k in P.GUARDRAILS if g[k] == "1"]
        print(f"  {c:8s}: {P.guardrail_index(c)}/6  ({', '.join(have)})")
        out["guardrails"].append({"entity": c, "kind": "EU", "index": P.guardrail_index(c), **{k: int(g[k]) for k in P.GUARDRAILS}})

    print("\n6. The erosion model: when does relocation pay?")
    fan_equity = 0.40
    g_star = fan_equity  # premium = 1
    print(f"  Parameters (illustrative, in units of a closed-league franchise premium): fan-equity loss = {fan_equity:.2f}")
    print(f"  Relocation pays when the guaranteed-top-flight share g exceeds g* = {g_star:.2f}")
    configs = [
        ("US major league (closed, guaranteed tier, no member veto)", 1.00, False),
        ("European club today, open pyramid, member or 50+1 veto", 0.30, True),
        ("European club, open pyramid, veto removed by a private buyout", 0.30, False),
        ("European club in a closed Super League, no veto", 1.00, False),
    ]
    out["erosion"] = {"fan_equity": fan_equity, "g_star": g_star, "configs": []}
    for label, g, veto in configs:
        s = P.erosion_surplus(g, veto, fan_equity=fan_equity)
        verdict = "relocation impossible (veto)" if s == float("-inf") else ("relocation pays" if s > 0 else "relocation does not pay")
        shown = "-inf" if s == float("-inf") else f"{s:+.2f}"
        print(f"    {label}: g={g:.2f}, surplus {shown} -> {verdict}")
        out["erosion"]["configs"].append({"label": label, "g": g, "veto": veto, "surplus": None if s == float("-inf") else s, "verdict": verdict})

    print("\n7. The erosion attempts, and which guardrail each one targets")
    print(
        "  European Super League (April 2021): 12 clubs, a closed league with 15 permanent members immune to relegation; collapsed in ~48 hours after fan protests. Target: promotion/relegation + open membership (sets g to 1)."
    )
    print(
        "  La Liga regular-season game in Miami (Barcelona-Villarreal, planned Dec 2025): would have been the first European league fixture abroad; cancelled Oct 2025 after player, fan and club opposition. Target: the home-and-away territorial principle."
    )
    print(
        "  Private-equity and fund ownership (see the companion panel european-football-club-control-2026-27): buys out the member veto club by club. Target: fan/member ownership."
    )

    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
