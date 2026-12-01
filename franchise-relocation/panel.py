"""Load the relocation panel and compute the quantities the article uses.

Three inputs (pinned in the data registry):
  relocations.csv   one row per metropolitan relocation of a top-tier franchise, 1950 on
  league_sizes.csv  step segments of team counts per league, to size the exposure (franchise-seasons)
  guardrails.csv    structural features that work against relocation, scored 0/1

The only arithmetic is counting events, summing franchise-seasons from the size segments, dividing the two,
summing the guardrail scores, and evaluating a transparent stylized relocation-surplus model (see ``erosion``).
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

US_LEAGUES = ["NFL", "NBA", "MLB", "NHL", "MLS"]
EU_LEAGUES = ["ENG football", "ESP football", "ITA football", "GER football", "FRA football", "POR football"]
EU_NAME = {
    "ENG football": "England", "ESP football": "Spain", "ITA football": "Italy",
    "GER football": "Germany", "FRA football": "France", "POR football": "Portugal",
}  # fmt: skip
WINDOW = (1950, 2025)
GUARDRAILS = [
    "promotion_relegation",
    "no_territorial_monopoly",
    "no_closed_membership",
    "local_licensing",
    "fan_member_ownership",
    "identity_tied_to_place",
]


def _read(name: str) -> list[dict]:
    with open(DATA / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def relocations() -> list[dict]:
    rows = _read("relocations")
    for r in rows:
        r["year"] = int(r["year"])
    return rows


def franchise_seasons(league: str, window: tuple[int, int] = WINDOW) -> int:
    """Franchise-seasons for a league inside the window, summed from the team-count segments."""
    lo, hi = window
    total = 0
    for s in _read("league_sizes"):
        if s["league"] != league:
            continue
        a, b, n = int(s["from_year"]), int(s["to_year"]), int(s["teams"])
        a, b = max(a, lo), min(b, hi)
        if b >= a:
            total += (b - a + 1) * n
    return total


def relocation_count(league: str) -> int:
    return sum(1 for r in relocations() if r["league"] == league)


def top_flight_eu_relocations() -> int:
    """European relocations that happened in the top division. The one English case was in the second tier."""
    return sum(1 for r in relocations() if r["league"] in EU_LEAGUES and "second tier" not in r["official_note"])


def guardrail_index(entity: str) -> int:
    for g in _read("guardrails"):
        if g["entity"] == entity:
            return sum(int(g[c]) for c in GUARDRAILS)
    raise KeyError(entity)


def guardrail_row(entity: str) -> dict:
    for g in _read("guardrails"):
        if g["entity"] == entity:
            return g
    raise KeyError(entity)


def erosion_surplus(p_top: float, fan_veto: bool, premium: float = 1.0, fan_equity: float = 0.40) -> float:
    """Stylized relocation surplus for an owner, in units of a closed-league franchise premium.

    A destination city will fund a package worth ``premium`` to land a *guaranteed* top-tier franchise. Under an
    open pyramid the club is only in the top flight a fraction ``p_top`` of the stadium's horizon, and a rational
    city bears the relegation risk, so the package it will pay scales to ``p_top * premium``. Moving severs the
    existing fan base, a loss ``fan_equity`` (as a share of the premium). Member/50+1 ownership adds a veto that
    makes the move impossible regardless of the arithmetic. The surplus is the gain net of the fan-equity loss;
    a positive surplus means relocation pays.
    """
    if fan_veto:
        return float("-inf")
    return p_top * premium - fan_equity


def main() -> None:  # pragma: no cover - smoke test
    us = sum(relocation_count(lg) for lg in US_LEAGUES)
    fs = sum(franchise_seasons(lg) for lg in US_LEAGUES)
    print(f"US: {us} relocations in {fs} franchise-seasons = {1000 * us / fs:.2f} per 1000")
    print(f"EU top-flight relocations: {top_flight_eu_relocations()} in {sum(franchise_seasons(lg) for lg in EU_LEAGUES)} club-seasons")


if __name__ == "__main__":
    main()
