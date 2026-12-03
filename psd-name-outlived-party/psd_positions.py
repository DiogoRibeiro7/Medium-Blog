"""Where expert surveys place the PSD, at home and among Europe's centre-right.

Reads the pinned CHES trend file (1999-2024) and prints every number used in
the article. CHES scores are averages of expert placements on 0-10 scales:
``lrecon`` runs from economic left (0) to right (10); ``galtan`` from
green-alternative-libertarian (0) to traditional-authoritarian-nationalist
(10); ``immigrate_policy`` from opposing (0) to favouring (10) a restrictive
immigration policy. The immigration item exists from 2006 onwards. Expert
placements describe parties, not voters, and the seven waves are not
annual observations.

Usage: ``python psd_positions.py`` (prints the report and writes
``.cache/results.json`` for ``figures.py``).
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Final

from ches import CACHE, DOI, SHA256, WAVES, PartyWave, acquire, parse

PORTUGAL: Final[int] = 12
PORTUGUESE_PARTIES: Final[dict[int, str]] = {
    1205: "PS",
    1206: "PSD",
    1202: "CDS-PP",
    1252: "IL",
    1253: "Chega",
}
# CHES codebook family codes that the article names.
FAMILIES: Final[dict[int, str]] = {
    1: "radical right",
    2: "conservative",
    3: "liberal",
    4: "Christian democratic",
    5: "socialist/social democratic",
}
# The largest party of the mainstream right in each Western European country,
# chosen by hand and held fixed across waves. Belgium is left out because its
# party system is split by language.
CENTRE_RIGHT: Final[dict[int, tuple[str, int, str]]] = {
    13: ("Austria", 1302, "ÖVP"),
    2: ("Denmark", 211, "Venstre"),
    3: ("Germany", 301, "CDU"),
    4: ("Greece", 402, "ND"),
    5: ("Spain", 502, "PP"),
    6: ("France", 609, "LR"),
    7: ("Ireland", 702, "Fine Gael"),
    8: ("Italy", 815, "Forza Italia"),
    10: ("Netherlands", 1003, "VVD"),
    11: ("United Kingdom", 1101, "Conservatives"),
    12: ("Portugal", 1206, "PSD"),
    14: ("Finland", 1402, "Kokoomus"),
    16: ("Sweden", 1605, "Moderates"),
}
FOCUS: Final[tuple[int, ...]] = (12, 5, 16, 10, 3, 13)
IMMIGRATION_WAVES: Final[tuple[int, ...]] = tuple(w for w in WAVES if w >= 2006)
MIDPOINT: Final[float] = 5.0
# Sensitivity checks on the hand-picked comparison: a mainstream-right party
# is any party CHES files as conservative, liberal or Christian democratic
# whose economic score is right of the midpoint.
MAINSTREAM_RIGHT: Final[frozenset[int]] = frozenset({2, 3, 4})
POOL_MIN_VOTE: Final[float] = 5.0
SCALES: Final[tuple[str, ...]] = ("immigration", "lrecon", "galtan")


@dataclass(frozen=True)
class Pair:
    """Centre-right and largest radical-right party in one country-wave."""

    country: str
    year: int
    centre_right: str
    centre_right_immigration: float | None
    radical_right: str | None
    radical_right_immigration: float | None

    @property
    def gap(self) -> float | None:
        """Radical-right minus centre-right immigration score, if both exist."""
        if self.centre_right_immigration is None or self.radical_right_immigration is None:
            return None
        return self.radical_right_immigration - self.centre_right_immigration


def index(rows: Iterable[PartyWave]) -> dict[tuple[int, int, int], PartyWave]:
    """Index party-waves by (country, year, party_id)."""
    return {(r.country, r.year, r.party_id): r for r in rows}


def largest_radical_right(rows: Iterable[PartyWave], country: int, year: int) -> PartyWave | None:
    """Return the radical-right family party with the largest reported vote.

    Parties without a reported vote are ignored; ties go to the lower id.
    """
    candidates = [r for r in rows if r.country == country and r.year == year and r.family == 1 and r.vote is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda r: (-(r.vote or 0.0), r.party_id))


def pairs(rows: list[PartyWave], countries: Iterable[int], years: Iterable[int]) -> list[Pair]:
    """Build centre-right versus radical-right pairs; the centre-right must exist."""
    by_key = index(rows)
    output: list[Pair] = []
    for country in countries:
        name, party_id, label = CENTRE_RIGHT[country]
        for year in years:
            centre = by_key.get((country, year, party_id))
            if centre is None:
                raise ValueError(f"{label} missing from CHES {year}")
            radical = largest_radical_right(rows, country, year)
            output.append(
                Pair(
                    country=name,
                    year=year,
                    centre_right=label,
                    centre_right_immigration=centre.immigration,
                    radical_right=None if radical is None else radical.party,
                    radical_right_immigration=None if radical is None else radical.immigration,
                )
            )
    return output


def rank[K](values: dict[K, float], name: K) -> int:
    """Rank of ``name`` from the lowest value (1) upwards; ties share a rank."""
    target = values[name]
    return 1 + sum(value < target for value in values.values())


def is_mainstream_right(row: PartyWave) -> bool:
    """Conservative, liberal or Christian democratic, economically right of the midpoint."""
    return row.family in MAINSTREAM_RIGHT and row.lrecon is not None and row.lrecon > MIDPOINT


def has_scores(row: PartyWave) -> bool:
    """True when the party-wave has all three scales the comparison uses."""
    return row.immigration is not None and row.lrecon is not None and row.galtan is not None


def rule_based_centre_right(rows: Iterable[PartyWave], countries: Iterable[int], year: int) -> dict[int, PartyWave]:
    """Largest-vote mainstream-right party with all three scores in each country.

    Ties go to the lower party id. A country without such a party fails, so a
    silent gap cannot shrink the comparison.
    """
    rows = list(rows)
    chosen: dict[int, PartyWave] = {}
    for country in countries:
        candidates = [
            r
            for r in rows
            if r.country == country and r.year == year and is_mainstream_right(r) and has_scores(r) and r.vote
        ]
        if not candidates:
            raise ValueError(f"no mainstream-right party with scores in country {country}, {year}")
        chosen[country] = min(candidates, key=lambda r: (-(r.vote or 0.0), r.party_id))
    return chosen


def mainstream_right_pool(
    rows: Iterable[PartyWave], countries: Iterable[int], year: int, min_vote: float = POOL_MIN_VOTE
) -> list[PartyWave]:
    """Every mainstream-right party with all three scores and at least ``min_vote`` per cent."""
    wanted = set(countries)
    return [
        r
        for r in rows
        if r.country in wanted
        and r.year == year
        and is_mainstream_right(r)
        and has_scores(r)
        and r.vote is not None
        and r.vote >= min_vote
    ]


def score(row: PartyWave, scale: str) -> float:
    """Return one of the three comparison scales; the row must have it."""
    value = {"immigration": row.immigration, "lrecon": row.lrecon, "galtan": row.galtan}[scale]
    if value is None:
        raise ValueError(f"{row.party} {row.year} lacks {scale}")
    return value


def position_line(label: str, group: list[PartyWave], target: tuple[int, int]) -> str:
    """Rank and median of the target party on each scale within ``group``."""
    parts = []
    for scale in SCALES:
        values = {(r.country, r.party_id): score(r, scale) for r in group}
        parts.append(
            f"{scale} {rank(values, target)} of {len(values)} (median {statistics.median(values.values()):.2f})"
        )
    return f"  {label}: PSD " + "; ".join(parts)


def fmt(value: float | None, digits: int = 2) -> str:
    """Format an optional score for the report."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def portugal(rows: list[PartyWave]) -> list[dict[str, object]]:
    """Positions of the five Portuguese parties in every wave they appear."""
    return [
        {
            "year": r.year,
            "party": PORTUGUESE_PARTIES[r.party_id],
            "family": r.family,
            "vote": r.vote,
            "lrecon": r.lrecon,
            "galtan": r.galtan,
            "immigration": r.immigration,
        }
        for r in sorted(rows, key=lambda r: (r.year, r.party_id))
        if r.country == PORTUGAL and r.party_id in PORTUGUESE_PARTIES
    ]


def report(rows: list[PartyWave]) -> tuple[str, dict[str, object]]:
    """Return the printed report and the JSON payload for the figures."""
    by_key = index(rows)
    lines = [
        "PSD: the name and the position — CHES Europe trend file 1999-2024",
        f"Source DOI {DOI}; SHA-256 {SHA256}",
        f"Party-wave records: {len(rows)}; countries: {len({r.country for r in rows})}; "
        f"waves: {', '.join(map(str, sorted({r.year for r in rows})))}",
        "",
        "1. Portuguese parties by wave (lrecon, galtan, immigration; vote %; family code)",
    ]
    table = portugal(rows)
    for row in table:
        lines.append(
            f"  {row['year']} {row['party']:<7} lrecon {fmt(row['lrecon'])}  galtan {fmt(row['galtan'])}"
            f"  immigration {fmt(row['immigration'])}  vote {fmt(row['vote'], 1)}  family {row['family']}"
        )

    lines += ["", "2. CHES family code of the PSD in each wave"]
    psd_families = {w: by_key[(PORTUGAL, w, 1206)].family for w in WAVES}
    for wave, family in psd_families.items():
        lines.append(f"  {wave}: {family} ({FAMILIES.get(family or 0, 'other')})")
    lines.append(f"  waves coded socialist/social democratic (5): {sum(f == 5 for f in psd_families.values())}")
    ps_families = {w: by_key[(PORTUGAL, w, 1205)].family for w in WAVES}
    lines.append(f"  PS family codes: {sorted(set(ps_families.values()))}")

    lines += ["", "3. Economic left-right (lrecon): PSD against PS and CDS-PP"]
    gaps_ps: list[float] = []
    for wave in WAVES:
        psd = by_key[(PORTUGAL, wave, 1206)].lrecon
        ps = by_key[(PORTUGAL, wave, 1205)].lrecon
        cds = by_key[(PORTUGAL, wave, 1202)].lrecon
        assert psd is not None and ps is not None and cds is not None
        gaps_ps.append(psd - ps)
        lines.append(
            f"  {wave}: PSD {psd:.2f}  PS {ps:.2f}  CDS-PP {cds:.2f}  PSD-PS {psd - ps:+.2f}  CDS-PSD {cds - psd:+.2f}"
        )
    psd_econ = [by_key[(PORTUGAL, w, 1206)].lrecon or 0.0 for w in WAVES]
    ps_econ = [by_key[(PORTUGAL, w, 1205)].lrecon or 0.0 for w in WAVES]
    lines.append(
        f"  PSD range {min(psd_econ):.2f}-{max(psd_econ):.2f}; PS range {min(ps_econ):.2f}-{max(ps_econ):.2f}; "
        f"mean PSD-PS gap {statistics.fmean(gaps_ps):.2f}; PSD above midpoint {MIDPOINT:.0f} in "
        f"{sum(v > MIDPOINT for v in psd_econ)} of {len(WAVES)} waves"
    )

    lines += ["", "4. Immigration policy (0 = against restriction, 10 = for), Portugal 2024"]
    for pid, label in PORTUGUESE_PARTIES.items():
        value = by_key[(PORTUGAL, 2024, pid)].immigration
        lines.append(f"  {label:<7} {fmt(value)}")
    psd24 = by_key[(PORTUGAL, 2024, 1206)].immigration or 0.0
    lines.append(
        f"  PSD to Chega {(by_key[(PORTUGAL, 2024, 1253)].immigration or 0.0) - psd24:.2f}; "
        f"PSD to PS {psd24 - (by_key[(PORTUGAL, 2024, 1205)].immigration or 0.0):.2f}"
    )
    psd_imm = {w: by_key[(PORTUGAL, w, 1206)].immigration for w in IMMIGRATION_WAVES}
    lines.append("  PSD by wave: " + ", ".join(f"{w} {fmt(v)}" for w, v in psd_imm.items()))

    lines += ["", "5. Thirteen Western European centre-right parties in 2024 (rank 1 = lowest score)"]
    imm24: dict[str, float] = {}
    econ24: dict[str, float] = {}
    galtan24: dict[str, float] = {}
    for country, (_name, pid, label) in CENTRE_RIGHT.items():
        row = by_key[(country, 2024, pid)]
        if row.immigration is None or row.lrecon is None or row.galtan is None:
            raise ValueError(f"{label} 2024 lacks a score")
        imm24[label], econ24[label], galtan24[label] = row.immigration, row.lrecon, row.galtan
    for label in sorted(imm24, key=lambda k: (imm24[k], k)):
        lines.append(
            f"  {label:<14} immigration {imm24[label]:.2f}  lrecon {econ24[label]:.2f}  galtan {galtan24[label]:.2f}"
        )
    lines.append(
        f"  PSD rank: immigration {rank(imm24, 'PSD')} of 13 (median {statistics.median(imm24.values()):.2f}); "
        f"lrecon {rank(econ24, 'PSD')} of 13 (median {statistics.median(econ24.values()):.2f}); "
        f"galtan {rank(galtan24, 'PSD')} of 13 (median {statistics.median(galtan24.values()):.2f})"
    )

    lines += ["", "6. Centre-right against the largest radical-right party, immigration, 2006-2024"]
    focus_pairs = pairs(rows, FOCUS, IMMIGRATION_WAVES)
    for pair in focus_pairs:
        lines.append(
            f"  {pair.country:<12} {pair.year} {pair.centre_right:<10} {fmt(pair.centre_right_immigration)}  "
            f"{(pair.radical_right or '-'):<6} {fmt(pair.radical_right_immigration)}  gap {fmt(pair.gap)}"
        )
    lines.append("  Change in the centre-right score, 2006 to 2024:")
    changes: dict[str, float] = {}
    for country in FOCUS:
        name, pid, label = CENTRE_RIGHT[country]
        start = by_key[(country, 2006, pid)].immigration
        end = by_key[(country, 2024, pid)].immigration
        assert start is not None and end is not None
        changes[name] = end - start
        lines.append(f"    {name:<12} {label:<10} {start:.2f} -> {end:.2f} ({end - start:+.2f})")
    gaps24 = {p.country: p.gap for p in focus_pairs if p.year == 2024 and p.gap is not None}
    lines.append(
        "  Gap in 2024, smallest first: "
        + ", ".join(f"{c} {g:.2f}" for c, g in sorted(gaps24.items(), key=lambda item: (item[1], item[0])))
    )

    lines += [
        "",
        "7. Sensitivity of section 5 to the choice of comparison parties, 2024",
        "  Mainstream right = CHES family 2, 3 or 4 with lrecon above the midpoint.",
    ]
    psd_key = (PORTUGAL, 1206)
    fixed = [by_key[(country, 2024, pid)] for country, (_n, pid, _l) in CENTRE_RIGHT.items()]
    lines.append(position_line("A. fixed list (section 5)", fixed, psd_key))
    rule = rule_based_centre_right(rows, CENTRE_RIGHT, 2024)
    swaps = [
        f"{CENTRE_RIGHT[c][0]} {CENTRE_RIGHT[c][2]} -> {r.party}"
        for c, r in rule.items()
        if r.party_id != CENTRE_RIGHT[c][1]
    ]
    lines.append("  B. largest-vote mainstream-right party per country; changes: " + (", ".join(swaps) or "none"))
    lines.append(position_line("B", list(rule.values()), psd_key))
    pool = mainstream_right_pool(rows, CENTRE_RIGHT, 2024)
    lines.append(
        f"  C. every mainstream-right party with at least {POOL_MIN_VOTE:.0f}% in the same 13 countries: "
        f"{len(pool)} parties"
    )
    lines.append(position_line("C", pool, psd_key))

    payload: dict[str, object] = {
        "portugal": table,
        "pairs": [asdict(p) | {"gap": p.gap} for p in focus_pairs],
        "centre_right_2024": {k: {"immigration": imm24[k], "lrecon": econ24[k], "galtan": galtan24[k]} for k in imm24},
    }
    return "\n".join(lines) + "\n", payload


def main() -> None:
    """Acquire the pinned file, print the report and save the figure inputs."""
    rows = parse(acquire())
    text, payload = report(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "results.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
