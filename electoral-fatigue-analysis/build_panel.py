"""Build a historical election panel from reviewed, normalized source histories.

No downloads, inferred upstream column names, or unreviewed party crosswalks.
All dates are calendar dates; cabinet and coverage intervals are half-open.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

Kind = Literal["substantive", "caretaker", "unknown"]


def mapping(value: object, label: str) -> dict[str, Any]:
    """Require a JSON object."""
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def sequence(value: object, label: str) -> list[Any]:
    """Require a JSON array, not an arbitrary iterable."""
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def identity(value: object) -> str:
    """Return a nonempty, exact source/crosswalk identifier."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Invalid identifier")
    return value


def day(value: object) -> date:
    """Parse only full ISO calendar dates."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Expected YYYY-MM-DD date")
    return date.fromisoformat(value)


def boolean(value: object) -> bool:
    """Reject integer and string substitutes for booleans."""
    if type(value) is not bool:
        raise ValueError("Expected boolean")
    return value


def number(value: object, *, share: bool = False) -> float | None:
    """Validate finite numeric values; preserve explicit nulls."""
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite number or null")
    result = float(value)
    if share and not 0 <= result <= 100:
        raise ValueError("Percentage share outside [0,100]")
    return result


@dataclass(frozen=True)
class PartyResult:
    """Reviewed party-level percentages using stable comparable identity."""

    party_id: str
    vote_share: float | None
    seat_share: float | None
    comparable: bool

    @classmethod
    def parse(cls, raw: object) -> PartyResult:
        x = mapping(raw, "party result")
        return cls(identity(x["party_id"]), number(x["vote_share"], share=True),
                   number(x["seat_share"], share=True), boolean(x["comparable"]))


@dataclass(frozen=True)
class Election:
    """One reviewed national lower-house election."""

    election_id: str
    when: date
    results: tuple[PartyResult, ...]

    @classmethod
    def parse(cls, raw: object) -> Election:
        x = mapping(raw, "election")
        if x["type"] != "national-lower-house":
            raise ValueError("Only national lower-house elections are accepted")
        results = tuple(PartyResult.parse(r) for r in sequence(x["results"], "results"))
        if len({r.party_id for r in results}) != len(results):
            raise ValueError("Duplicate party results in election")
        return cls(identity(x["election_id"]), day(x["date"]), results)


@dataclass(frozen=True)
class Cabinet:
    """Normalized cabinet episode, not an individual membership row."""

    cabinet_id: str
    start: date
    end: date
    kind: Kind
    pm_party_id: str | None
    members: frozenset[str] | None
    formation_election_id: str | None

    @classmethod
    def parse(cls, raw: object) -> Cabinet:
        x = mapping(raw, "cabinet")
        kind = x["kind"]
        if kind not in ("substantive", "caretaker", "unknown"):
            raise ValueError("Unknown cabinet kind")
        pm = None if x["pm_party_id"] is None else identity(x["pm_party_id"])
        raw_members = x["members"]
        members = None
        if raw_members is not None:
            values = [identity(v) for v in sequence(raw_members, "members")]
            members = frozenset(values)
            if len(values) != len(members):
                raise ValueError("Duplicate cabinet membership")
            if pm is not None and pm not in members:
                raise ValueError("PM party absent from known cabinet membership")
        link = x["formation_election_id"]
        link = None if link is None else identity(link)
        if kind == "unknown" and (pm is not None or members is not None or link is not None):
            raise ValueError("Unknown history cannot assert cabinet facts")
        start, end = day(x["start"]), day(x["end_exclusive"])
        if start >= end:
            raise ValueError("Cabinet interval is empty or reversed")
        return cls(identity(x["cabinet_id"]), start, end, kind, pm, members, link)


@dataclass(frozen=True)
class History:
    """A reviewed continuous democratic observation segment."""

    country: str
    segment: str
    start: date
    end: date
    initial_spell_start_known: bool
    elections: tuple[Election, ...]
    cabinets: tuple[Cabinet, ...]

    @classmethod
    def parse(cls, raw: object) -> History:
        x = mapping(raw, "history")
        country = identity(x["country_iso3"])
        if not re.fullmatch(r"[A-Z]{3}", country):
            raise ValueError("Country must be a reviewed ISO3 code")
        if x["coverage_reviewed"] is not True:
            raise ValueError("Complete election history and cabinet coverage must be reviewed")
        start, end = day(x["start"]), day(x["end_exclusive"])
        if start >= end:
            raise ValueError("Invalid history coverage")
        elections = tuple(sorted(
            (Election.parse(e) for e in sequence(x["elections"], "elections")),
            key=lambda e: e.when))
        cabinets = tuple(sorted(
            (Cabinet.parse(c) for c in sequence(x["cabinets"], "cabinets")),
            key=lambda c: c.start))
        if (len({e.election_id for e in elections}) != len(elections)
                or len({e.when for e in elections}) != len(elections)):
            raise ValueError("Duplicate election ID or ambiguous same-day elections")
        if any(not start <= e.when < end for e in elections):
            raise ValueError("Election outside reviewed history")
        if not cabinets or cabinets[0].start != start or cabinets[-1].end != end:
            raise ValueError("Cabinet timeline must cover entire history")
        if len({c.cabinet_id for c in cabinets}) != len(cabinets):
            raise ValueError("Duplicate cabinet ID")
        for before, after in zip(cabinets, cabinets[1:]):
            if before.end != after.start:
                raise ValueError("Cabinet gap/overlap: encode unknown intervals explicitly")
        election_dates = {e.election_id: e.when for e in elections}
        for c in cabinets:
            if c.formation_election_id is not None:
                if c.formation_election_id not in election_dates:
                    raise ValueError("Cabinet formation link does not identify a segment election")
                if c.start < election_dates[c.formation_election_id]:
                    raise ValueError("Cabinet formed before linked election")
        return cls(country, identity(x["segment_id"]), start, end,
                   boolean(x["initial_spell_start_known"]), elections, cabinets)


@dataclass(frozen=True)
class Spell:
    """Substantive PM-party continuity; caretaker intervals carry the last spell."""

    party_id: str
    start: date
    start_known: bool


@dataclass(frozen=True)
class Macro:
    """Annual real GDP and population levels from one reviewed compatible vintage."""

    country: str
    year: int
    real_gdp: float | None
    population: float | None
    vintage: str

    @classmethod
    def parse(cls, raw: object) -> Macro:
        x = mapping(raw, "macro")
        country = identity(x["country_iso3"])
        if not re.fullmatch(r"[A-Z]{3}", country):
            raise ValueError("Invalid macro country")
        year = x["year"]
        if type(year) is not int or not 1800 <= year <= 2200:
            raise ValueError("Invalid macro year")
        gdp, pop = number(x["real_gdp"]), number(x["population"])
        if any(v is not None and v <= 0 for v in (gdp, pop)):
            raise ValueError("GDP and population levels must be positive")
        return cls(country, year, gdp, pop, identity(x["vintage"]))


@dataclass(frozen=True)
class PanelRow:
    """One election, including exclusions rather than silently dropping rows."""

    country_iso3: str
    segment_id: str
    election_id: str
    election_date: str
    incumbent_cabinet_id: str | None
    incumbent_pm_party_id: str | None
    pre_election_caretaker: bool | None
    spell_start: str | None
    tenure_left_censored: bool | None
    prior_incumbent_elections: int | None
    tenure_years: float | None
    post_cabinet_id: str | None
    post_pm_party_id: str | None
    retained_pm_party: int | None
    retained_cabinet_membership: int | None
    vote_share_change_pp: float | None
    seat_share_change_pp: float | None
    prior_election_id: str | None
    prior_vote_share: float | None
    prior_seat_share: float | None
    era_post_1990: int
    macro_year: int
    real_gdp_growth_pct: float | None
    real_gdp_per_capita_growth_pct: float | None
    macro_status: str
    tenure_status: str
    outcome_status: str


def spell_timeline(history: History) -> list[Spell | None]:
    """Track continuous substantive party tenure across cabinet changes.

    A known different substantive PM or nonpartisan substantive government
    ends a spell. An unknown interval invalidates continuity; the first
    subsequent partisan spell is censored until a known change occurs.
    """
    spells: list[Spell | None] = []
    current: Spell | None = None
    observed_substantive = False
    known_nonpartisan = False
    after_gap = False
    for cabinet in history.cabinets:
        if cabinet.kind == "unknown":
            current = None
            after_gap = True
            known_nonpartisan = False
        elif cabinet.kind == "substantive":
            if cabinet.pm_party_id is None:
                current = None
                known_nonpartisan = True
                after_gap = False
            elif current is None or cabinet.pm_party_id != current.party_id:
                known = not after_gap and (
                    current is not None or known_nonpartisan
                    or (not observed_substantive and history.initial_spell_start_known)
                )
                current = Spell(cabinet.pm_party_id, cabinet.start, known)
                known_nonpartisan = False
                after_gap = False
            observed_substantive = True
        spells.append(current)
    return spells


def pre_index(history: History, when: date) -> int | None:
    """Select the last instant before election day (same-day starts are post)."""
    return next((i for i, c in enumerate(history.cabinets)
                 if c.start < when <= c.end), None)


def post_cabinet(history: History, election: Election,
                 upper: date) -> tuple[Cabinet | None, str]:
    """Require the first observed substantive formation before next election.

    Unknown history or an unlinked first substantive formation cannot be
    skipped to reach a more convenient later cabinet.
    """
    for c in history.cabinets:
        if c.end <= election.when or c.start >= upper:
            continue
        if c.kind == "unknown":
            return None, "post_history_unknown"
        if c.start < election.when or c.kind == "caretaker":
            continue
        if c.formation_election_id != election.election_id:
            return None, "formation_link_unreviewed"
        return c, "formation_observed"
    return None, "formation_unresolved"


def result_for(election: Election | None, party: str | None) -> PartyResult | None:
    """Retrieve a comparable party observation; missing rows are not zeros."""
    if election is None or party is None:
        return None
    return next((r for r in election.results if r.party_id == party and r.comparable), None)


def difference(now: float | None, before: float | None) -> float | None:
    """Percentage-point difference with explicit missingness."""
    return None if now is None or before is None else now - before


def growth(current: float | None, previous: float | None) -> float | None:
    """Percent growth in comparable positive levels."""
    return None if current is None or previous is None else 100 * (current / previous - 1)


def lagged_growth(macro: dict[tuple[str, int], Macro], country: str,
                  election_year: int) -> tuple[float | None, float | None, str]:
    """Join t-1 and t-2 exactly; no election-year inputs or vintage splicing."""
    current = macro.get((country, election_year - 1))
    prior = macro.get((country, election_year - 2))
    if current is None or prior is None:
        return None, None, "missing_year"
    if current.vintage != prior.vintage:
        return None, None, "incompatible_vintage"
    gdp = growth(current.real_gdp, prior.real_gdp)
    per_capita = None
    if all(v is not None for v in (
        current.real_gdp, prior.real_gdp, current.population, prior.population
    )):
        assert current.real_gdp is not None and prior.real_gdp is not None
        assert current.population is not None and prior.population is not None
        per_capita = growth(current.real_gdp / current.population,
                            prior.real_gdp / prior.population)
    return gdp, per_capita, "complete" if gdp is not None and per_capita is not None else "missing_level"


def build_panel(payload: object, *, first_year: int = 1952,
                last_year: int = 2025) -> list[PanelRow]:
    """Construct deterministic rows from explicit reviewed histories and annual macro."""
    if type(first_year) is not int or type(last_year) is not int or first_year > last_year:
        raise ValueError("Invalid target year range")
    x = mapping(payload, "input")
    if type(x["schema_version"]) is not int or x["schema_version"] != 1:
        raise ValueError("Unsupported normalized schema")
    identity(x["source"])
    identity(x["release"])
    identity(x["review_note"])
    if x["party_lineage_reviewed"] is not True or x["date_alignment_reviewed"] is not True:
        raise ValueError("Review party lineage and same-day date alignment before building")
    histories = sorted((History.parse(h) for h in sequence(x["histories"], "histories")),
                       key=lambda h: (h.country, h.start))
    if not histories:
        raise ValueError("No reviewed histories")
    if len({(h.country, h.segment) for h in histories}) != len(histories):
        raise ValueError("Duplicate country/segment identity")
    for a, b in zip(histories, histories[1:]):
        if a.country == b.country and a.end > b.start:
            raise ValueError("Overlapping country histories")
    keys = [(h.country, e.election_id) for h in histories for e in h.elections]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate country/election key across segments")
    macro: dict[tuple[str, int], Macro] = {}
    for value in sequence(x["annual_macro"], "annual_macro"):
        row = Macro.parse(value)
        key = (row.country, row.year)
        if key in macro:
            raise ValueError("Duplicate country/year macro key")
        macro[key] = row
    rows: list[PanelRow] = []
    for h in histories:
        spells = spell_timeline(h)
        counts: Counter[Spell] = Counter()
        for i, e in enumerate(h.elections):
            index = pre_index(h, e.when)
            pre = h.cabinets[index] if index is not None else None
            spell = spells[index] if index is not None else None
            # History before target year contributes to the tenure count.
            prior_count = counts[spell] if spell is not None else None
            if spell is not None:
                counts[spell] += 1
            if not first_year <= e.when.year <= last_year:
                continue
            party = spell.party_id if spell is not None else None
            upper = h.elections[i + 1].when if i + 1 < len(h.elections) else h.end
            post, status = post_cabinet(h, e, upper)
            retained = int(party == post.pm_party_id) if party is not None and post is not None else None
            member = (int(party in post.members) if party is not None and post is not None
                      and post.members is not None else None)
            if party is None:
                status = "incumbent_unavailable"
            previous = h.elections[i - 1] if i else None
            now_result, prior_result = result_for(e, party), result_for(previous, party)
            vote = difference(now_result.vote_share, prior_result.vote_share) if now_result and prior_result else None
            seat = difference(now_result.seat_share, prior_result.seat_share) if now_result and prior_result else None
            gdp, gdp_pc, macro_status = lagged_growth(macro, h.country, e.when.year)
            rows.append(PanelRow(
                h.country, h.segment, e.election_id, e.when.isoformat(),
                pre.cabinet_id if pre else None, party,
                pre.kind == "caretaker" if pre is not None and pre.kind != "unknown" else None,
                spell.start.isoformat() if spell else None,
                not spell.start_known if spell else None,
                prior_count if spell and spell.start_known else None,
                (e.when - spell.start).days / 365.2425 if spell and spell.start_known else None,
                post.cabinet_id if post else None, post.pm_party_id if post else None,
                retained, member, vote, seat, previous.election_id if previous else None,
                prior_result.vote_share if prior_result else None,
                prior_result.seat_share if prior_result else None,
                int(e.when.year >= 1990), e.when.year - 1, gdp, gdp_pc, macro_status,
                "known" if spell and spell.start_known else "left_censored" if spell else "incumbent_unavailable",
                status,
            ))
    return rows


def write_outputs(payload: dict[str, Any], rows: list[PanelRow],
                  output: Path, input_sha: str, first: int, last: int) -> None:
    """Write panel and audit into a fresh directory; never replace prior evidence."""
    if output.exists():
        raise FileExistsError("Output directory already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".panel-", dir=output.parent))
    try:
        with (temporary / "panel.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(PanelRow.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        audit = {
            "schema_version": 1, "source": payload["source"], "release": payload["release"],
            "normalized_input_sha256": input_sha, "review_note": payload["review_note"],
            "first_year": first, "last_year": last, "row_count": len(rows),
            "countries": dict(sorted(Counter(r.country_iso3 for r in rows).items())),
            "tenure_status": dict(sorted(Counter(r.tenure_status for r in rows).items())),
            "outcome_status": dict(sorted(Counter(r.outcome_status for r in rows).items())),
            "macro_status": dict(sorted(Counter(r.macro_status for r in rows).items())),
            "complete_primary_rows": sum(r.retained_pm_party is not None and
                r.prior_incumbent_elections is not None and r.real_gdp_growth_pct is not None for r in rows),
            "vote_change_observed": sum(r.vote_share_change_pp is not None for r in rows),
            "seat_change_observed": sum(r.seat_share_change_pp is not None for r in rows),
            "panel_sha256": hashlib.sha256((temporary / "panel.csv").read_bytes()).hexdigest(),
            "upstream_bytes_verified_by_this_tool": False,
            "real_time_release_dates_verified": False,
        }
        (temporary / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
        if output.exists():
            raise FileExistsError("Output directory already exists")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    """CLI: require an independently retained normalized-input SHA-256."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-year", type=int, default=1952)
    parser.add_argument("--last-year", type=int, default=2025)
    args = parser.parse_args(argv)
    raw = args.input.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", args.sha256) or actual != args.sha256:
        parser.error("Normalized input SHA-256 mismatch")
    payload = mapping(json.loads(raw), "input")
    rows = build_panel(payload, first_year=args.first_year, last_year=args.last_year)
    write_outputs(payload, rows, args.output, actual, args.first_year, args.last_year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
