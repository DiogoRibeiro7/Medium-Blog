"""Normalize the exact ParlGov 2024 V1 release for a source-defined pilot.

Uses original relational tables rather than expanded parliamentary views.
Never downloads inputs or silently merges distinct party identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_panel import build_panel, write_outputs

DATABASE_SHA256 = "e7ed3de0d22f31085b09edb1b08de3e74b25b1e0b473706630c6ff4066a2877f"
RELEASE = "2024 V1 (Dataverse 1.0)"
LOWER = "1945-01-01"
UPPER = "2023-07-01"
EXCLUSIONS = {
    "CHE": "Collective executive; no comparable prime-minister party",
    "CYP": "Presidential executive",
    "TUR": "Mixed regime history and transition to presidential government; review separately",
}
TECHNICAL = {"none", "no-seat", "one-seat", "others", "other"}
WDI_FILES = {
    "NY.GDP.MKTP.KD": (
        "78a7321e45521c73b724f5f96afc2e8463cb07aa7ee42c53c4ce6b095b02423d",
        "b4a3be7d6e0badc482a5ff583f2b10f47396b7e4d1014164fa4fd7b56ebadcbc",
    ),
    "SP.POP.TOTL": (
        "d01d9e54556d0078c6387b0bf1cf2d66546c55178d3d783228833695c0fe9706",
        "89b1116ad1f97d930ba6ecdd92824de29d90ccb7912c168ccdd501edd1140bc6",
    ),
}
WDI_VINTAGE = "world-bank-wdi-gdp-resilience-2026-11-26"


def checked_bytes(path: Path, expected: str) -> bytes:
    """Verify exact immutable bytes; refuse different releases."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return raw


def macro_rows(directory: Path | None) -> list[dict[str, Any]]:
    """Reuse the four canonical WDI pages; no fetching or vintage splicing."""
    if directory is None:
        return []
    values: dict[tuple[str, int], dict[str, Any]] = {}
    seen: set[tuple[str, int, str]] = set()
    for indicator, hashes in WDI_FILES.items():
        field = "real_gdp" if indicator == "NY.GDP.MKTP.KD" else "population"
        for page, sha in enumerate(hashes, 1):
            payload = json.loads(checked_bytes(
                directory / f"{indicator}.page-{page}.json", sha
            ))
            if not isinstance(payload, list) or len(payload) != 2:
                raise ValueError("Invalid WDI envelope")
            header, rows = payload
            if int(header["page"]) != page or int(header["pages"]) != len(hashes):
                raise ValueError("WDI pagination mismatch")
            if not isinstance(rows, list):
                raise ValueError("Invalid WDI observations")
            for row in rows:
                country = row["countryiso3code"]
                year = int(row["date"])
                if row["indicator"]["id"] != indicator or not 1995 <= year <= 2025:
                    raise ValueError("Unexpected WDI indicator/year")
                key = (country, year, indicator)
                if key in seen:
                    raise ValueError("Duplicate WDI observation")
                seen.add(key)
                record = values.setdefault((country, year), {
                    "country_iso3": country, "year": year,
                    "real_gdp": None, "population": None, "vintage": WDI_VINTAGE,
                })
                record[field] = row["value"]
    return [values[key] for key in sorted(values)]


def query(connection: sqlite3.Connection, sql: str, *args: object) -> list[sqlite3.Row]:
    """Read selected original relational records."""
    return connection.execute(sql, args).fetchall()


def check_chain(rows: list[sqlite3.Row], previous_field: str) -> None:
    """Reject broken within-segment predecessor links instead of bridging gaps."""
    for prior, current in zip(rows, rows[1:]):
        if current[previous_field] != prior["id"]:
            raise ValueError(f"Broken {previous_field} at ID {current['id']}")


def normalize(connection: sqlite3.Connection) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct explicit source-coded postwar histories and a diagnostic audit.

    Initial spells are always conservatively left-censored. Source-defined
    transitions and cabinet dates are not independent country-history validation.
    """
    connection.row_factory = sqlite3.Row
    parliamentary = query(connection, """
        SELECT id FROM info_id
        WHERE table_variable='election_type' AND short='parliament'
    """)
    if len(parliamentary) != 1:
        raise ValueError("Expected one parliamentary election type")
    election_type = parliamentary[0]["id"]
    countries = query(connection, "SELECT id, name_short FROM country ORDER BY name_short")
    parties: dict[int, sqlite3.Row] = {}
    for row in query(connection, "SELECT id,country_id,name_short,family_id FROM party"):
        if row["id"] in parties:
            raise ValueError("Duplicate party ID")
        parties[row["id"]] = row
    if len({r["name_short"] for r in countries}) != len(countries):
        raise ValueError("Duplicate country code")

    result_rows: dict[int, list[sqlite3.Row]] = defaultdict(list)
    for row in query(connection, """
        SELECT id,election_id,party_id,alliance_id,vote_share,seats,data_json
        FROM election_result ORDER BY election_id,party_id,id
    """):
        result_rows[row["election_id"]].append(row)
    members: dict[int, list[sqlite3.Row]] = defaultdict(list)
    for row in query(connection, """
        SELECT cabinet_id,party_id,pm,defector FROM cabinet_party
        ORDER BY cabinet_id,party_id
    """):
        members[row["cabinet_id"]].append(row)
    histories: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "cohort": "source-defined postwar parliamentary pilot; not final REPDEM cohort",
        "excluded_countries": EXCLUSIONS.copy(),
        "country_counts": {},
    }
    diagnostics: Counter[str] = Counter()

    def party(country: int, party_id: int) -> sqlite3.Row:
        record = parties.get(party_id)
        if record is None or record["country_id"] != country:
            raise ValueError("Missing or cross-country party ID")
        return record

    for country in countries:
        code, cid = country["name_short"], country["id"]
        if code in EXCLUSIONS:
            continue
        elections = query(connection, """
            SELECT id,date,seats_total,previous_parliament_election_id
            FROM election WHERE country_id=? AND type_id=? AND date>=? AND date<?
            ORDER BY date
        """, cid, election_type, LOWER, UPPER)
        cabinets = query(connection, """
            SELECT id,start_date,caretaker,previous_cabinet_id,
                   previous_parliament_election_id
            FROM cabinet WHERE country_id=? AND start_date>=? AND start_date<?
            ORDER BY start_date
        """, cid, LOWER, UPPER)
        if not elections or not cabinets:
            raise ValueError(f"Missing postwar history for {code}")
        check_chain(elections, "previous_parliament_election_id")
        check_chain(cabinets, "previous_cabinet_id")
        if len({r["date"] for r in elections}) != len(elections):
            raise ValueError(f"Ambiguous same-day elections for {code}")
        if len({r["start_date"] for r in cabinets}) != len(cabinets):
            raise ValueError(f"Ambiguous same-day cabinets for {code}")
        start = min(elections[0]["date"], cabinets[0]["start_date"])
        election_ids = {row["id"] for row in elections}
        normalized_elections = []
        normalized_cabinets = []
        for e in elections:
            source = result_rows[e["id"]]
            if not source or len({r["party_id"] for r in source}) != len(source):
                raise ValueError(f"Missing or duplicate election results: {e['id']}")
            total = e["seats_total"]
            if type(total) is not int or total <= 0:
                raise ValueError("Invalid parliamentary seats total")
            # Mark both the members and target of each alliance relation.
            linked = {r["id"] for r in source if r["alliance_id"] is not None}
            linked.update(r["alliance_id"] for r in source if r["alliance_id"] is not None)
            # Nested alliance records require a separately reviewed crosswalk.
            for row in source:
                if row["data_json"]:
                    detail = json.loads(row["data_json"])
                    if isinstance(detail, dict) and detail.get("alliance_alliance_id") is not None:
                        linked.add(row["id"])
                        diagnostics["nested_alliance_result_rows"] += 1
            if not linked.issubset({r["id"] for r in source}):
                raise ValueError("Cross-election alliance reference")
            results = []
            for row in source:
                p = party(cid, row["party_id"])
                comparable = (
                    p["family_id"] not in (12, 27, 80, 81, 101, 102, 118)
                    and p["name_short"] not in TECHNICAL
                    and row["id"] not in linked
                )
                if not comparable:
                    diagnostics["noncomparable_party_result_rows"] += 1
                results.append({
                    "party_id": str(row["party_id"]),
                    "vote_share": row["vote_share"],
                    "seat_share": None if row["seats"] is None else 100 * row["seats"] / total,
                    "comparable": comparable,
                })
            normalized_elections.append({
                "election_id": str(e["id"]), "date": e["date"],
                "type": "national-lower-house", "results": results,
            })
        if start < cabinets[0]["start_date"]:
            normalized_cabinets.append({
                "cabinet_id": f"unknown-prefix-{code}", "start": start,
                "end_exclusive": cabinets[0]["start_date"], "kind": "unknown",
                "pm_party_id": None, "members": None, "formation_election_id": None,
            })
            diagnostics["unknown_prefixes"] += 1
        for index, row in enumerate(cabinets):
            membership = members[row["id"]]
            if not membership or len({m["party_id"] for m in membership}) != len(membership):
                raise ValueError(f"Missing or duplicate raw cabinet membership: {row['id']}")
            if row["caretaker"] not in (0, 1) or any(m["pm"] not in (0, 1) for m in membership):
                raise ValueError("Invalid source cabinet flags")
            pm = [m for m in membership if m["pm"] == 1]
            for m in membership:
                party(cid, m["party_id"])
            kind = "caretaker" if row["caretaker"] else "substantive"
            pm_id = None
            member_ids = None
            link = row["previous_parliament_election_id"]
            link = str(link) if link in election_ids else None
            if len(pm) != 1:
                kind, link = "unknown", None
                diagnostics["ambiguous_pm_cabinets"] += 1
            else:
                pm_party = party(cid, pm[0]["party_id"])
                # The codebook explicitly identifies the technical 'none'
                # party as no affiliation; it is not a continuous party spell.
                pm_id = None if pm_party["name_short"] == "none" else str(pm[0]["party_id"])
                member_ids = [
                    str(m["party_id"]) for m in membership
                    if party(cid, m["party_id"])["name_short"] != "none"
                ]
                if pm_id is None:
                    diagnostics["nonpartisan_pm_cabinets"] += 1
                if pm[0]["defector"]:
                    diagnostics["source_pm_defector_flags"] += 1
            normalized_cabinets.append({
                "cabinet_id": str(row["id"]), "start": row["start_date"],
                "end_exclusive": cabinets[index + 1]["start_date"] if index + 1 < len(cabinets) else UPPER,
                "kind": kind, "pm_party_id": pm_id, "members": member_ids,
                "formation_election_id": link,
            })
        histories.append({
            "country_iso3": code, "segment_id": f"parlgov-postwar-{code}",
            "start": start, "end_exclusive": UPPER,
            "coverage_reviewed": True, "initial_spell_start_known": False,
            "elections": normalized_elections, "cabinets": normalized_cabinets,
        })
        audit["country_counts"][code] = {
            "source_elections": len(elections), "source_cabinets": len(cabinets),
            "first_election": elections[0]["date"], "last_election": elections[-1]["date"],
        }
    audit["diagnostics"] = dict(sorted(diagnostics.items()))
    return histories, audit


def main(argv: list[str] | None = None) -> int:
    """Verify source, normalize and build a reproducible pilot panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--wdi-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    checked_bytes(args.database, DATABASE_SHA256)
    connection = sqlite3.connect(
        args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    )
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        histories, source_audit = normalize(connection)
    finally:
        connection.close()
    checked_bytes(args.database, DATABASE_SHA256)
    payload = {
        "schema_version": 1, "source": "ParlGov source-defined pilot",
        "release": RELEASE, "review_note": (
            "Exact source IDs only; postwar predecessor chains checked. "
            "Cabinet dates and democratic coverage follow ParlGov coding; "
            "no independent historical validation, alliance crosswalk or final REPDEM cohort."
        ),
        "party_lineage_reviewed": True, "date_alignment_reviewed": True,
        "histories": histories, "annual_macro": macro_rows(args.wdi_dir),
    }
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    rows = build_panel(payload)
    write_outputs(payload, rows, args.output, hashlib.sha256(raw).hexdigest(), 1952, 2025)
    (args.output / "normalized.json").write_bytes(raw)
    source_audit.update({
        "database_sha256": DATABASE_SHA256, "release": RELEASE,
        "macro_vintage": WDI_VINTAGE if args.wdi_dir else None,
        "macro_source_hashes": WDI_FILES if args.wdi_dir else {},
        "independent_country_history_review": False,
        "final_repdem_cohort": False,
        "normalized_sha256": hashlib.sha256(raw).hexdigest(),
    })
    (args.output / "source-audit.json").write_text(
        json.dumps(source_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
