"""Synthetic tests for electoral history, outcomes, and temporal joins."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_panel import build_panel, main, write_outputs


def election(identifier: str, when: str, vote: float | None = 40.0,
             seat: float | None = 50.0, comparable: bool = True) -> dict[str, Any]:
    """Synthetic election; missing party observations are never zero-filled."""
    return {"election_id": identifier, "date": when, "type": "national-lower-house",
            "results": [{"party_id": "A", "vote_share": vote, "seat_share": seat,
                         "comparable": comparable}]}


def cabinet(identifier: str, start: str, end: str, pm: str | None,
            link: str | None = None, kind: str = "substantive",
            members: list[str] | None = None) -> dict[str, Any]:
    """Synthetic reviewed episode; default membership is the PM party."""
    return {"cabinet_id": identifier, "start": start, "end_exclusive": end,
            "kind": kind, "pm_party_id": pm,
            "members": members if members is not None else ([pm] if pm else None),
            "formation_election_id": link}


def fixture() -> dict[str, Any]:
    """Known party A spell before study entry, then coalition exit and return.

    Country AAA is a synthetic ISO-shaped identifier, not empirical data.
    The initial history is deliberately earlier than the target cohort.
    """
    return {
        "schema_version": 1, "source": "synthetic fixture", "release": "test-v1",
        "review_note": "Synthetic histories only; not observed elections",
        "party_lineage_reviewed": True, "date_alignment_reviewed": True,
        "histories": [{
            "country_iso3": "AAA", "segment_id": "history-1",
            "start": "1948-01-01", "end_exclusive": "1961-01-01",
            "coverage_reviewed": True, "initial_spell_start_known": True,
            "elections": [
                election("e1", "1950-06-01", 45.0, 60.0),
                election("e2", "1954-06-01", 41.0, 54.0),
                election("e3", "1958-06-01", 30.0, 35.0),
                election("e4", "1960-06-01", None, 20.0),
            ],
            "cabinets": [
                cabinet("c1", "1948-01-01", "1950-06-02", "A"),
                cabinet("c2", "1950-06-02", "1952-01-01", "A", "e1"),
                cabinet("c3", "1952-01-01", "1954-05-01", "A", members=["A", "B"]),
                cabinet("c4", "1954-05-01", "1954-07-01", "A", kind="caretaker"),
                cabinet("c5", "1954-07-01", "1958-06-01", "A", "e2"),
                cabinet("c6", "1958-06-01", "1960-06-02", "B", "e3",
                        members=["A", "B"]),
                cabinet("c7", "1960-06-02", "1961-01-01", "A", "e4"),
            ],
        }],
        "annual_macro": [
            {"country_iso3": "AAA", "year": 1952, "real_gdp": 100.0,
             "population": 10.0, "vintage": "fixture-v1"},
            {"country_iso3": "AAA", "year": 1953, "real_gdp": 110.0,
             "population": 11.0, "vintage": "fixture-v1"},
            {"country_iso3": "AAA", "year": 1954, "real_gdp": 9999.0,
             "population": 11.0, "vintage": "fixture-v1"},
        ],
    }


class PanelTests(unittest.TestCase):
    def test_tenure_before_target_and_caretaker(self) -> None:
        first, second, third = build_panel(fixture())
        self.assertEqual([r.election_id for r in (first, second, third)], ["e2", "e3", "e4"])
        self.assertEqual(first.prior_incumbent_elections, 1)
        self.assertEqual(first.spell_start, "1948-01-01")
        self.assertTrue(first.pre_election_caretaker)
        self.assertEqual(first.incumbent_pm_party_id, "A")
        self.assertEqual(first.retained_pm_party, 1)
        self.assertAlmostEqual(first.vote_share_change_pp, -4.0)
        self.assertAlmostEqual(first.seat_share_change_pp, -6.0)
        self.assertEqual(second.prior_incumbent_elections, 2)
        self.assertEqual(second.post_cabinet_id, "c6")
        self.assertEqual(second.retained_pm_party, 0)
        self.assertEqual(second.retained_cabinet_membership, 1)
        self.assertEqual(third.incumbent_pm_party_id, "B")
        self.assertEqual(third.prior_incumbent_elections, 0)
        self.assertIsNone(third.vote_share_change_pp)

    def test_election_year_macro_excluded(self) -> None:
        row = build_panel(fixture())[0]
        self.assertEqual(row.macro_year, 1953)
        self.assertAlmostEqual(row.real_gdp_growth_pct, 10.0)
        self.assertAlmostEqual(row.real_gdp_per_capita_growth_pct, 0.0)
        self.assertEqual(row.macro_status, "complete")

    def test_vintage_and_missing_year(self) -> None:
        data = fixture()
        data["annual_macro"][1]["vintage"] = "different"
        row = build_panel(data)[0]
        self.assertIsNone(row.real_gdp_growth_pct)
        self.assertEqual(row.macro_status, "incompatible_vintage")
        data["annual_macro"].pop(1)
        self.assertEqual(build_panel(data)[0].macro_status, "missing_year")

    def test_left_censor_resolves_only_after_known_change(self) -> None:
        data = fixture()
        data["histories"][0]["initial_spell_start_known"] = False
        a, b, c = build_panel(data)
        for row in (a, b):
            self.assertTrue(row.tenure_left_censored)
            self.assertIsNone(row.prior_incumbent_elections)
            self.assertIsNone(row.tenure_years)
        self.assertFalse(c.tenure_left_censored)
        self.assertEqual(c.prior_incumbent_elections, 0)

    def test_unknown_interval_breaks_observed_continuity(self) -> None:
        data = fixture()
        cs = data["histories"][0]["cabinets"]
        cs[2] = cabinet("gap", "1952-01-01", "1954-05-01", None, kind="unknown")
        a, b, c = build_panel(data)
        self.assertEqual(a.outcome_status, "incumbent_unavailable")
        self.assertIsNone(a.retained_pm_party)
        self.assertTrue(b.tenure_left_censored)
        self.assertIsNone(b.prior_incumbent_elections)
        self.assertEqual(c.prior_incumbent_elections, 0)

    def test_no_formation_before_next_election_is_missing_not_loss(self) -> None:
        data = fixture()
        cs = data["histories"][0]["cabinets"]
        cs[4] = cabinet("c5", "1954-07-01", "1958-06-01", "A", kind="caretaker")
        row = build_panel(data)[0]
        self.assertEqual(row.outcome_status, "formation_unresolved")
        self.assertIsNone(row.retained_pm_party)

    def test_unlinked_first_formation_cannot_be_skipped(self) -> None:
        data = fixture()
        data["histories"][0]["cabinets"][4]["formation_election_id"] = None
        row = build_panel(data)[0]
        self.assertEqual(row.outcome_status, "formation_link_unreviewed")
        self.assertIsNone(row.retained_pm_party)

    def test_missing_or_unreviewed_party_share_is_not_zero(self) -> None:
        data = fixture()
        data["histories"][0]["elections"][1]["results"][0]["vote_share"] = None
        row = build_panel(data)[0]
        self.assertIsNone(row.vote_share_change_pp)
        self.assertEqual(row.seat_share_change_pp, -6.0)
        data["histories"][0]["elections"][1]["results"][0]["comparable"] = False
        self.assertIsNone(build_panel(data)[0].seat_share_change_pp)
        data["histories"][0]["elections"][1]["results"] = []
        self.assertIsNone(build_panel(data)[0].vote_share_change_pp)

    def test_reject_duplicate_keys_gaps_and_unreviewed_history(self) -> None:
        for mutation, message in (
            (lambda d: d["annual_macro"].append(copy.deepcopy(d["annual_macro"][0])),
             "Duplicate country/year"),
            (lambda d: d["histories"][0]["elections"].append(
                election("different", "1950-06-01")), "Duplicate election"),
            (lambda d: d["histories"][0]["cabinets"][0].update(
                end_exclusive="1950-05-01"), "gap/overlap"),
            (lambda d: d["histories"][0].update(coverage_reviewed=False), "coverage must be reviewed"),
            (lambda d: d.update(party_lineage_reviewed=False), "Review party lineage"),
            (lambda d: d["histories"][0]["elections"][0].update(type="european-parliament"),
             "national lower-house"),
        ):
            with self.subTest(message=message):
                data = fixture()
                mutation(data)
                with self.assertRaisesRegex(ValueError, message):
                    build_panel(data)

    def test_no_pre_election_at_coverage_boundary(self) -> None:
        data = fixture()
        data["histories"][0]["elections"].insert(0, election("boundary", "1948-01-01"))
        first = build_panel(data, first_year=1948)[0]
        self.assertIsNone(first.incumbent_pm_party_id)
        self.assertIsNone(first.retained_pm_party)

    def test_audit_and_immutable_output(self) -> None:
        data = fixture()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / "synthetic.json"
            raw = json.dumps(data).encode()
            source.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            output = root / "result"
            self.assertEqual(main(["--input", str(source), "--sha256", sha,
                                   "--output", str(output)]), 0)
            audit = json.loads((output / "audit.json").read_text())
            self.assertEqual(audit["row_count"], 3)
            self.assertEqual(audit["complete_primary_rows"], 1)
            self.assertFalse(audit["upstream_bytes_verified_by_this_tool"])
            self.assertFalse(audit["real_time_release_dates_verified"])
            self.assertEqual(audit["panel_sha256"],
                             hashlib.sha256((output / "panel.csv").read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                write_outputs(data, build_panel(data), output, sha, 1952, 2025)
            with self.assertRaises(SystemExit):
                main(["--input", str(source), "--sha256", "0" * 64,
                      "--output", str(root / "bad")])
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
