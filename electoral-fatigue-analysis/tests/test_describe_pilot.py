"""Deterministic checks of descriptive estimates, missingness and evidence pins."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import describe_pilot as analysis


def row(identifier: str, *, year: int = 2000, tenure: int | None = 0,
        retained: int | None = 1, membership: int | None = 1,
        vote: float | None = -2.0, seat: float | None = -4.0,
        gdp: float | None = 3.0, country: str = "AAA") -> analysis.ElectionRow:
    """Synthetic election; not an observed source election."""
    return analysis.ElectionRow(country, identifier, date(year, 1, 1), tenure,
                                retained, membership, vote, seat, gdp)


class DescriptiveTests(unittest.TestCase):
    def test_wilson_known_counts_and_empty_groups(self) -> None:
        lower, upper = analysis.wilson(5, 10)
        self.assertAlmostEqual(lower, 0.2365930905, places=8)
        self.assertAlmostEqual(upper, 0.7634069095, places=8)
        self.assertEqual(analysis.wilson(0, 0), (None, None))
        with self.assertRaises(ValueError):
            analysis.wilson(2, 1)

    def test_outcome_denominators_are_distinct(self) -> None:
        result = analysis.summarize_group([
            row("1"), row("2", retained=0, membership=1, vote=None),
            row("3", retained=None, membership=None, seat=None),
        ])
        self.assertEqual(result["elections"], 3)
        self.assertEqual(result["retention_n"], 2)
        self.assertEqual(result["retained"], 1)
        self.assertEqual(result["retention_rate"], 0.5)
        self.assertEqual(result["membership_retained"], 2)
        self.assertEqual(result["vote_change_n"], 2)
        self.assertEqual(result["seat_change_n"], 2)

    def test_strict_growth_threshold_and_left_censoring(self) -> None:
        report = analysis.describe([
            row("1", gdp=2.0), row("2", gdp=None, retained=0),
            row("3", tenure=None), row("4", tenure=3, year=1980),
            row("5", tenure=8, retained=0, country="BBB"),
        ])
        groups = {(g["sample"], g["era"], g["prior_elections"]): g
                  for g in report["tenure_groups"]}
        self.assertEqual(groups["all", "all", "0"]["retention_n"], 2)
        self.assertEqual(groups["gdp_observed", "all", "0"]["retention_n"], 1)
        self.assertEqual(groups["gdp_gt_2", "all", "0"]["retention_n"], 0)
        self.assertIsNone(groups["gdp_gt_2", "all", "0"]["retention_rate"])
        self.assertEqual(groups["all", "pre1990", "3+"]["retained"], 1)
        self.assertEqual(groups["all", "post1990", "3+"]["retained"], 0)
        self.assertEqual(report["coverage"]["known_tenure"], 4)
        self.assertEqual(report["coverage"]["complete_gdp_model"], 3)

    def make_panel(self, path: Path) -> None:
        """Create a valid synthetic panel with distinct missingness patterns."""
        rows = [
            {"country_iso3": "AAA", "election_id": "1", "election_date": "2000-01-01",
             "prior_incumbent_elections": "0", "retained_pm_party": "1",
             "retained_cabinet_membership": "1", "vote_share_change_pp": "-2",
             "seat_share_change_pp": "", "real_gdp_growth_pct": "3",
             "era_post_1990": "1", "macro_year": "1999", "tenure_status": "known"},
            {"country_iso3": "AAA", "election_id": "2", "election_date": "2004-01-01",
             "prior_incumbent_elections": "", "retained_pm_party": "",
             "retained_cabinet_membership": "", "vote_share_change_pp": "",
             "seat_share_change_pp": "", "real_gdp_growth_pct": "",
             "era_post_1990": "1", "macro_year": "2003", "tenure_status": "left_censored"},
        ]
        analysis.write_csv(path, rows)

    def test_reject_duplicate_and_unlagged_rows(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "panel.csv"
            self.make_panel(path)
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            analysis.write_csv(path, rows + rows[:1])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                analysis.parse_rows(path)
            rows[0]["macro_year"] = "2000"
            analysis.write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "not lagged"):
                analysis.parse_rows(path)

    def test_provenance_and_audit_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            self.make_panel(directory / "panel.csv")
            normalized = b'{"fixture":true}\n'
            (directory / "normalized.json").write_bytes(normalized)
            digest = hashlib.sha256(normalized).hexdigest()
            audit = {"panel_sha256": analysis.file_hash(directory / "panel.csv"),
                     "normalized_input_sha256": digest, "row_count": 2,
                     "complete_primary_rows": 1, "vote_change_observed": 1,
                     "seat_change_observed": 0, "countries": {"AAA": 2}}
            (directory / "audit.json").write_text(json.dumps(audit))
            (directory / "source-audit.json").write_text(json.dumps({
                "database_sha256": analysis.DATABASE_SHA256,
                "macro_source_hashes": analysis.WDI_FILES,
                "normalized_sha256": digest,
            }))
            (directory / "registry-commit.txt").write_text(analysis.REGISTRY_COMMIT)
            (directory / "companion-commit.txt").write_text("a" * 40)
            report = analysis.run(directory, directory / "results")
            self.assertEqual(report["coverage"]["complete_gdp_model"], 1)
            self.assertTrue((directory / "results" / "tenure_groups.csv").is_file())
            audit["complete_primary_rows"] = 2
            (directory / "audit.json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "Pilot coverage mismatch"):
                analysis.run(directory, directory / "bad")
            self.assertFalse((directory / "bad").exists())


if __name__ == "__main__":
    unittest.main()
