"""Tests for source-specific normalization using small relational fixtures."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import normalize_parlgov as adapter
from build_panel import build_panel


def fixture() -> sqlite3.Connection:
    """Construct the observed source table shapes, not empirical observations."""
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE info_id (id INTEGER, table_variable TEXT, short TEXT);
        INSERT INTO info_id VALUES (13,'election_type','parliament'),(1,'election_type','ep');
        CREATE TABLE country (id INTEGER, name_short TEXT);
        INSERT INTO country VALUES (1,'AAA'),(2,'CHE');
        CREATE TABLE party (id INTEGER,country_id INTEGER,name_short TEXT,family_id INTEGER);
        INSERT INTO party VALUES (1,1,'A',11),(2,1,'B',26),(3,1,'none',12);
        CREATE TABLE election (id INTEGER,country_id INTEGER,type_id INTEGER,
            date TEXT,seats_total INTEGER,previous_parliament_election_id INTEGER);
        INSERT INTO election VALUES
            (1,1,13,'1950-06-01',100,NULL),
            (2,1,13,'1954-06-01',100,1),
            (3,1,13,'1958-06-01',100,2),
            (4,1,1,'1956-06-01',50,NULL);
        CREATE TABLE election_result (id INTEGER,election_id INTEGER,party_id INTEGER,
            alliance_id INTEGER,vote_share REAL,seats INTEGER,data_json TEXT);
        INSERT INTO election_result VALUES
            (11,1,1,NULL,50,60,NULL),(12,1,2,NULL,40,40,NULL),
            (21,2,1,NULL,45,55,NULL),(22,2,2,NULL,45,45,NULL),
            (31,3,1,32,35,35,NULL),(32,3,2,NULL,50,65,NULL);
        CREATE TABLE cabinet (id INTEGER,country_id INTEGER,start_date TEXT,
            caretaker INTEGER,previous_cabinet_id INTEGER,previous_parliament_election_id INTEGER);
        INSERT INTO cabinet VALUES
            (1,1,'1950-06-02',0,NULL,1),
            (2,1,'1952-01-01',0,1,1),
            (3,1,'1954-06-01',0,2,2),
            (4,1,'1958-06-01',0,3,3);
        CREATE TABLE cabinet_party (cabinet_id INTEGER,party_id INTEGER,pm INTEGER,defector INTEGER);
        INSERT INTO cabinet_party VALUES (1,2,1,0),(2,1,1,0),
            (3,1,1,0),(3,2,0,0),(4,2,1,0),(4,1,0,0);
    """)
    return db


def payload(histories: list[dict]) -> dict:
    """Supply explicit fixture provenance to the common panel builder."""
    return {"schema_version": 1, "source": "synthetic",
            "release": "fixture", "review_note": "fixture",
            "party_lineage_reviewed": True, "date_alignment_reviewed": True,
            "histories": histories, "annual_macro": []}


class NormalizationTests(unittest.TestCase):
    def test_base_tables_and_alliance_missingness(self) -> None:
        with fixture() as db:
            histories, audit = adapter.normalize(db)
            self.assertEqual(len(histories), 1)
            history = histories[0]
            self.assertEqual(len(history["elections"]), 3)
            self.assertEqual(history["cabinets"][0]["kind"], "unknown")
            self.assertFalse(history["initial_spell_start_known"])
            self.assertIn("CHE", audit["excluded_countries"])
            self.assertEqual(audit["diagnostics"]["noncomparable_party_result_rows"], 2)
            a, b = build_panel(payload(histories))
            self.assertEqual(a.incumbent_pm_party_id, "1")
            self.assertEqual(a.retained_pm_party, 1)
            self.assertEqual(a.retained_cabinet_membership, 1)
            self.assertEqual(a.prior_incumbent_elections, 0)
            self.assertAlmostEqual(a.vote_share_change_pp, -5)
            self.assertEqual(b.retained_pm_party, 0)
            self.assertEqual(b.retained_cabinet_membership, 1)
            self.assertIsNone(b.vote_share_change_pp)

    def test_nonpartisan_and_unknown_are_not_equal(self) -> None:
        with fixture() as db:
            db.execute("UPDATE cabinet_party SET party_id=3 WHERE cabinet_id=2")
            histories, audit = adapter.normalize(db)
            self.assertIsNone(histories[0]["cabinets"][2]["pm_party_id"])
            self.assertEqual(histories[0]["cabinets"][2]["kind"], "substantive")
            self.assertEqual(audit["diagnostics"]["nonpartisan_pm_cabinets"], 1)
            db.execute("UPDATE cabinet_party SET pm=0 WHERE cabinet_id=2")
            histories, _ = adapter.normalize(db)
            self.assertEqual(histories[0]["cabinets"][2]["kind"], "unknown")
            self.assertIsNone(histories[0]["cabinets"][2]["members"])

    def test_duplicate_membership_and_broken_chain_rejected(self) -> None:
        with fixture() as db:
            db.execute("INSERT INTO cabinet_party VALUES (2,1,1,0)")
            with self.assertRaisesRegex(ValueError, "duplicate raw cabinet membership"):
                adapter.normalize(db)
            db.execute("DELETE FROM cabinet_party WHERE rowid=(SELECT MAX(rowid) FROM cabinet_party)")
            db.execute("UPDATE election SET previous_parliament_election_id=99 WHERE id=3")
            with self.assertRaisesRegex(ValueError, "Broken previous_parliament"):
                adapter.normalize(db)

    def test_nested_alliance_is_not_comparable(self) -> None:
        with fixture() as db:
            db.execute("UPDATE election_result SET data_json=? WHERE id=21",
                       (json.dumps({"alliance_alliance_id": 22}),))
            histories, audit = adapter.normalize(db)
            self.assertEqual(audit["diagnostics"]["nested_alliance_result_rows"], 1)
            self.assertFalse(histories[0]["elections"][1]["results"][0]["comparable"])

    def test_wdi_checksum_and_exact_year_join(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            hashes = {}
            for indicator, value in (("NY.GDP.MKTP.KD", 100), ("SP.POP.TOTL", 10)):
                raw = json.dumps([{"page": 1, "pages": 1}, [{
                    "countryiso3code": "AAA", "date": "2000",
                    "indicator": {"id": indicator}, "value": value,
                }]]).encode()
                (directory / f"{indicator}.page-1.json").write_bytes(raw)
                hashes[indicator] = (hashlib.sha256(raw).hexdigest(),)
            with patch.object(adapter, "WDI_FILES", hashes):
                rows = adapter.macro_rows(directory)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["real_gdp"], 100)
                self.assertEqual(rows[0]["population"], 10)
                (directory / "SP.POP.TOTL.page-1.json").write_bytes(b"[]")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    adapter.macro_rows(directory)


if __name__ == "__main__":
    unittest.main()
