"""Deterministic offline tests for acquisition and population definitions."""

import csv
import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from openpyxl import Workbook

from acquire import LAR_FIELDS, LAR_MEMBER, SOURCES, acquire, lar_header, receipt_path, sha256_file
from analysis import Lender, analyze, hhi, load_lenders, number

A = "A" * 20
B = "B" * 20
C = "C" * 20


def record(**changes: str) -> dict[str, str]:
    row = dict.fromkeys(LAR_FIELDS, "NA")
    row.update({
        "activity_year": "2019", "lei": A, "action_taken": "1",
        "construction_method": "2", "loan_purpose": "1", "occupancy_type": "1",
        "lien_status": "1", "total_units": "1", "reverse_mortgage": "2",
        "business_or_commercial_purpose": "2", "open-end_line_of_credit": "2",
        "manufactured_home_secured_property_type": "2",
        "manufactured_home_land_property_interest": "1",
        "interest_rate": "8", "rate_spread": "4", "income": "52",
        "loan_amount": "60000", "loan_term": "240",
    })
    row.update(changes)
    return row


def write_lar(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_archive(path: Path, rows: list[dict[str, str]]) -> None:
    """Create the exact static-release layout without any real borrower data."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]), delimiter="|")
    writer.writeheader()
    writer.writerows(rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(LAR_MEMBER, stream.getvalue())


class PilotTests(unittest.TestCase):
    def test_static_archive_matches_csv_and_filters_site_built(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "national.zip"
            fixture = root / "manufactured.csv"
            rows = [
                record(),
                record(manufactured_home_secured_property_type="1", interest_rate="5"),
                record(action_taken="3"),
            ]
            write_lar(fixture, rows)
            write_archive(path, [record(construction_method="1", interest_rate="99"), *rows])
            observed = analyze(path, {})
            expected = analyze(fixture, {})
            self.assertEqual(observed["population_flow"]["national_input_records"], 4)
            self.assertEqual(observed["population_flow"]["input_records"], 3)
            for key in ("primary_by_collateral", "broad_purchase_originations",
                        "direct_landowners_by_collateral", "primary_chattel_concentration"):
                self.assertEqual(observed[key], expected[key])

    def test_archive_rejects_missing_member_and_invalid_zip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lar.zip"
            with zipfile.ZipFile(path, "w") as zipped:
                zipped.writestr("unexpected.txt", "not the LAR")
            with self.assertRaisesRegex(ValueError, "Expected exactly one"):
                lar_header(path)
            path.write_bytes(b"not a zip")
            with self.assertRaises(zipfile.BadZipFile):
                lar_header(path)

    def test_numeric_and_hhi(self) -> None:
        self.assertIsNone(number("Exempt"))
        self.assertIsNone(number("NaN"))
        self.assertEqual(number("-0.4"), -0.4)
        self.assertEqual(number("0"), 0)
        self.assertEqual(hhi(Counter({"a": 1, "b": 1})), 5000)
        self.assertIsNone(hhi(Counter()))

    def test_population_and_parent_concentration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lar.csv"
            write_lar(path, [
                record(), record(lei=B, interest_rate="10"),
                record(lei=C, interest_rate="NA"),
                record(action_taken="3", interest_rate="99"),
                record(action_taken="2"), record(action_taken="4"),
                record(action_taken="6"), record(reverse_mortgage="1"),
                record(reverse_mortgage="1111"),
                record(manufactured_home_secured_property_type="1", interest_rate="5"),
                record(manufactured_home_secured_property_type="1111"),
                record(loan_purpose="31"),
                record(manufactured_home_land_property_interest="3", lei=A),
            ])
            out = analyze(path, {A: Lender("Vanderbilt Mortgage", "17", ""),
                                 B: Lender("21st Mortgage Corp", "17", "")})
            group = out["primary_by_collateral"]["chattel"]
            self.assertEqual(group["originations"], 4)
            self.assertEqual(group["decided_applications"], 6)
            self.assertAlmostEqual(group["denial_fraction_decided"], 1 / 6)
            self.assertEqual(group["originated_numeric"]["interest_rate"], {"n": 3, "median": 8})
            self.assertEqual(out["direct_landowners_by_collateral"]["chattel"]["originations"], 3)
            self.assertEqual(out["primary_by_collateral"]["unknown_collateral"]["originations"], 1)
            c = out["primary_chattel_concentration"]
            self.assertEqual(c["filer_hhi"], 3750)
            self.assertEqual(c["estimated_org_with_filer_fallback_hhi"], 6250)
            self.assertEqual(c["org_match_fraction"], .75)
            self.assertEqual(c["candidate_name_matches_not_verified_ownership"]["vanderbilt_candidate"]["originations"], 2)

    def test_wrong_year_and_header_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lar.csv"
            write_lar(path, [record(activity_year="2020")])
            with self.assertRaisesRegex(ValueError, "Unexpected year"):
                analyze(path, {})
            path.write_text("html,not,data\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected LAR header"):
                lar_header(path)

    def test_cache_integrity_and_offline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            source = SOURCES[0]
            with self.assertRaises(FileNotFoundError):
                acquire(cache, source)
            path = cache / source.filename
            write_archive(path, [record()])
            receipt = {"filename": source.filename, "url": source.url,
                       "advertised_release": source.release, "bytes": path.stat().st_size,
                       "sha256": sha256_file(path)}
            receipt_path(cache, source).write_text(json.dumps(receipt), encoding="utf-8")
            self.assertEqual(acquire(cache, source), receipt)
            path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity"):
                acquire(cache, source, live=True)

    def test_lender_year_and_duplicate_guard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lenders.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["YEAR", "LEI", "NAMET", "ORG", "NAMEOR"])
            sheet.append([2018, A, "Previous", 3, "Old"])
            sheet.append([2019, A, "Current", -20001, "Group"])
            sheet.append([2019, B, "Independent", 0, None])
            workbook.save(path)
            self.assertEqual(load_lenders(path)[A], Lender("Current", "-20001", "Group"))
            self.assertIsNone(load_lenders(path)[B].org)
            sheet.append([2019, A, "Duplicate", 4, "Group"])
            workbook.save(path)
            workbook.close()
            with self.assertRaisesRegex(ValueError, "Duplicate lender-year"):
                load_lenders(path)


if __name__ == "__main__":
    unittest.main()
