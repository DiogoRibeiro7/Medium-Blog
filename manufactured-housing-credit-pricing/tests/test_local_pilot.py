"""Offline checks for explicit archived-vintage and local integrity handling."""

import csv
import io
import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import patch

from acquire import sha256_file
from analysis import analyze
from local_pilot import ARCHIVED_URL, LocalInput, local_run
from test_pilot import record


class LocalPilotTests(unittest.TestCase):
    def test_hash_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.zip"
            path.write_bytes(b"fixture")
            source = LocalInput(path, sha256_file(path), date(2025, 3, 1))
            receipt = source.receipt(url=ARCHIVED_URL, release="fixture", max_bytes=100)
            self.assertEqual(receipt["sha256"], sha256_file(path))
            self.assertNotIn(str(path), str(receipt))
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                source.receipt(url=ARCHIVED_URL, release="fixture", max_bytes=100)

    def test_alternate_member_and_delimiter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archived.zip"
            rows = [
                record(construction_method="1"),
                record(),
                record(manufactured_home_secured_property_type="1"),
            ]
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            with zipfile.ZipFile(path, "w") as zipped:
                zipped.writestr("reviewed.csv", stream.getvalue())
            result = analyze(path, {}, archive_member="reviewed.csv", archive_delimiter=",",
                             source_scope="Archived dynamic fixture")
            self.assertEqual(result["source_scope"], "Archived dynamic fixture")
            self.assertEqual(result["population_flow"]["national_input_records"], 3)
            self.assertEqual(result["population_flow"]["input_records"], 2)
            with self.assertRaisesRegex(ValueError, "Expected exactly one"):
                analyze(path, {}, archive_member="wrong.csv", archive_delimiter=",")

    def test_no_implicit_vintage_or_approval(self) -> None:
        lar = LocalInput(Path("lar.zip"), "0" * 64, date(2025, 3, 1))
        lenders = LocalInput(Path("lenders.xlsx"), "0" * 64, date(2025, 3, 1))
        with self.assertRaisesRegex(ValueError, "Operator review"):
            local_run(lar, lenders, lar_source="datalumos-dynamic", member="a",
                      format_name="pipe", output=Path("results"), reviewed=False)
        with self.assertRaisesRegex(ValueError, "Static source requires"):
            local_run(lar, lenders, lar_source="official-static", member="a",
                      format_name="pipe", output=Path("results"), reviewed=True)

    def test_dynamic_provenance_and_coverage_guard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lar_path, lender_path = root / "lar.zip", root / "lenders.xlsx"
            lar_path.write_bytes(b"mocked archive")
            lender_path.write_bytes(b"mocked workbook")
            lar = LocalInput(lar_path, sha256_file(lar_path), date(2025, 3, 1))
            lenders = LocalInput(lender_path, sha256_file(lender_path), date(2025, 3, 1))
            output = root / "results"
            with (
                patch("local_pilot.lar_header"),
                patch("local_pilot.validate_file"),
                patch("local_pilot.load_lenders", return_value={}),
                patch("local_pilot.analyze") as analysis,
            ):
                analysis.return_value = {"population_flow": {
                    "national_input_records": 100, "input_records": 10
                }}
                with self.assertRaisesRegex(ValueError, "full national"):
                    local_run(lar, lenders, lar_source="datalumos-dynamic", member="lar.txt",
                              format_name="pipe", output=output, reviewed=True)
                self.assertFalse(output.exists())
                analysis.return_value = {"population_flow": {
                    "national_input_records": 12_000_000, "input_records": 200_000
                }}
                result = local_run(
                    lar, lenders, lar_source="datalumos-dynamic", member="lar.txt",
                    format_name="pipe", output=output, reviewed=True,
                )
                self.assertEqual(result["source_variant"], "datalumos-dynamic")
                self.assertIn("E234943V1", analysis.call_args.kwargs["source_scope"])
                self.assertTrue((output / "source-receipts.json").is_file())


if __name__ == "__main__":
    unittest.main()
