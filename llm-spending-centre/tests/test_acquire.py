"""Offline tests of the acquisition contract using invented CSV fixtures."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from acquire import acquire, inspect_csv, verify


class AcquireTests(unittest.TestCase):
    def test_hash_verification(self) -> None:
        body = b"model,score\na,1\n"
        md5 = hashlib.md5(body, usedforsecurity=False).hexdigest()
        self.assertEqual(verify(body, md5), hashlib.sha256(body).hexdigest())
        with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
            verify(body, "0" * 32)

    def test_empty_data(self) -> None:
        with self.assertRaises(ValueError):
            verify(b"")

    def test_cache_avoids_network(self) -> None:
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "scores.csv"
            destination.write_bytes(b"fixture")
            with (
                patch("acquire.verify", return_value="verified"),
                patch("acquire.urllib.request.urlopen") as opener,
            ):
                self.assertEqual(acquire(destination), b"fixture")
                opener.assert_not_called()

    def test_rectangular_and_missing_cells(self) -> None:
        report = inspect_csv(b"model,score\na,1\nb,\n")
        self.assertTrue(report["rectangular"])
        self.assertFalse(report["header_verified"])
        self.assertEqual(report["records_after_first"], 2)
        self.assertEqual(report["blank_or_absent_cells_by_column"], [0, 1])

    def test_ragged_and_duplicate_header(self) -> None:
        report = inspect_csv(b"model,score,score\na,1\nb,2,3\n")
        self.assertFalse(report["rectangular"])
        self.assertEqual(report["duplicate_candidate_header_fields"], ["score"])
        self.assertEqual(report["record_width_counts"], {"2": 1, "3": 1})

    def test_bom_semicolon_and_quoted_field(self) -> None:
        report = inspect_csv(
            '\ufeffmodel;score\n"a;name";1\n'.encode("utf-8")
        )
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(report["candidate_header"], ["model", "score"])


if __name__ == "__main__":
    unittest.main()
