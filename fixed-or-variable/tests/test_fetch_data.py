"""Offline regression tests for restricted Euribor input retrieval."""

import hashlib
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_data as fd  # noqa: E402


class EuriborInput(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.raw = Path(directory.name) / "raw"
        self.path = self.raw / "euribor.csv"
        self.body = b"geo,item,2020-01\nEA,IRT_M12,1.0\n"
        self.digest = hashlib.sha256(self.body).hexdigest()

    def test_existing_verified_csv_requires_no_network(self) -> None:
        self.raw.mkdir()
        self.path.write_bytes(self.body)
        with (
            patch.object(fd, "RAW", self.raw),
            patch.object(fd, "EURIBOR_SHA256", self.digest),
            patch.object(fd, "euribor_text") as retrieve,
        ):
            self.assertEqual(fd.euribor_csv(), self.path)
            retrieve.assert_not_called()

    def test_corrupt_local_csv_fails_without_overwriting(self) -> None:
        self.raw.mkdir()
        self.path.write_bytes(b"corrupt")
        with (
            patch.object(fd, "RAW", self.raw),
            patch.object(fd, "EURIBOR_SHA256", self.digest),
            patch.object(fd, "euribor_text") as retrieve,
            self.assertRaisesRegex(SystemExit, "pinned digest"),
        ):
            fd.euribor_csv()
        retrieve.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"corrupt")

    def test_http_404_falls_back_to_same_dataset_and_verifies_digest(self) -> None:
        response = {
            "id": ["freq", "int_rt", "geo", "time"],
            "size": [1, 1, 1, 1],
            "dimension": {
                "freq": {"category": {"index": {"M": 0}}},
                "int_rt": {"category": {"index": {"IRT_M12": 0}}},
                "geo": {"category": {"index": {"EA": 0}}},
                "time": {"category": {"index": {"2020-01": 0}}},
            },
            "value": {"0": 1.0},
        }
        error = urllib.error.HTTPError("https://example.invalid", 404, "Not Found", {}, None)
        with (
            patch.object(fd, "RAW", self.raw),
            patch.object(fd, "EURIBOR_SHA256", self.digest),
            patch.object(fd, "download", side_effect=[error, response]) as retrieve,
        ):
            self.assertEqual(fd.euribor_csv(), self.path)
        self.assertEqual(self.path.read_bytes(), self.body)
        self.assertEqual(retrieve.call_count, 2)
        name, address = retrieve.call_args.args
        self.assertEqual(name, "euribor_sdmx")
        self.assertIn("M.IRT_M3+IRT_M6+IRT_M12.EA", address)
        self.assertIn(f"endPeriod={fd.mc.LAST}", address)

    def test_unverified_download_is_not_saved(self) -> None:
        with (
            patch.object(fd, "RAW", self.raw),
            patch.object(fd, "EURIBOR_SHA256", self.digest),
            patch.object(fd, "euribor_text", return_value="different vintage"),
            self.assertRaisesRegex(SystemExit, "pinned digest"),
        ):
            fd.euribor_csv()
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
