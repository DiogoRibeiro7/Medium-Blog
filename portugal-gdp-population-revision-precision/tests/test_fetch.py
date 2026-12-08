"""Offline regression tests for the separately pinned forecast."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch  # noqa: E402


class FrozenForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data" / "forecast.json"
        self.body = b'{"test": true}\n'
        self.addCleanup(patch.stopall)
        patch.object(fetch, "STUDY_PATH", self.path).start()
        patch.object(fetch, "STUDY_SIZE", len(self.body)).start()
        patch.object(fetch, "STUDY_SHA256", hashlib.sha256(self.body).hexdigest()).start()

    def test_offline_missing_forecast_never_contacts_source(self) -> None:
        with patch.object(fetch, "download") as download:
            self.assertEqual(fetch.fetch_study(), 1)
            download.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_existing_verified_forecast_is_reused(self) -> None:
        self.path.parent.mkdir()
        self.path.write_bytes(self.body)
        with patch.object(fetch, "download") as download:
            self.assertEqual(fetch.fetch_study(), 0)
            download.assert_not_called()

    def test_existing_corrupt_forecast_is_not_replaced(self) -> None:
        self.path.parent.mkdir()
        self.path.write_bytes(b"corrupt")
        with patch.object(fetch, "download") as download:
            self.assertEqual(fetch.fetch_study(allow_download=True), 1)
            download.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"corrupt")

    def test_explicit_download_verifies_before_publication(self) -> None:
        with patch.object(fetch, "download", return_value=b"wrong") as download:
            self.assertEqual(fetch.fetch_study(allow_download=True), 1)
            download.assert_called_once_with(fetch.STUDY_URL)
        self.assertFalse(self.path.exists())
        with patch.object(fetch, "download", return_value=self.body) as download:
            self.assertEqual(fetch.fetch_study(allow_download=True), 0)
            download.assert_called_once_with(fetch.STUDY_URL)
        self.assertEqual(self.path.read_bytes(), self.body)


if __name__ == "__main__":
    unittest.main()
