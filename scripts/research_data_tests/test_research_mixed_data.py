"""Offline tests of the mixed-source boundary and external reference verification."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import research_mixed_data as mixed


class MixedDataTests(unittest.TestCase):
    def test_real_contracts_preserve_external_destinations_and_pins(self) -> None:
        expected = {
            "long-horizon-stock-risk": ["shiller-sp-composite-monthly/raw/data.csv"],
            "rent-or-buy-us": [
                "sp-corelogic-case-shiller-datahub/raw/cities-month-NSA.csv",
                "sp-corelogic-case-shiller-datahub/raw/national-month.csv",
                "freddie-mac-pmms-fred/raw/MORTGAGE30US.csv",
                "damodaran-historical-returns/raw/histretSP.xls",
            ],
            "us-germany-gdp-gap": ["shiller/data.csv"],
        }
        for project, paths in expected.items():
            with self.subTest(project=project):
                inputs = mixed.select_external(mixed.ROOT, project)
                actual = [item.destination.relative_to(mixed.ROOT / project / "data").as_posix() for item in inputs]
                self.assertCountEqual(actual, paths)
                pins = []
                for name in mixed.EXTERNAL_PROJECTS[project]:
                    doc = json.loads((mixed.ROOT / "data_sources" / f"{name}.json").read_bytes())
                    pins.extend((entry["url"], entry["bytes"], entry["sha256"]) for entry in doc["files"])
                self.assertCountEqual([(item.url, item.size, item.sha256) for item in inputs], pins)

    def test_external_opt_in_and_fail_closed_verification(self) -> None:
        project = "long-horizon-stock-risk"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "data_sources"
            sources.mkdir()
            path = sources / f"{mixed.SHILLER}.json"
            doc = json.loads((mixed.ROOT / "data_sources" / path.name).read_bytes())
            body = b"example,1\n"
            doc["files"][0]["bytes"] = len(body)
            doc["files"][0]["sha256"] = hashlib.sha256(body).hexdigest()
            path.write_text(json.dumps(doc), encoding="utf-8")
            (item,) = mixed.select_external(root, project)
            with patch.object(mixed, "download") as fetch:
                with self.assertRaises(mixed.ExternalInputError):
                    mixed.resolve_external(root, project)
                fetch.assert_not_called()
                self.assertFalse(item.destination.exists())
                fetch.return_value = b"corrupt"
                with self.assertRaises(mixed.ExternalInputError):
                    mixed.resolve_external(root, project, allow_download=True)
                self.assertFalse(item.destination.exists())
                fetch.return_value = body
                self.assertEqual(mixed.resolve_external(root, project, allow_download=True), 1)
                self.assertEqual(item.destination.read_bytes(), body)
                fetch.reset_mock()
                self.assertEqual(mixed.resolve_external(root, project), 0)
                fetch.assert_not_called()
                item.destination.write_bytes(b"corrupt")
                with self.assertRaises(mixed.ExternalInputError):
                    mixed.resolve_external(root, project, allow_download=True)
                fetch.assert_not_called()
                self.assertEqual(item.destination.read_bytes(), b"corrupt")
            doc["files"][0]["url"] = "https://example.invalid/other.csv"
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(mixed.ExternalInputError):
                mixed.select_external(root, project)

    def test_canonical_failure_does_not_download_external_inputs(self) -> None:
        with (
            patch.object(mixed.subprocess, "run") as run,
            patch.object(mixed, "resolve_external") as resolve,
        ):
            run.return_value.returncode = 1
            self.assertEqual(mixed.main(["rent-or-buy-us", "--backend", "registry", "--fetch-external"]), 1)
            resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
