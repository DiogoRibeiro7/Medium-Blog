"""Tests for tagging article folders after a merge."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import tag_companions


class TagCompanionsTests(unittest.TestCase):
    def test_next_tag_counts_only_the_folders_own_tags(self) -> None:
        existing = ["portugal-gdp-v1", "portugal-gdp-v2", "portugal-gdp-extra-v7", "other-v3"]
        self.assertEqual(tag_companions.next_tag("portugal-gdp", existing), "portugal-gdp-v3")
        self.assertEqual(tag_companions.next_tag("new-folder", existing), "new-folder-v1")

    def test_changed_paths_map_to_listed_folders_and_contract_folders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data_sources").mkdir()
            (root / "data_sources" / "x.json").write_text(json.dumps({"folder": "study-b"}), encoding="utf-8")
            paths = [
                "study-a/analysis.py",
                "study-a/output.txt",
                "data_sources/x.json",
                "unlisted/analysis.py",
                "README.md",
            ]
            folders = tag_companions.changed_folders(paths, {"study-a", "study-b"}, root)
        self.assertEqual(folders, ["study-a", "study-b"])

    def test_every_listed_folder_comes_from_projects_yml(self) -> None:
        listed = tag_companions.listed_folders()
        self.assertIn("portugal-gdp-population-revision-precision", listed)


if __name__ == "__main__":
    unittest.main()
