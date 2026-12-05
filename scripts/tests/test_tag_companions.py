"""Tests for the companion version tags."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import tag_companions as tc


class PureRules(unittest.TestCase):
    """The rules that decide which folder a change belongs to and which version comes next."""

    def test_folder_of(self) -> None:
        contracts = {"data_sources/eia.json": "fossil-plant-closures"}
        self.assertEqual(
            tc.folder_of("wind-farm-ageing/output.txt", contracts), "wind-farm-ageing"
        )
        self.assertEqual(
            tc.folder_of("data_sources/eia.json", contracts), "fossil-plant-closures"
        )
        self.assertIsNone(tc.folder_of("data_sources/unknown.json", contracts))
        self.assertIsNone(tc.folder_of(".github/workflows/x.yml", contracts))
        self.assertIsNone(tc.folder_of("README.md", contracts))

    def test_latest_version(self) -> None:
        tags = ["a-v1", "a-v2", "a-v10", "ab-v7", "a-b-v3", "a-v0", "a-vx"]
        self.assertEqual(tc.latest_version(tags, "a"), 10)
        self.assertEqual(tc.latest_version(tags, "a-b"), 3)
        self.assertEqual(tc.latest_version(tags, "c"), 0)

    def test_valid_folder(self) -> None:
        self.assertTrue(tc.is_valid_folder("fossil-plant-closures"))
        self.assertFalse(tc.is_valid_folder("Deep Learning with Caffe"))
        self.assertFalse(tc.is_valid_folder(".github"))
        self.assertFalse(tc.is_valid_folder("a..b"))


class InRepository(unittest.TestCase):
    """End to end on a throwaway repository, without pushing."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        for cmd in (
            ["git", "init", "-q", "-b", "main"],
            ["git", "config", "user.name", "Test"],
            ["git", "config", "user.email", "test@example.com"],
        ):
            subprocess.run(cmd, check=True)
        self.write("study/output.txt", "1\n")
        self.write("data_sources/study.json", '{"folder": "study"}\n')
        self.write("notes/readme.md", "not a companion\n")
        self.first = self.commit("first")

    def tearDown(self) -> None:
        os.chdir(self.old)
        self.tmp.cleanup()

    def write(self, path: str, text: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)

    def commit(self, message: str) -> str:
        subprocess.run(["git", "add", "-A"], check=True)
        subprocess.run(["git", "commit", "-q", "-m", message], check=True)
        return tc.git("rev-parse", "HEAD")

    def test_versions_follow_changes(self) -> None:
        tc.git("tag", "-a", "study-v1", "-m", "v1", self.first)
        self.write("notes/readme.md", "still not a companion\n")
        second = self.commit("notes only")
        tags = tc.git("tag", "--list").splitlines()
        own = ["data_sources/study.json"]
        self.assertEqual(
            tc.fingerprint("study-v1", "study", own),
            tc.fingerprint(second, "study", own),
        )
        self.write(
            "data_sources/study.json", '{"folder": "study", "note": "new pin"}\n'
        )
        third = self.commit("contract change")
        self.assertNotEqual(
            tc.fingerprint("study-v1", "study", own),
            tc.fingerprint(third, "study", own),
        )
        self.assertEqual(tc.latest_version(tags, "study"), 1)
        self.assertEqual(tc.companions(third), {"study"})
        self.assertEqual(
            tc.contract_folders(third), {"data_sources/study.json": "study"}
        )
        self.assertEqual(tc.main(["--before", second, "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
