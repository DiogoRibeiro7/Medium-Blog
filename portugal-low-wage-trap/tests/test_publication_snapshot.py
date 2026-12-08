"""Offline checks for the reviewed-artifact promotion contract."""
from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import publication_snapshot as p  # noqa: E402


class PublicationTests(unittest.TestCase):
    def test_allowed_destinations(self) -> None:
        self.assertEqual(p.destination("pilot_results/table.csv"), Path("results/table.csv"))
        self.assertEqual(p.destination("publication_figures/fig1_test.png"),
                         Path("publication_figures/fig1_test.png"))
        for name in ("../table.csv", "/pilot_results/x.csv", "data/raw.csv",
                     "pilot_results/nested/a.csv", "publication_figures/other.py"):
            with self.assertRaises(ValueError):
                p.destination(name)

    def test_archive_and_member_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "review.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("pilot_results/table.csv", b"x\n1\n")
                z.writestr("ignored.txt", b"unreviewed")
            pins = {"pilot_results/table.csv": p.digest(b"x\n1\n")}
            sha = p.digest(archive.read_bytes())
            self.assertEqual(p.reviewed_members(archive, pins, sha),
                             {Path("results/table.csv"): b"x\n1\n"})
            with self.assertRaisesRegex(ValueError, "archive SHA"):
                p.reviewed_members(archive, pins, "0" * 64)
            with self.assertRaisesRegex(ValueError, "member SHA"):
                p.reviewed_members(archive, {"pilot_results/table.csv": "0"*64}, sha)

    def test_reviewed_manifest(self) -> None:
        pins = p.load_manifest()
        self.assertEqual(len(pins), 42)
        self.assertEqual(sum(name.endswith(".png") for name in pins), 12)
        self.assertEqual(sum(name.endswith(".pdf") for name in pins), 12)


if __name__ == "__main__":
    unittest.main()
