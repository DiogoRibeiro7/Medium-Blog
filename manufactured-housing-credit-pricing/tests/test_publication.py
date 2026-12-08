"""Regression tests for the publication integrity gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from publication import EXPECTED, MANIFEST, figure_records, input_hashes, verify

COMMIT = "a" * 40


class PublicationTests(unittest.TestCase):
    """Use tiny signature fixtures; real rendering is checked separately in CI."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in EXPECTED:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = b"\x89PNG\r\n\x1a\n" if path.suffix == ".png" else b"%PDF-"
            path.write_bytes(data + b"fixture")
        self.manifest = {
            "schema_version": 1,
            "source_commit": COMMIT,
            "input_sha256": input_hashes(),
            "files": figure_records(self.root),
        }
        self.write_manifest()

    def write_manifest(self) -> None:
        """Write the current test manifest."""
        (self.root / MANIFEST).write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_exact_package(self) -> None:
        self.assertEqual(len(EXPECTED), 14)
        verify(self.root, COMMIT)

    def test_missing_and_unexpected_files(self) -> None:
        extra = self.root / "unexpected.txt"
        extra.write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify(self.root)
        extra.unlink()
        (self.root / sorted(EXPECTED)[0]).unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify(self.root)

    def test_tampered_asset(self) -> None:
        path = self.root / sorted(EXPECTED)[0]
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "hashes"):
            verify(self.root)

    def test_invalid_signature(self) -> None:
        (self.root / sorted(EXPECTED)[0]).write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "signature"):
            verify(self.root)

    def test_stale_evidence_and_commit(self) -> None:
        with self.assertRaisesRegex(ValueError, "different commit"):
            verify(self.root, "b" * 40)
        self.manifest["input_sha256"] = {}
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            verify(self.root)


if __name__ == "__main__":
    unittest.main()
