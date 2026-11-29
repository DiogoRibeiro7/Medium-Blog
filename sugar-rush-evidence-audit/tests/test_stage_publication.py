"""Fail-closed tests for immutable publication staging."""
from __future__ import annotations

import copy
import tempfile
import unittest
import warnings
from pathlib import Path
from zipfile import ZipFile

from stage_publication import Manifest, sha256, stage_archive, verify_publication


class TestStagePublication(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "artifact.zip"
        self.destination = self.root / "publication"
        self.data = b"estimate\n1.23\n"
        self.member = "results/summary.csv"
        with ZipFile(self.archive, "w") as archive:
            archive.writestr(self.member, self.data)
        self.manifest: Manifest = {
            "schema_version": 1,
            "source": {
                "repository": "example/repo",
                "workflow_run_id": 1,
                "artifact_id": 2,
                "artifact_name": "evidence",
                "artifact_size_bytes": 0,
                "artifact_sha256": "",
                "workflow_head_sha": "a" * 40,
                "merged_analysis_commit": "b" * 40,
                "data_registry_commit": "c" * 40,
            },
            "files": [
                {
                    "member": self.member,
                    "path": "summary.csv",
                    "size_bytes": len(self.data),
                    "sha256": sha256(self.data),
                }
            ],
        }
        self.repin_archive()

    def repin_archive(self) -> None:
        """Update only the outer ZIP identity to test inner checks."""

        data = self.archive.read_bytes()
        self.manifest["source"]["artifact_size_bytes"] = len(data)
        self.manifest["source"]["artifact_sha256"] = sha256(data)

    def test_exact_bytes_and_no_overwrite(self) -> None:
        stage_archive(self.archive, self.destination, self.manifest)
        self.assertEqual((self.destination / "summary.csv").read_bytes(), self.data)
        verify_publication(self.destination, self.manifest)
        with self.assertRaises(FileExistsError):
            stage_archive(self.archive, self.destination, self.manifest)

    def test_archive_digest(self) -> None:
        self.manifest["source"]["artifact_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
            stage_archive(self.archive, self.destination, self.manifest)
        self.assertFalse(self.destination.exists())

    def test_member_digest(self) -> None:
        self.manifest["files"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Member SHA-256"):
            stage_archive(self.archive, self.destination, self.manifest)
        self.assertFalse(self.destination.exists())

    def test_member_size(self) -> None:
        self.manifest["files"][0]["size_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "Member size"):
            stage_archive(self.archive, self.destination, self.manifest)

    def test_extra_member(self) -> None:
        with ZipFile(self.archive, "a") as archive:
            archive.writestr("unexpected.txt", b"extra")
        self.repin_archive()
        with self.assertRaisesRegex(ValueError, "inventory"):
            stage_archive(self.archive, self.destination, self.manifest)
        self.assertFalse(self.destination.exists())

    def test_duplicate_archive_member(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(self.archive, "a") as archive:
                archive.writestr(self.member, self.data)
        self.repin_archive()
        with self.assertRaisesRegex(ValueError, "inventory"):
            stage_archive(self.archive, self.destination, self.manifest)

    def test_unsafe_contract_path(self) -> None:
        unsafe = copy.deepcopy(self.manifest)
        unsafe["files"][0]["path"] = "../summary.csv"
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
            stage_archive(self.archive, self.destination, unsafe)

    def test_changed_publication(self) -> None:
        stage_archive(self.archive, self.destination, self.manifest)
        (self.destination / "summary.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Publication identity"):
            verify_publication(self.destination, self.manifest)
