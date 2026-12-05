"""Exercise the shared consumer migration with the actual pinned platform client."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from unittest.mock import patch

from data_platform_lab.research.raw import RawDataError, RawPin

from scripts.research_inputs import (
    PROJECTS,
    ROOT,
    Project,
    PublicRegistrySeed,
    materialize,
    project_contracts,
)


class Mirror:
    """An injected read-only transport that exposes no network client."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.reads: list[str] = []

    @contextmanager
    def open_reader(self, key: str) -> Iterator[tuple[int, BinaryIO]]:
        self.reads.append(key)
        with io.BytesIO(self.payload) as stream:
            yield len(self.payload), stream


class ResearchInputTests(unittest.TestCase):
    def test_real_contract_layouts_preserve_existing_analysis_paths(self) -> None:
        """Check all migrated contracts against the legacy fetch path calculation."""
        count = 0
        for project_id, project in PROJECTS.items():
            contracts = project_contracts(ROOT, project_id)
            for name, contract in zip(project.contracts, contracts, strict=True):
                document = json.loads((ROOT / "data_sources" / name).read_bytes())
                self.assertEqual(contract.commit, document["commit"])
                for item, original in zip(contract.files, document["files"], strict=True):
                    relative = Path(original["path"])
                    expected = (
                        Path(project_id) / "data" / relative.name
                        if project.flat
                        else Path(project_id) / "data" / document["dataset"] / relative
                    )
                    self.assertEqual(item.destination.as_posix(), expected.as_posix())
                    self.assertEqual(item.pin.sha256, original["sha256"])
                    self.assertEqual(item.pin.size_bytes, original["bytes"])
                    count += 1
        self.assertEqual(count, 36)

    def test_cache_reuse_across_projects_and_offline_failure(self) -> None:
        payload = b"year,value\n2020,1\n"
        pin = RawPin(hashlib.sha256(payload).hexdigest(), len(payload))
        commit = "a" * 40
        dataset = "example"
        contract = {
            "schema_version": 1,
            "dataset": dataset,
            "layer": "canonical",
            "repository": "DiogoRibeiro7/data",
            "commit": commit,
            "record": f"datasets/{dataset}/metadata.yaml",
            "target": "other-project/data",
            "files": [
                {
                    "path": "raw/example.csv",
                    "sha256": pin.sha256,
                    "bytes": pin.size_bytes,
                    "url": (
                        f"https://raw.githubusercontent.com/DiogoRibeiro7/data/{commit}/"
                        f"datasets/{dataset}/raw/example.csv"
                    ),
                }
            ],
        }
        projects = {"first": Project(("example.json",)), "second": Project(("example.json",))}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data_sources").mkdir()
            (root / "data_sources/example.json").write_text(json.dumps(contract), encoding="utf-8")
            cache_root = root / "cache"
            mirror = Mirror(payload)
            with patch.dict(PROJECTS, projects):
                with self.assertRaises(RawDataError):
                    materialize(root, "first", cache_root, "offline")
                with patch("urllib.request.build_opener") as network:
                    first = materialize(
                        root, "first", cache_root, "r2", mirror_factory=lambda: mirror
                    )
                    self.assertEqual(first["r2_downloads"], 1)
                    second = materialize(root, "second", cache_root, "offline")
                    self.assertEqual(second["cache_hits"], 1)
                    network.assert_not_called()
                self.assertEqual(mirror.reads, [pin.key])
                original = root / "first/data/example.csv"
                reused = root / "second/data/example.csv"
                self.assertEqual(original.read_bytes(), payload)
                self.assertEqual(reused.read_bytes(), payload)
                original.write_bytes(b"corrupt")
                with self.assertRaises(RawDataError):
                    materialize(root, "first", cache_root, "offline")
                self.assertEqual((cache_root / pin.key).read_bytes(), payload)
                self.assertEqual(reused.read_bytes(), payload)

    def test_public_seed_cannot_read_unknown_key(self) -> None:
        contracts = project_contracts(ROOT, "house-techno-origins")
        with patch("urllib.request.build_opener") as opener:
            seed = PublicRegistrySeed(contracts)
            with self.assertRaises(RawDataError), seed.open_reader("sha256/" + "f" * 64):
                self.fail("Unexpected unpinned data access")
            opener.return_value.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
