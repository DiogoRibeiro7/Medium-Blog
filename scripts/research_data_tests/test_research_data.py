"""Shared consumer integration with the platform's real cache and materializer."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from data_platform_lakehouse.raw.mirror import RawDataError
from scripts.research_data import (
    EXPLICIT_FILE_LAYOUT,
    FLAT_LAYOUT,
    NAMED_FLAT_LAYOUT,
    PROJECTS,
    RAW_STRIPPED_LAYOUT,
    RELATIVE_LAYOUT,
    ROOT,
    PublicRegistryMirror,
    project_contracts,
    resolve_project,
)


class ResearchDataTests(unittest.TestCase):
    def test_procurement_paths_match_original_fetchers(self) -> None:
        for project, count in (("portugal-procurement-thresholds", 20), ("bid-rigging-screens", 3)):
            with self.subTest(project=project):
                expected = []
                for name in PROJECTS[project]:
                    document = json.loads((ROOT / "data_sources" / name).read_bytes())
                    for source in document["files"]:
                        path = Path(project) / "data"
                        if project == "portugal-procurement-thresholds":
                            path /= document["dataset"]
                        expected.append((path / source["path"]).as_posix())
                actual = [
                    item.destination.as_posix()
                    for contract in project_contracts(ROOT, project)
                    for item in contract.files
                ]
                self.assertEqual(len(expected), count)
                self.assertEqual(len(set(expected)), count)
                self.assertEqual(actual, expected)

    def test_pay_ratchet_preserves_both_legacy_destinations(self) -> None:
        project = "europe-pay-ratchet"
        contracts = project_contracts(ROOT, project)
        self.assertEqual(
            [item.destination.as_posix() for contract in contracts for item in contract.files],
            [
                "europe-pay-ratchet/data/external/ameco0.zip",
                "europe-pay-ratchet/data/external/tud_europe12.csv",
            ],
        )

    def test_pay_ratchet_rejects_unreviewed_alias(self) -> None:
        project = "europe-pay-ratchet"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "data_sources"
            sources.mkdir()
            for name in PROJECTS[project]:
                document = json.loads((ROOT / "data_sources" / name).read_bytes())
                if name == PROJECTS[project][0]:
                    document["files"][0]["path"] = "external/other.zip"
                (sources / name).write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(RawDataError):
                project_contracts(root, project)

    def test_gdp_revision_preserves_twenty_registry_destinations(self) -> None:
        project = "portugal-gdp-population-revision-precision"
        expected = []
        for name in PROJECTS[project]:
            document = json.loads((ROOT / "data_sources" / name).read_bytes())
            expected.extend(
                (Path(project) / "data" / Path(name).stem / source["path"]).as_posix()
                for source in document["files"]
            )
        actual = [
            item.destination.as_posix()
            for contract in project_contracts(ROOT, project)
            for item in contract.files
        ]
        self.assertEqual(len(expected), 20)
        self.assertEqual(len(set(expected)), 20)
        self.assertEqual(actual, expected)

    def test_mixed_finance_preserves_canonical_destinations(self) -> None:
        counts = {"long-horizon-stock-risk": 3, "rent-or-buy-us": 30, "us-germany-gdp-gap": 5}
        folders = {
            "ec-ameco-autumn-2026-2026-11-27-canonical.json": "ameco",
            "oecd-share-prices-bond-yields-cpi.json": "oecd-share-prices",
            "oecd-household-balance-sheets-usa-deu-2026-12-04.json": "oecd-household",
        }
        for project, count in counts.items():
            with self.subTest(project=project):
                expected = []
                for name in PROJECTS[project]:
                    document = json.loads((ROOT / "data_sources" / name).read_bytes())
                    for source in document["files"]:
                        path = Path(project) / "data"
                        if project == "us-germany-gdp-gap":
                            path = path / folders[name] / Path(source["path"]).name
                        else:
                            path = path / Path(name).stem / source["path"]
                        expected.append(path.as_posix())
                actual = [
                    item.destination.as_posix()
                    for contract in project_contracts(ROOT, project)
                    for item in contract.files
                ]
                self.assertEqual(len(expected), count)
                self.assertEqual(len(set(expected)), count)
                self.assertEqual(actual, expected)

    def test_existing_contracts_preserve_exact_consumer_paths_and_pins(self) -> None:
        for project, names in PROJECTS.items():
            contracts = project_contracts(ROOT, project)
            for name, contract in zip(names, contracts, strict=True):
                raw = (ROOT / "data_sources" / name).read_bytes()
                document = json.loads(raw)
                self.assertEqual(contract.contract_sha256, hashlib.sha256(raw).hexdigest())
                self.assertEqual(contract.commit, document["commit"])
                for source, item in zip(document["files"], contract.files, strict=True):
                    expected = Path(project) / "data"
                    if project in NAMED_FLAT_LAYOUT:
                        expected = expected / NAMED_FLAT_LAYOUT[project][name] / Path(source["path"]).name
                    elif project in FLAT_LAYOUT:
                        expected /= Path(source["path"]).name
                    elif (
                        project in RELATIVE_LAYOUT
                        or project in RAW_STRIPPED_LAYOUT
                        or project in EXPLICIT_FILE_LAYOUT
                    ):
                        expected /= source["path"]
                    else:
                        expected /= Path(contract.dataset) / source["path"]
                    self.assertEqual(item.destination.as_posix(), expected.as_posix())
                    self.assertEqual(item.pin.sha256, source["sha256"])
                    self.assertEqual(item.pin.size_bytes, source["bytes"])

    def test_new_single_contract_consumers_preserve_original_destinations(self) -> None:
        cases = {
            "portugal-quality-of-life": (13, True),
            "football-owner-of-last-resort": (1, True),
            "franchise-relocation": (3, True),
            "auction-entry-boem": (23, False),
        }
        for project, (count, flatten) in cases.items():
            with self.subTest(project=project):
                (name,) = PROJECTS[project]
                document = json.loads((ROOT / "data_sources" / name).read_bytes())
                (contract,) = project_contracts(ROOT, project)
                expected = [
                    (
                        Path(project)
                        / "data"
                        / (Path(source["path"]).name if flatten else source["path"])
                    ).as_posix()
                    for source in document["files"]
                ]
                self.assertEqual(len(expected), count)
                self.assertEqual(len(set(expected)), count)
                self.assertEqual([item.destination.as_posix() for item in contract.files], expected)

    def test_raw_stripped_layout_rejects_unreviewed_alias(self) -> None:
        project = "auction-entry-boem"
        (name,) = PROJECTS[project]
        document = json.loads((ROOT / "data_sources" / name).read_bytes())
        for field in ("path", "target"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                # Keep the source URL and pin intact, but change the local destination.
                modified = json.loads(json.dumps(document))
                if field == "path":
                    modified["files"][0]["path"] = "unexpected/data.zip"
                else:
                    modified["target"] = "other-project/data"
                root = Path(directory)
                sources = root / "data_sources"
                sources.mkdir()
                (sources / name).write_text(json.dumps(modified), encoding="utf-8")
                with self.assertRaises(RawDataError):
                    project_contracts(root, project)

    def test_fiscal_and_engel_paths_match_original_fetchers(self) -> None:
        # Independent copy of the original consumer layout, not the resolver mapping.
        cases = {
            "golden-rule-fixed-baseline": (7, {}),
            "engel-curves-basic-needs": (
                21,
                {
                    "eurostat-engel-basic-needs-2026-12-06.json": "eurostat",
                    "ec-ameco-autumn-2026-2026-11-27-canonical.json": "ameco",
                    "eurostat-wages-house-prices-2026-12-07.json": "wages",
                },
            ),
        }
        for project, (count, folders) in cases.items():
            with self.subTest(project=project):
                expected = []
                for name in PROJECTS[project]:
                    document = json.loads((ROOT / "data_sources" / name).read_bytes())
                    for source in document["files"]:
                        path = Path(project) / "data"
                        if folders:
                            path = path / folders[name] / Path(source["path"]).name
                        else:
                            path = path / document["dataset"] / source["path"]
                        expected.append(path.as_posix())
                actual = [
                    item.destination.as_posix()
                    for contract in project_contracts(ROOT, project)
                    for item in contract.files
                ]
                self.assertEqual(len(expected), count)
                self.assertEqual(len(set(expected)), count)
                self.assertEqual(actual, expected)

    def test_music_history_flat_layout_preserves_original_fetch_destinations(self) -> None:
        expected_counts = {
            "san-francisco-dance-floor": 9,
            "detroit-berlin-techno-heritage": 6,
            "ibiza-history": 11,
            "portugal-rave-decade": 5,
        }
        for project, count in expected_counts.items():
            with self.subTest(project=project):
                self.assertIn(project, FLAT_LAYOUT)
                expected = []
                for name in PROJECTS[project]:
                    document = json.loads((ROOT / "data_sources" / name).read_bytes())
                    expected.extend(
                        (Path(project) / "data" / Path(source["path"]).name).as_posix()
                        for source in document["files"]
                    )
                self.assertEqual(len(expected), count)
                self.assertEqual(len(set(expected)), count)
                actual = [
                    item.destination.as_posix()
                    for contract in project_contracts(ROOT, project)
                    for item in contract.files
                ]
                self.assertEqual(actual, expected)

    def test_registry_relative_layout_preserves_original_fetch_destinations(self) -> None:
        expected_counts = {
            "food-vat-shares": 7,
            "services-relative-prices": 5,
            "eu-material-use": 10,
            "services-energy-time": 7,
        }
        for project, count in expected_counts.items():
            with self.subTest(project=project):
                self.assertIn(project, RELATIVE_LAYOUT)
                (name,) = PROJECTS[project]
                document = json.loads((ROOT / "data_sources" / name).read_bytes())
                (contract,) = project_contracts(ROOT, project)
                # The old fetch.py always used HERE / "data" / f["path"].
                expected = {
                    (Path(project) / "data" / source["path"]).as_posix()
                    for source in document["files"]
                }
                self.assertEqual(len(expected), count)
                self.assertEqual({item.destination.as_posix() for item in contract.files}, expected)

    def test_shared_cache_and_explicit_public_transport(self) -> None:
        project = "house-techno-origins"
        name = PROJECTS[project][0]
        payload = b"year,value\n2020,1\n"
        digest = hashlib.sha256(payload).hexdigest()
        dataset = "example"
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            root = home / "repo"
            sources = root / "data_sources"
            sources.mkdir(parents=True)
            contract = {
                "schema_version": 1,
                "layer": "canonical",
                "repository": "DiogoRibeiro7/data",
                "dataset": dataset,
                "commit": commit,
                "record": f"datasets/{dataset}/metadata.yaml",
                "target": "other-project/data",
                "files": [
                    {
                        "path": "raw/example.csv",
                        "bytes": len(payload),
                        "sha256": digest,
                        "url": (
                            f"https://raw.githubusercontent.com/DiogoRibeiro7/data/"
                            f"{commit}/datasets/{dataset}/raw/example.csv"
                        ),
                    },
                ],
            }
            (sources / name).write_text(json.dumps(contract), encoding="utf-8")
            cache = home / "shared-cache"
            requests: list[str] = []

            @contextmanager
            def fake_reader(
                mirror: PublicRegistryMirror, key: str
            ) -> Iterator[tuple[int, io.BytesIO]]:
                requests.append(key)
                self.assertEqual(mirror.objects[key].url, contract["files"][0]["url"])
                with io.BytesIO(payload) as stream:
                    yield len(payload), stream

            dest = root / project / "data" / "example.csv"
            with patch.object(PublicRegistryMirror, "open_reader", fake_reader):
                with self.assertRaises(RawDataError):
                    resolve_project(root, project, backend="offline", cache_root=cache)
                report = resolve_project(root, project, backend="registry", cache_root=cache)
                self.assertEqual(report["registry_downloads"], 1)
                self.assertEqual(report["r2_downloads"], 0)
                self.assertEqual(dest.read_bytes(), payload)
                self.assertEqual(len(requests), 1)
                dest.unlink()
                report = resolve_project(root, project, backend="offline", cache_root=cache)
                self.assertEqual(report["cache_hits"], 1)
                self.assertEqual(len(requests), 1)
                dest.write_bytes(b"corrupt")
                with self.assertRaises(RawDataError):
                    resolve_project(root, project, backend="registry", cache_root=cache)
                self.assertEqual(dest.read_bytes(), b"corrupt")
                self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
