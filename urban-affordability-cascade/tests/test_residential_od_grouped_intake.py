"""Synthetic-only tests for the possible INE three-origin-group OD fallback.

No test fixture represents measured Porto-to-suburb residential movements.
Published INE 0011631 counts are used only as destination control margins.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residential_od_grouped_intake import (  # noqa: E402
    CONTRACT_VERSION,
    CSV_FIELDS,
    ORIGIN_GROUPS,
    ORIGIN_SCOPE,
    OTHER_AMP_GROUP,
    POPULATION_UNIVERSE,
    PORTO_GROUP,
    REST_PT_GROUP,
    read_cells,
    run,
)
from residential_od_intake import (  # noqa: E402
    REFERENCE_END,
    REFERENCE_START,
    amp_codes,
    load_official_destination_margins,
)


class GroupedResidentialODIntakeTests(unittest.TestCase):
    """Enforce 51 grouped cells, 17 margins and correct suppression logic."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = amp_codes()
        cls.margins = load_official_destination_margins()
        cls.gaia = "1317"
        cls.matosinhos = "1308"

    def rows(self) -> list[dict[str, str]]:
        """Build a test-only possible table, respecting all 17 real margins."""
        counts: dict[tuple[str, str], int] = {
            (REST_PT_GROUP, destination): margin
            for destination, margin in self.margins.items()
        }
        # The following origin-group assignments are hypotheses, NOT observations.
        counts[(OTHER_AMP_GROUP, "1312")] = 4_500
        counts[(REST_PT_GROUP, "1312")] -= 4_500
        counts[(PORTO_GROUP, self.gaia)] = 7_000
        counts[(REST_PT_GROUP, self.gaia)] -= 7_000

        return [
            {
                "origin_group": group,
                "destination_dico": destination,
                "count": str(counts.get((group, destination), 0)),
                "disclosure_status": (
                    "structural_zero" if (group, destination) == (PORTO_GROUP, "1312")
                    else "observed"
                ),
            }
            for group in ORIGIN_GROUPS for destination in self.codes
        ]

    def fixture(
        self,
        directory: Path,
        *,
        rows: list[dict[str, str]] | None = None,
        metadata_changes: dict[str, Any] | None = None,
    ) -> tuple[Path, Path, Path]:
        """Write the hypothetical release only inside an ephemeral test directory."""
        source = directory / "synthetic_grouped_od.csv"
        metadata = directory / "synthetic_grouped_metadata.json"
        report = directory / "grouped_audit.json"
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows() if rows is None else rows)

        declared: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "publisher": "INE",
            "reference_start": REFERENCE_START,
            "census_reference": REFERENCE_END,
            "population_universe": POPULATION_UNIVERSE,
            "origin_scope": ORIGIN_SCOPE,
            "destination_scope": "AMP17",
            "unit": "persons",
            "domestic_previous_residence_only": True,
            "origin_grouping_excludes_destination_municipality": True,
            "source_title": "SYNTHETIC GROUPED OD TEST, NOT AN INE RELEASE",
            "source_citation": "Synthetic test fixture, never a published Census OD table",
            "license": "Synthetic-only",
            "disclosure_policy": "Unpublished simulation; suppressed cells blank",
            "source_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        declared.update(metadata_changes or {})
        metadata.write_text(json.dumps(declared) + "\n", encoding="utf-8")
        return source, metadata, report

    def test_exact_grid_and_single_structural_zero(self) -> None:
        rows = self.rows()
        self.assertEqual(len(rows), 51)
        self.assertEqual(len({(r["origin_group"], r["destination_dico"]) for r in rows}), 51)
        self.assertEqual(
            [r["origin_group"] for r in rows if r["disclosure_status"] == "structural_zero"],
            [PORTO_GROUP],
        )
        self.assertEqual(sum(self.margins.values()), 124_618)

    def test_full_grouped_release_identifies_hypothetical_direction(self) -> None:
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname))
            report = run(source, meta, output)
            self.assertEqual(report["cells"], 51)
            self.assertEqual(report["municipalities"], 17)
            self.assertEqual(report["suppressed_cells"], 0)
            self.assertEqual(report["porto_to_other_amp_bounds"], {"lower": 7000, "upper": 7000})
            self.assertEqual(report["other_amp_to_porto_bounds"], {"lower": 4500, "upper": 4500})
            self.assertEqual(
                report["net_outward_porto_to_other_amp_bounds"], {"lower": 2500, "upper": 2500}
            )
            self.assertTrue(report["net_direction_identified"])
            self.assertFalse(report["source"]["independently_authenticated_as_ine"])
            self.assertEqual(
                report["official_destination_constraints"]["municipalities_validated_individually"], 17
            )
            self.assertEqual(len(report["porto_origin_by_other_amp_destination_bounds"]), 16)
            gaia = next(row for row in report["porto_origin_by_other_amp_destination_bounds"]
                        if row["destination_dico"] == self.gaia)
            self.assertEqual((gaia["from_porto_lower"], gaia["from_porto_upper"]), (7000, 7000))
            self.assertEqual(report, json.loads(output.read_text(encoding="utf-8")))
            original_bytes = output.read_bytes()
            run(source, meta, output)
            self.assertEqual(output.read_bytes(), original_bytes)

    def test_withheld_target_and_other_origin_in_same_destination_leave_bounds(self) -> None:
        rows = self.rows()
        for row in rows:
            if (row["origin_group"], row["destination_dico"]) in {
                (PORTO_GROUP, self.gaia), (REST_PT_GROUP, self.gaia)
            }:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            report = run(source, meta, output)
            self.assertEqual(report["suppressed_cells"], 2)
            self.assertEqual(report["porto_to_other_amp_bounds"], {"lower": 0, "upper": 18516})
            self.assertEqual(
                report["net_outward_porto_to_other_amp_bounds"],
                {"lower": -4500, "upper": 14016},
            )
            self.assertFalse(report["net_direction_identified"])

    def test_suppressed_cells_in_different_destinations_cannot_share_residual(self) -> None:
        rows = self.rows()
        for row in rows:
            if (row["origin_group"], row["destination_dico"]) in {
                (PORTO_GROUP, self.gaia), (REST_PT_GROUP, self.matosinhos)
            }:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            report = run(source, meta, output)
            self.assertEqual(report["porto_to_other_amp_bounds"], {"lower": 7000, "upper": 7000})
            self.assertEqual(
                report["net_outward_porto_to_other_amp_bounds"], {"lower": 2500, "upper": 2500}
            )

    def test_withheld_porto_destination_groups_admit_both_signs(self) -> None:
        rows = self.rows()
        for row in rows:
            if (row["origin_group"], row["destination_dico"]) in {
                (OTHER_AMP_GROUP, "1312"), (REST_PT_GROUP, "1312")
            }:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            report = run(source, meta, output)
            self.assertEqual(report["other_amp_to_porto_bounds"], {"lower": 0, "upper": 15724})
            self.assertEqual(
                report["net_outward_porto_to_other_amp_bounds"], {"lower": -8724, "upper": 7000}
            )
            self.assertFalse(report["net_direction_identified"])

    def test_equal_and_opposite_destination_errors_cannot_cancel(self) -> None:
        rows = self.rows()
        gaia = next(r for r in rows if (r["origin_group"], r["destination_dico"])
                    == (REST_PT_GROUP, self.gaia))
        matosinhos = next(r for r in rows if (r["origin_group"], r["destination_dico"])
                          == (REST_PT_GROUP, self.matosinhos))
        gaia["count"] = str(int(gaia["count"]) + 1)
        matosinhos["count"] = str(int(matosinhos["count"]) - 1)
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            self.assertEqual(
                sum(int(r["count"]) for r in rows if r["origin_group"] == REST_PT_GROUP),
                sum(self.margins.values()) - 4_500 - 7_000,
            )
            with self.assertRaisesRegex(ValueError, r"destination (1308|1317) fails"):
                run(source, meta, output)

    def test_missing_and_duplicate_grouped_cells_fail(self) -> None:
        rows = self.rows()
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete 3x17"):
                run(source, meta, output)
            source, meta, output = self.fixture(Path(dirname), rows=rows + [rows[-1]])
            with self.assertRaisesRegex(ValueError, "Duplicate grouped OD"):
                run(source, meta, output)

    def test_wrong_structural_zero_or_suppression_semantics_fail(self) -> None:
        rows = self.rows()
        porto_diagonal = next(
            row for row in rows
            if (row["origin_group"], row["destination_dico"]) == (PORTO_GROUP, "1312")
        )
        porto_diagonal.update(count="1", disclosure_status="observed")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            with self.assertRaisesRegex(ValueError, "Porto-to-Porto"):
                run(source, meta, output)
        rows = self.rows()
        row = next(r for r in rows if (r["origin_group"], r["destination_dico"])
                   == (OTHER_AMP_GROUP, self.gaia))
        row.update(count="0", disclosure_status="structural_zero")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            with self.assertRaisesRegex(ValueError, "Off-diagonal"):
                run(source, meta, output)
        rows = self.rows()
        row = next(r for r in rows if (r["origin_group"], r["destination_dico"])
                   == (REST_PT_GROUP, self.matosinhos))
        row.update(count="0", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            with self.assertRaisesRegex(ValueError, "Suppressed grouped OD count must be blank"):
                run(source, meta, output)

    def test_metadata_scope_and_sha_mismatch_fail(self) -> None:
        bad: tuple[dict[str, Any], ...] = (
            {"reference_start": "2018-12-31"},
            {"origin_grouping_excludes_destination_municipality": False},
            {"origin_scope": "UNSUPPORTED_ORIGIN_GROUPS"},
            {"unit": "households"},
            {"domestic_previous_residence_only": False},
        )
        for alteration in bad:
            with self.subTest(alteration=alteration), tempfile.TemporaryDirectory() as dirname:
                source, meta, output = self.fixture(Path(dirname), metadata_changes=alteration)
                with self.assertRaisesRegex(ValueError, "Incorrect grouped residential OD metadata"):
                    run(source, meta, output)
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(
                Path(dirname), metadata_changes={"source_csv_sha256": "0" * 64}
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run(source, meta, output)
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(
                Path(dirname), metadata_changes={"source_title": "<placeholder>"}
            )
            with self.assertRaisesRegex(ValueError, "placeholder grouped residential OD"):
                run(source, meta, output)

    def test_no_person_identifiers_or_extra_csv_columns(self) -> None:
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname))
            lines = source.read_text(encoding="utf-8").splitlines()
            lines[0] += ",individual_id"
            source.write_text("\n".join(lines) + "\n", encoding="utf-8")
            metadata = json.loads(meta.read_text(encoding="utf-8"))
            metadata["source_csv_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            meta.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "personal fields forbidden"):
                run(source, meta, output)

    def test_noncanonical_group_count_rejected(self) -> None:
        rows = self.rows()
        row = next(r for r in rows if (r["origin_group"], r["destination_dico"])
                   == (REST_PT_GROUP, self.gaia))
        row["count"] = "011516"
        with tempfile.TemporaryDirectory() as dirname:
            source, meta, output = self.fixture(Path(dirname), rows=rows)
            with self.assertRaisesRegex(ValueError, "canonical grouped OD integer"):
                run(source, meta, output)


if __name__ == "__main__":
    unittest.main()
