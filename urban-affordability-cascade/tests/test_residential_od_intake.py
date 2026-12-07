"""Synthetic *test-only* tables for the future Census residential OD intake."""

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

from residential_od_intake import (  # noqa: E402
    CONTRACT_VERSION,
    CSV_FIELDS,
    OUTSIDE_AMP,
    REFERENCE_END,
    REFERENCE_START,
    amp_codes,
    load_official_destination_margins,
    run,
)


class SyntheticODIntakeTests(unittest.TestCase):
    """Strict accounting; no example or synthetic flow is committed as data."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = amp_codes()
        cls.destination_margins = load_official_destination_margins()
        cls.other_code = "1317"  # Gaia: non-Porto destination with enough observed mass
        cls.second_other = "1308"  # Matosinhos: distinct destination for cancellation test
        assert {cls.other_code, cls.second_other, "1312"} <= set(cls.codes)

    def rows(self) -> list[dict[str, str]]:
        """Build a test-only 306-cell OD grid matching all 17 official margins.

        The source counts are genuine destination margins; the particular
        previous-municipality allocations below are explicitly SYNTHETIC.
        """
        counts = {
            (OUTSIDE_AMP, destination): margin
            for destination, margin in self.destination_margins.items()
        }
        counts[(self.other_code, "1312")] = 5_000
        counts[(OUTSIDE_AMP, "1312")] = self.destination_margins["1312"] - 5_000
        counts[("1312", self.other_code)] = 12_000
        counts[(OUTSIDE_AMP, self.other_code)] = (
            self.destination_margins[self.other_code] - 12_000
        )
        output: list[dict[str, str]] = []
        for origin in (*self.codes, OUTSIDE_AMP):
            for dest in self.codes:
                output.append({
                    "origin_dico": origin,
                    "destination_dico": dest,
                    "count": str(counts.get((origin, dest), 0)),
                    "disclosure_status": "structural_zero" if origin == dest else "observed",
                })
        return output

    def write_fixture(
        self, directory: Path, *, rows: list[dict[str, str]] | None = None,
        metadata_changes: dict[str, Any] | None = None,
    ) -> tuple[Path, Path, Path]:
        csv_path = directory / "synthetic_od_fixture.csv"
        meta_path = directory / "synthetic_metadata.json"
        output_path = directory / "derived_audit.json"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows() if rows is None else rows)
        metadata: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "publisher": "INE",
            "reference_start": REFERENCE_START,
            "census_reference": REFERENCE_END,
            "population_universe": "2021 usual residents with previous residence in another Portuguese municipality",
            "origin_scope": "AMP17_PLUS_REST_PT",
            "destination_scope": "AMP17",
            "unit": "persons",
            "domestic_previous_residence_only": True,
            "source_title": "SYNTHETIC TEST FIXTURE – NOT INE DATA",
            "source_citation": "Synthetic test fixture, generated only during unit tests",
            "license": "Synthetic test data",
            "disclosure_policy": "Empty count with status suppressed; no zero imputation",
            "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        }
        metadata.update(metadata_changes or {})
        meta_path.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        return csv_path, meta_path, output_path

    def test_complete_17_destination_and_18_origin_grid(self) -> None:
        data = self.rows()
        self.assertEqual(len(self.codes), 17)
        self.assertEqual(len(data), 18 * 17)
        self.assertEqual(sum(row["disclosure_status"] == "structural_zero" for row in data), 17)

    def test_exact_synthetic_directional_exchange_is_identified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path, meta, output = self.write_fixture(Path(directory))
            result = run(csv_path, meta, output)
            self.assertEqual(result["suppressed_cells"], 0)
            self.assertEqual(result["official_destination_margins"]["porto_other_municipality"], 15_724)
            self.assertEqual(result["official_destination_margins"]["rest_amp_other_municipality"], 108_894)
            self.assertEqual(result["porto_to_other_amp_bounds"], {"lower": 12_000, "upper": 12_000})
            self.assertEqual(result["other_amp_to_porto_bounds"], {"lower": 5_000, "upper": 5_000})
            self.assertEqual(result["net_toward_other_amp_bounds"], {"lower": 7_000, "upper": 7_000})
            self.assertTrue(result["direction_point_identified"])
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)
            self.assertEqual(result["source"]["title"], "SYNTHETIC TEST FIXTURE – NOT INE DATA")
            self.assertEqual(result["municipality_margin_validation"]["municipalities_validated"], 17)
            self.assertTrue(result["municipality_margin_validation"]["individual_destination_constraints_enforced"])

    def test_suppression_forced_by_remaining_mass_is_still_identified(self) -> None:
        data = self.rows()
        for row in data:
            if (row["origin_dico"], row["destination_dico"]) == ("1312", self.other_code):
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            result = run(source, meta, out)
            self.assertEqual(result["suppressed_cells"], 1)
            self.assertEqual(result["porto_to_other_amp_bounds"], {"lower": 12_000, "upper": 12_000})

    def test_suppression_in_different_destinations_cannot_expand_porto_bounds(self) -> None:
        data = self.rows()
        # One missing Porto-origin cell in Gaia, a different missing REST_PT
        # cell in Matosinhos. Both destination sums are independently known,
        # so the first missing count remains exactly identified.
        unknown = {("1312", self.other_code), (OUTSIDE_AMP, self.second_other)}
        for row in data:
            if (row["origin_dico"], row["destination_dico"]) in unknown:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            result = run(source, meta, out)
            self.assertEqual(result["porto_to_other_amp_bounds"], {"lower": 12_000, "upper": 12_000})
            self.assertEqual(result["net_toward_other_amp_bounds"], {"lower": 7_000, "upper": 7_000})
            self.assertTrue(result["direction_point_identified"])

    def test_two_suppressions_within_one_destination_allow_both_signs(self) -> None:
        data = self.rows()
        # With both Porto and outside-AMP origins withheld in Gaia, the
        # observed Gaia destination margin leaves a true bounded interval.
        unknown = {("1312", self.other_code), (OUTSIDE_AMP, self.other_code)}
        for row in data:
            if (row["origin_dico"], row["destination_dico"]) in unknown:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            result = run(source, meta, out)
            self.assertEqual(result["porto_to_other_amp_bounds"], {"lower": 0, "upper": 18_516})
            self.assertEqual(result["other_amp_to_porto_bounds"], {"lower": 5_000, "upper": 5_000})
            self.assertEqual(result["net_toward_other_amp_bounds"], {"lower": -5_000, "upper": 13_516})
            self.assertFalse(result["direction_point_identified"])

    def test_suppression_in_porto_destination_expands_reverse_flow_bound(self) -> None:
        data = self.rows()
        unknown = {(self.other_code, "1312"), (OUTSIDE_AMP, "1312")}
        for row in data:
            if (row["origin_dico"], row["destination_dico"]) in unknown:
                row.update(count="", disclosure_status="suppressed")
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            result = run(source, meta, out)
            self.assertEqual(result["other_amp_to_porto_bounds"], {"lower": 0, "upper": 15_724})
            self.assertEqual(result["net_toward_other_amp_bounds"], {"lower": -3_724, "upper": 12_000})

    def test_missing_or_duplicate_pair_is_rejected(self) -> None:
        data = self.rows()
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete 18x17"):
                run(source, meta, out)
            source, meta, out = self.write_fixture(Path(directory), rows=data + [data[-1]])
            with self.assertRaisesRegex(ValueError, "Duplicate residential OD"):
                run(source, meta, out)

    def test_unknown_geography_or_renumbered_code_is_rejected(self) -> None:
        data = self.rows()
        data[0]["origin_dico"] = "9999"
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "Unknown origin/destination"):
                run(source, meta, out)

    def test_wrong_diagonal_or_structural_zero_is_rejected(self) -> None:
        data = self.rows()
        diagonal = next(row for row in data if row["origin_dico"] == row["destination_dico"])
        diagonal["count"] = "1"
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "diagonal must be structural zero"):
                run(source, meta, out)

    def test_noncanonical_number_and_suppressed_zero_are_rejected(self) -> None:
        data = self.rows()
        row = next(r for r in data if r["origin_dico"] == OUTSIDE_AMP and r["destination_dico"] == "1312")
        with tempfile.TemporaryDirectory() as directory:
            row["count"] = "010724"
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "Invalid published nonnegative integer"):
                run(source, meta, out)
            row.update(count="0", disclosure_status="suppressed")
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "Suppressed cell must have an empty count"):
                run(source, meta, out)

    def test_out_of_margin_counts_fail_even_if_every_cell_is_integer(self) -> None:
        data = self.rows()
        row = next(r for r in data if r["origin_dico"] == OUTSIDE_AMP and r["destination_dico"] == "1312")
        row["count"] = "10725"
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "exceed an official destination margin"):
                run(source, meta, out)

    def test_under_margin_complete_table_cannot_pass(self) -> None:
        data = self.rows()
        row = next(r for r in data if r["origin_dico"] == "1312" and r["destination_dico"] == self.other_code)
        row["count"] = "11999"
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "does not reconcile with the Census margin"):
                run(source, meta, out)

    def test_cross_destination_offsetting_errors_are_rejected(self) -> None:
        """The old AMP-only accounting missed +1 in Gaia and -1 in Matosinhos."""
        data = self.rows()
        gaia = next(row for row in data if row["origin_dico"] == OUTSIDE_AMP
                    and row["destination_dico"] == self.other_code)
        matosinhos = next(row for row in data if row["origin_dico"] == OUTSIDE_AMP
                          and row["destination_dico"] == self.second_other)
        gaia["count"] = str(int(gaia["count"]) + 1)
        matosinhos["count"] = str(int(matosinhos["count"]) - 1)
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), rows=data)
            with self.assertRaisesRegex(ValueError, "destination margin validation"):
                run(source, meta, out)

    def test_official_municipal_margins_are_source_pinned(self) -> None:
        observed = load_official_destination_margins()
        self.assertEqual(len(observed), 17)
        self.assertEqual(observed["1312"], 15_724)
        self.assertEqual(observed["1317"], 18_516)
        self.assertEqual(sum(observed.values()), 124_618)

        # A changed municipal source cannot be accepted by modifying the
        # derived CSV alone, even when the data appear syntactically valid.
        original = (Path(__file__).resolve().parents[1] / "data" /
                    "amp_census2021_municipal_residential_categories.csv")
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "municipal.csv"
            changed.write_bytes(original.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Pinned official municipal destination"):
                load_official_destination_margins(csv_path=changed)

    def test_wrong_census_window_or_scope_metadata_fails(self) -> None:
        for changes in (
            {"reference_start": "2019-01-01"},
            {"origin_scope": "PORTO_ONLY"},
            {"unit": "households"},
            {"domestic_previous_residence_only": False},
        ):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                source, meta, out = self.write_fixture(Path(directory), metadata_changes=changes)
                with self.assertRaisesRegex(ValueError, "Incorrect source metadata field"):
                    run(source, meta, out)

    def test_source_digest_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory), metadata_changes={"source_csv_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run(source, meta, out)

    def test_no_person_level_columns_in_aggregate_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, meta, out = self.write_fixture(Path(directory))
            first = source.read_text(encoding="utf-8").splitlines()
            first[0] += ",individual_id"
            source.write_text("\n".join(first) + "\n", encoding="utf-8")
            metadata = json.loads(meta.read_text(encoding="utf-8"))
            metadata["source_csv_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            meta.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema; personal fields forbidden"):
                run(source, meta, out)


if __name__ == "__main__":
    unittest.main()
