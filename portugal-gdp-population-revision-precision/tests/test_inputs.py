"""Tests on constructed data: the JSON-stat reader, series selection and cache names match the study's."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inputs import cache_key, read_jsonstat, series  # noqa: E402


def jsonstat(path: Path) -> None:
    """Two series (na_item A and B) over three years, laid out as Eurostat does (row-major, time last)."""
    payload = {
        "id": ["freq", "na_item", "geo", "time"],
        "size": [1, 2, 1, 3],
        "dimension": {
            "freq": {"category": {"index": {"A": 0}}},
            "na_item": {"category": {"index": {"A": 0, "B": 1}}},
            "geo": {"category": {"index": {"PT": 0}}},
            "time": {"category": {"index": {"2023": 0, "2024": 1, "2025": 2}}},
        },
        "value": {"0": 1.0, "1": 2.0, "2": 3.0, "3": 10.0, "5": 30.0},
    }
    path.write_text(json.dumps(payload))


class InputsTest(unittest.TestCase):
    def test_reads_every_value_with_its_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            jsonstat(path)
            frame = read_jsonstat(path)
        self.assertEqual(len(frame), 5)
        b = series(frame, na_item="B")
        self.assertEqual(b["year"].tolist(), [2023, 2025])
        self.assertEqual(b["value"].tolist(), [10.0, 30.0])

    def test_refuses_an_ambiguous_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            jsonstat(path)
            frame = read_jsonstat(path)
        with self.assertRaises(ValueError):
            series(frame, geo="PT")

    def test_cache_names_follow_the_study(self) -> None:
        # The study names the file after the sorted filter values and the value column.
        self.assertEqual(
            cache_key("nama_10_a10_e", "na_employment_ths", geo="PT", na_item="EMP_DC", unit="THS_PER", nace_r2="TOTAL"),
            "eurostat_nama_10_a10_e_PT_EMP_DC_TOTAL_THS_PER_na_employment_ths",
        )
        self.assertEqual(cache_key("demo_gind", "population_avg", geo="PT", indic_de="AVG"), "eurostat_demo_gind_PT_AVG_population_avg")


if __name__ == "__main__":
    unittest.main()
