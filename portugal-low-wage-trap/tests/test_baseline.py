"""Small known-answer tests independent of all providers."""

import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "low_wage_baseline", Path(__file__).resolve().parents[1] / "baseline.py"
)
assert SPEC is not None and SPEC.loader is not None
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


class BaselineTests(unittest.TestCase):
    def test_ratio_missing_and_zero(self) -> None:
        self.assertEqual(baseline.divide(20, 4), 5)
        self.assertIsNone(baseline.divide(None, 4))
        self.assertIsNone(baseline.divide(20, 0))

    def test_json_stat_row_major_and_missing(self) -> None:
        cube = {
            "id": ["geo", "time"],
            "size": [2, 2],
            "dimension": {
                "geo": {"category": {"index": {"PT": 0, "PL": 1}}},
                "time": {"category": {"index": {"2000": 0, "2001": 1}}},
            },
            "value": {"0": 10, "2": 20, "3": 0},
            "status": {"2": "p"},
        }
        self.assertEqual(baseline.cell(cube, geo="PL", time="2000"), (20, "p"))
        self.assertEqual(baseline.cell(cube, geo="PT", time="2001"), (None, ""))
        self.assertEqual(baseline.cell(cube, geo="PL", time="2001"), (0, ""))
        with self.assertRaises(ValueError):
            baseline.cell(cube, geo="ES", time="2000")

    def test_invalid_numbers(self) -> None:
        with self.assertRaises(ValueError):
            baseline.number(float("nan"))
        with self.assertRaises(ValueError):
            baseline.number(True)


if __name__ == "__main__":
    unittest.main()
