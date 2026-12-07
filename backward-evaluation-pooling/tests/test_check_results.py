"""Regression tests for the shared numerical summary comparator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "pooling_check_results", Path(__file__).resolve().parents[1] / "check_results.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
compare = MODULE.compare


class TestSummaryComparison(unittest.TestCase):
    """Exercise the reported failure and guard against weakened checks."""

    def test_reported_ci_failure(self) -> None:
        baseline = "F1 True: AveW - B +0.1660 (se 0.0041, p 1.45e-123); AveW - C1645 +0.1316 (se 0.0037, p 6.05e-111)"
        self.assertEqual(compare(baseline, baseline.replace("6.05e-111", "5.9e-111")), [])

    def test_exponents_are_not_compared_as_separate_numbers(self) -> None:
        self.assertEqual(compare("p 9.99e-12", "p 1.00e-11"), [])
        self.assertEqual(compare("value 1.00e-3", "value 0.001"), [])

    def test_large_tail_difference_rejected(self) -> None:
        for new in ("p 5e-111", "p 6.05e-110", "p 0"):
            with self.subTest(new=new):
                self.assertTrue(compare("p 6.05e-111", new))

    def test_one_sided_p_value_labels(self) -> None:
        self.assertEqual(compare("p>0 1; p<0 6.05e-111", "p>0 1; p<0 5.9e-111"), [])
        self.assertEqual(compare("p=6.05e-111", "p=5.9e-111"), [])

    def test_significance_threshold_cannot_change(self) -> None:
        self.assertTrue(compare("p 0.049", "p 0.051"))
        self.assertTrue(compare("p 1e-10", "p 0.06"))

    def test_scientific_numbers_outside_p_values_keep_relative_tolerance(self) -> None:
        self.assertTrue(compare("value 6.05e-111", "value 5.9e-111"))
        self.assertTrue(compare("value 1e-400", "value 1e-399"))
        self.assertTrue(compare("value 1e-10", "value 1e-3"))

    def test_existing_tolerance_and_verdict_checks(self) -> None:
        self.assertEqual(compare("gain 1.00", "gain 1.04"), [])
        self.assertTrue(compare("gain 1.00", "gain 1.20"))
        self.assertTrue(compare("VERDICT F1: TRAVELS", "VERDICT F1: DOES NOT TRAVEL"))
        self.assertTrue(compare("gain 1.00", "gain 1.00\nextra"))


if __name__ == "__main__":
    unittest.main()
