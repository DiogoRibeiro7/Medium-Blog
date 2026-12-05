"""Regression tests for the independently reproducible aggregate analysis."""

import json
import unittest

from published_benchmarks import EXPECTED, SOURCE, compute, concentration, decided_denial_pct, payment


class PublishedBenchmarkTests(unittest.TestCase):
    def test_amortization_zero_rate_and_known_payment(self) -> None:
        self.assertEqual(payment(1200, 0, 1), 100)
        self.assertAlmostEqual(payment(100000, 6, 30), 599.550525, places=5)
        self.assertGreater(payment(60000, 8.6, 20), payment(60000, 4.9, 20))
        for args in ((0, 5, 20), (60000, -1, 20), (60000, 5, 0)):
            with self.assertRaises(ValueError):
                payment(*args)

    def test_denial_denominator(self) -> None:
        self.assertAlmostEqual(decided_denial_pct(40, 10, 50), 50)
        with self.assertRaises(ValueError):
            decided_denial_pct(0, 0, 0)

    def test_concentration_counts_and_bounds(self) -> None:
        result = concentration(1000, 300, 200, 10)
        self.assertEqual(result["parent_hhi_contribution_midpoint"], 2500)
        self.assertEqual(result["separate_filer_hhi_contribution_midpoint"], 1300)
        self.assertEqual(result["hhi_aggregation_increment_midpoint"], 1200)
        self.assertLess(result["parent_hhi_contribution_min"], 2500)
        self.assertGreater(result["parent_hhi_contribution_max"], 2500)
        with self.assertRaises(ValueError):
            concentration(1000, 700, 500, 100)

    def test_committed_results_and_missingness(self) -> None:
        data = json.loads(SOURCE.read_text(encoding="utf-8"))
        result = compute(data)
        self.assertEqual(result, json.loads(EXPECTED.read_text(encoding="utf-8")))
        self.assertIsNone(result["denial_decided_pct"]["site_built"])
        self.assertEqual(result["direct_owner_chattel_count_in_table10"], 12757)
        self.assertEqual(result["pricing_gap_chattel_minus_mh"]["interest_pp"], 3.7)
        self.assertEqual(result["direct_owner_median_gaps_chattel_minus_mh"]["score"], -3)


if __name__ == "__main__":
    unittest.main()
