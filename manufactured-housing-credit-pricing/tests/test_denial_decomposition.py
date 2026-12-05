"""Deterministic tests for marginal decomposition and concentration bounds."""

import json
import unittest

from denial_decomposition import EXPECTED, ROOT, SOURCE, compute, decompose, rate, top_k_hhi_floor


class DecompositionTests(unittest.TestCase):
    def test_identical_rates_different_mix(self) -> None:
        result = decompose({"low": [80, 8], "high": [20, 10]},
                           {"low": [20, 2], "high": [80, 40]})
        self.assertAlmostEqual(result["raw_gap_pp"], -24)
        self.assertEqual(result["within_stratum_component_pp"], 0)
        self.assertAlmostEqual(result["composition_component_pp"], -24)

    def test_equal_mix_different_rates(self) -> None:
        result = decompose({"a": [100, 40], "b": [100, 60]},
                           {"a": [100, 20], "b": [100, 20]})
        self.assertAlmostEqual(result["raw_gap_pp"], 30)
        self.assertAlmostEqual(result["within_stratum_component_pp"], 30)
        self.assertEqual(result["composition_component_pp"], 0)

    def test_invalid_inputs(self) -> None:
        for counts in ([0, 0], [1, 2], [3, -1], [1.5, 1]):
            with self.assertRaises(ValueError):
                rate(counts)
        with self.assertRaises(ValueError):
            decompose({"a": [1, 1]}, {"b": [1, 1]})
        with self.assertRaises(ValueError):
            top_k_hhi_floor(101, 10)

    def test_hhi_floor(self) -> None:
        self.assertAlmostEqual(top_k_hhi_floor(80, 10, rounding_pp=0), 640)
        self.assertLess(top_k_hhi_floor(80, 10), 640)

    def test_committed_results_and_closure(self) -> None:
        source = json.loads(SOURCE.read_text(encoding="utf-8"))
        cfpb = json.loads((ROOT / "published-benchmarks/source.json").read_text(encoding="utf-8"))
        result = compute(source, cfpb)
        self.assertEqual(result, json.loads(EXPECTED.read_text(encoding="utf-8")))
        for baseline in result["chattel_minus_baseline"].values():
            for row in baseline.values():
                self.assertAlmostEqual(
                    row["raw_gap_pp"], row["within_stratum_component_pp"]
                    + row["composition_component_pp"], places=5
                )
        source["unc"]["groups"]["chattel"]["size"]["under_150k"][0] -= 1
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            compute(source, cfpb)


if __name__ == "__main__":
    unittest.main()
