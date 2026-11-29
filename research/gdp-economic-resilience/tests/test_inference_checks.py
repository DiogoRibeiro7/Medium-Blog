"""Synthetic checks for the calibration helpers; no observed data values are used."""
from __future__ import annotations

import random
import unittest

import eurostat_sectors as euro
import inference_checks as ic
import robustness as r


class TestLinearAlgebra(unittest.TestCase):
    def test_solve(self) -> None:
        solution = ic.solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
        self.assertAlmostEqual(solution[0], 0.8)
        self.assertAlmostEqual(solution[1], 1.4)

    def test_singular_system_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ic.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_residuals_vanish_for_an_exact_linear_relation(self) -> None:
        control = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2 * c + 1 for c in control]
        self.assertTrue(all(abs(v) < 1e-9 for v in ic.residuals(y, [control])))


class TestRankStatistics(unittest.TestCase):
    def test_partial_without_controls_is_plain_spearman(self) -> None:
        x, y = [1, 4, 2, 8, 5], [2, 3, 1, 9, 7]
        self.assertEqual(ic.partial_spearman(x, y, []), r.spearman(x, y))

    def test_common_driver_is_removed(self) -> None:
        control = list(range(1, 13))
        x = [c + 1.5 * s for c, s in zip(control, [1, -1] * 6, strict=True)]
        y = [c + 1.5 * s for c, s in zip(control, [1, 1, -1, -1] * 3, strict=True)]
        raw, partial = r.spearman(x, y), ic.partial_spearman(x, y, [control])
        self.assertGreater(raw, 0.7)
        self.assertLess(abs(partial), 0.3)

    def test_bootstrap_of_a_perfect_relation_is_degenerate(self) -> None:
        x = [float(i) for i in range(1, 9)]
        low, high, draws = ic.bootstrap_interval(r.spearman, [x, x[:]], random.Random(1), 200)
        self.assertEqual((low, high), (1.0, 1.0))
        self.assertGreater(draws, 100)

    def test_bootstrap_is_reproducible(self) -> None:
        x, y = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0], [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]
        first = ic.bootstrap_interval(r.spearman, [x, y], random.Random(7), 300)
        second = ic.bootstrap_interval(r.spearman, [x, y], random.Random(7), 300)
        self.assertEqual(first, second)

    def test_permutation_p_is_small_for_a_perfect_relation(self) -> None:
        x = [float(i) for i in range(1, 9)]
        self.assertLess(ic.permutation_p(x, x[:], random.Random(3), 2000), 0.01)

    def test_permutation_p_is_large_for_no_relation(self) -> None:
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y = [3.0, 6.0, 1.0, 5.0, 2.0, 4.0]
        self.assertGreater(ic.permutation_p(x, y, random.Random(3), 2000), 0.3)


class TestPartitions(unittest.TestCase):
    def test_a10_groups_cover_a64_sections_once(self) -> None:
        sections = sorted(code for group in ic.A10_FROM_A64.values() for code in group)
        self.assertEqual(sections, sorted(euro.A64))
        self.assertEqual(set(ic.A10_FROM_A64), set(euro.A10))

    def test_three_sector_partition_covers_a64_sections_once(self) -> None:
        sections = sorted(code for group in ic.A3_FROM_A64.values() for code in group)
        self.assertEqual(sections, sorted(euro.A64))

    def test_merge_sums_groups_and_keeps_missing_visible(self) -> None:
        cells = {("XX", 2000, code, "CP_MEUR"): euro.Cell(1.0, "", "observed") for code in euro.A64}
        merged = ic.merge(ic.A10_FROM_A64, cells, "XX", 2000)
        self.assertEqual(sum(merged), len(euro.A64))
        del cells[("XX", 2000, "H", "CP_MEUR")]
        merged = ic.merge(ic.A10_FROM_A64, cells, "XX", 2000)
        self.assertIsNone(merged[list(ic.A10_FROM_A64).index("G-I")])


if __name__ == "__main__":
    unittest.main()
