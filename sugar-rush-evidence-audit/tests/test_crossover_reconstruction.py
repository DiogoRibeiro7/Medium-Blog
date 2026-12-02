"""Synthetic known-answer checks; no restricted trial data."""

import math
import unittest

from crossover_reconstruction import (
    ThreeConditionMoments,
    paired_se_bounds,
    remaining_correlation_bounds,
)


class ThreeConditionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.moments = ThreeConditionMoments(25, (0.2, 0.0, 0.1), (1.0, 1.0, 1.0))

    def test_equal_variances_independent_conditions_share_target(self) -> None:
        result = self.moments.contrasts((0.0, 0.0, 0.0))
        self.assertAlmostEqual(result.differences[0], 0.2)
        self.assertAlmostEqual(result.differences[1], 0.1)
        self.assertAlmostEqual(result.covariance[0][0], 2.0 / 25)
        self.assertAlmostEqual(result.covariance[1][1], 2.0 / 25)
        self.assertAlmostEqual(result.covariance[0][1], 1.0 / 25)
        self.assertAlmostEqual(result.standard_errors[0], math.sqrt(2.0 / 25))

    def test_equicorrelated_conditions(self) -> None:
        result = self.moments.contrasts((0.5, 0.5, 0.5))
        self.assertAlmostEqual(result.covariance[0][0], 1.0 / 25)
        self.assertAlmostEqual(result.covariance[0][1], 0.5 / 25)

    def test_unequal_marginal_variances(self) -> None:
        moments = ThreeConditionMoments(10, (4.0, 1.0, 2.0), (2.0, 3.0, 4.0))
        result = moments.contrasts((0.2, 0.3, 0.4))
        self.assertAlmostEqual(result.covariance[0][0], (4 + 9 - 2 * 0.2 * 2 * 3) / 10)
        self.assertAlmostEqual(result.covariance[1][1], (4 + 16 - 2 * 0.3 * 2 * 4) / 10)
        self.assertAlmostEqual(result.covariance[0][1], (4 - 1.2 - 2.4 + 4.8) / 10)

    def test_pairwise_valid_but_jointly_impossible(self) -> None:
        with self.assertRaises(ValueError):
            self.moments.contrasts((0.9, 0.9, -0.9))

    def test_perfect_correlation_is_singular_but_valid(self) -> None:
        result = self.moments.contrasts((1.0, 1.0, 1.0))
        self.assertEqual(result.covariance, ((0.0, 0.0), (0.0, 0.0)))

    def test_remaining_correlation_bounds(self) -> None:
        lower, upper = remaining_correlation_bounds(0.8, 0.8)
        self.assertAlmostEqual(lower, 0.28)
        self.assertAlmostEqual(upper, 1.0)
        self.moments.contrasts((0.8, 0.8, lower))

    def test_raw_scale_identification_bounds(self) -> None:
        lower, upper = paired_se_bounds(2.0, 3.0, 25)
        self.assertAlmostEqual(lower, 0.2)
        self.assertAlmostEqual(upper, 1.0)
        self.assertEqual(paired_se_bounds(1.0, 1.0, 25), (0.0, 0.4))

    def test_grid_joint_feasibility_and_deduplication(self) -> None:
        results = self.moments.sensitivity((-1.0, 0.0, 1.0, 0.0))
        triples = [r.assumed_correlations for r in results]
        self.assertEqual(len(triples), len(set(triples)))
        self.assertNotIn((1.0, 1.0, -1.0), triples)
        self.assertIn((0.0, 0.0, 0.0), triples)
        for result in results:
            v = result.covariance
            self.assertGreaterEqual(v[0][0] * v[1][1] - v[0][1] ** 2, -1e-12)

    def test_invalid_inputs_fail_closed(self) -> None:
        for n in (1, 0, 2, 3, True, 2.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                ThreeConditionMoments(n, (1.0, 2.0, 3.0), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            ThreeConditionMoments(25, (0.0, 0.0, 0.0), (1.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            self.moments.contrasts((math.nan, 0.0, 0.0))
        with self.assertRaises(ValueError):
            self.moments.sensitivity((0.0, 1.1))
        with self.assertRaises(ValueError):
            self.moments.sensitivity(())
        with self.assertRaises(TypeError):
            self.moments.contrasts((True, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
