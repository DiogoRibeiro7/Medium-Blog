"""Known-answer and simulation calibration tests."""
from __future__ import annotations

import math
import unittest

import numpy as np

from bayesian_meta import (
    Prior,
    checked_summary,
    conditional,
    fit_bayesian,
    prior_predictive_interval,
)
from meta_analysis import Effect
from paired_simulation import Scenario, decisions, exact_detection_power, simulate


class BayesianTests(unittest.TestCase):
    def test_conditional_known_answer(self) -> None:
        effects = [Effect("a", 0.2, 0.25), Effect("b", 0.4, 0.25)]
        mean, variance, _ = conditional(effects, np.array([0.0]), Prior(0.5, 0.2))
        self.assertAlmostEqual(float(mean[0]), 0.2)
        self.assertAlmostEqual(float(variance[0]), 1 / 12)

    def test_symmetric_posterior(self) -> None:
        effects = [Effect("a", -0.2, 0.04), Effect("b", 0.2, 0.04)]
        posterior = fit_bayesian(effects, Prior(0.5, 0.25))
        self.assertAlmostEqual(float(posterior.mass.sum()), 1)
        self.assertAlmostEqual(posterior.cdf(0), 0.5)
        self.assertAlmostEqual(posterior.quantile(0.5), 0)
        self.assertLess(posterior.quantile(0.025, predictive=True), posterior.quantile(0.025))
        self.assertGreater(posterior.tau_quantile(0.975), posterior.tau_quantile(0.025))

    def test_grid_refinement(self) -> None:
        effects = [Effect("a", -0.1, 0.04), Effect("b", 0.2, 0.02), Effect("c", 0.7, 0.1)]
        result = checked_summary(effects, Prior(0.5, 0.25))
        self.assertLessEqual(result["max_grid_refinement_difference"], 2e-5)
        self.assertLess(result["cr95_lower"], result["median_or"])
        self.assertGreater(result["cr95_upper"], result["median_or"])

    def test_prior_predictive_symmetry(self) -> None:
        lower, upper = prior_predictive_interval(Prior(0.5, 0.25))
        self.assertAlmostEqual(lower * upper, 1)
        self.assertLess(lower, 1)
        self.assertGreater(upper, 1)

    def test_invalid_prior_and_duplicate_study(self) -> None:
        with self.assertRaises(ValueError):
            Prior(0, 0.25)
        with self.assertRaises(ValueError):
            fit_bayesian([Effect("a", 0, 1), Effect("a", 0, 1)], Prior(0.5, 0.25))


class PairedSimulationTests(unittest.TestCase):
    def test_distinct_decisions(self) -> None:
        mean = np.array([0.0, 0.0, 0.08, 0.4])
        se = np.array([0.5, 0.02, 0.01, 0.02])
        significant, equivalent = decisions(mean, se, 99, 0.2)
        np.testing.assert_array_equal(significant, [False, False, True, True])
        np.testing.assert_array_equal(equivalent, [False, True, True, False])

    def test_null_calibration(self) -> None:
        scenario = Scenario(48, 0.5, 0)
        row = simulate(scenario, replicates=10000, seed=17, margins=(0.2,))[0]
        self.assertAlmostEqual(exact_detection_power(scenario), 0.05)
        self.assertLess(abs(float(row["significant"]) - 0.05), 0.015)
        self.assertLess(abs(float(row["coverage"]) - 0.95), 0.015)

    def test_power_against_noncentral_t(self) -> None:
        scenario = Scenario(96, 0.8, 0.2)
        row = simulate(scenario, replicates=10000, seed=81, margins=(0.2,))[0]
        power = exact_detection_power(scenario)
        assert power is not None
        self.assertLess(abs(float(row["significant"]) - power), 0.025)

    def test_mixture_and_reproducibility(self) -> None:
        scenario = Scenario(48, 0.5, -0.6, 0.5, 0.6, "opposite-effects-zero-mean")
        self.assertEqual(scenario.true_mean, 0)
        self.assertIsNone(exact_detection_power(scenario))
        a = simulate(scenario, replicates=1000, seed=42, margins=(0.2,))
        b = simulate(scenario, replicates=1000, seed=42, margins=(0.2,))
        self.assertEqual(a, b)
        self.assertTrue(math.isclose(sum(float(a[0][key]) for key in
            ("significant_only", "equivalent_only", "both", "neither")), 1))

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            Scenario(48, 1, 0)
        with self.assertRaises(ValueError):
            decisions(np.array([0.0]), np.array([0.0]), 48, 0.2)


if __name__ == "__main__":
    unittest.main()
