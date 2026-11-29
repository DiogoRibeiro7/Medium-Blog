"""Numerical, design and source-integrity checks for the reproduction."""
from __future__ import annotations

import hashlib
import math
import unittest

import numpy as np

from fetch_data import verify
from meta_analysis import (
    Effect,
    combine_strata,
    fit,
    leave_one_out,
    weighted_statistics,
)


class MetaAnalysisTests(unittest.TestCase):
    def test_digest(self) -> None:
        payload = b"example"
        verify(payload, hashlib.sha256(payload).hexdigest())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(payload + b"x", hashlib.sha256(payload).hexdigest())

    def test_log_or_and_ci(self) -> None:
        effect = Effect.from_or("a", 2, 1, 4)
        self.assertAlmostEqual(effect.log_or, math.log(2))
        self.assertAlmostEqual(math.sqrt(effect.variance), math.log(2) / 1.959963984540054)
        with self.assertRaises(ValueError):
            Effect.from_or("a", 1, 2, 3)

    def test_strata(self) -> None:
        combined = combine_strata([Effect("a", 0.2, 0.04), Effect("a", 0.8, 0.12)])
        self.assertAlmostEqual(combined.log_or, 0.35)
        self.assertAlmostEqual(combined.variance, 0.03)
        with self.assertRaises(ValueError):
            combine_strata([Effect("a", 0, 1), Effect("b", 0, 1)])

    def test_equal_variance_closed_form(self) -> None:
        effects = [Effect("a", -1, 0.1), Effect("b", 0, 0.1), Effect("c", 1, 0.1)]
        for method in ("pm", "dl"):
            model = fit(effects, method)
            self.assertAlmostEqual(model.mean, 0)
            self.assertAlmostEqual(model.tau2, 0.9)
            self.assertAlmostEqual(model.hk_scale, 1)
            self.assertAlmostEqual(model.i2, 0.9)
        common = fit(effects, "common")
        self.assertAlmostEqual(common.tau2, 0)
        self.assertAlmostEqual(common.se_wald, math.sqrt(0.1 / 3))

    def test_pm_root_unequal_variances(self) -> None:
        effects = [Effect("a", -0.5, 0.02), Effect("b", 0.1, 0.05), Effect("c", 0.8, 0.03)]
        model = fit(effects)
        _, q, _ = weighted_statistics(
            np.array([e.log_or for e in effects]),
            np.array([e.variance for e in effects]),
            model.tau2,
        )
        self.assertAlmostEqual(q, 2, places=10)
        self.assertIsNotNone(model.pi_t)
        self.assertIsNotNone(model.pi_normal)
        self.assertLess(model.pi_t[0], model.pi_normal[0])

    def test_zero_heterogeneity_and_modified_hk(self) -> None:
        model = fit([Effect("a", 0.1, 1), Effect("b", 0.2, 1), Effect("c", 0.3, 1)])
        self.assertEqual(model.tau2, 0)
        self.assertEqual(model.i2, 0)
        self.assertLess(model.hk_scale, 1)
        self.assertLess(model.ci_modified_hk[0], model.ci_hk[0])

    def test_independent_study_validation(self) -> None:
        with self.assertRaises(ValueError):
            fit([Effect("a", 0, 1), Effect("a", 0, 1)])
        with self.assertRaises(ValueError):
            Effect("a", 0, 0)
        with self.assertRaises(ValueError):
            Effect("a", float("nan"), 1)

    def test_leave_one_out(self) -> None:
        effects = [Effect("a", 0, 1), Effect("b", 1, 1), Effect("c", 2, 1)]
        result = leave_one_out(effects)
        self.assertEqual(set(result), {"a", "b", "c"})
        self.assertAlmostEqual(result["a"].mean, 1.5)
        self.assertIsNone(result["a"].pi_t)


if __name__ == "__main__":
    unittest.main()
