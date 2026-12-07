"""Checks of the competing-risks estimators on cases worked by hand or simulated with known answers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competing import aalen_johansen, cox, kaplan_meier, logit, naive_incidence, step_at  # noqa: E402


class AalenJohansenTest(unittest.TestCase):
    def test_small_example_by_hand(self) -> None:
        # times 1..6, outcomes: 1, 2, censored, 1, 2, censored
        t = np.array([1, 2, 3, 4, 5, 6], dtype=float)
        e = np.array([1, 2, 0, 1, 2, 0])
        inc = aalen_johansen(t, e)
        # t=1: n=6, S=5/6, F1=1/6. t=2: n=5, F2=(5/6)(1/5)=1/6, S=4/6. t=3 censored.
        # t=4: n=3, F1 += (4/6)(1/3) = 2/9, S = (4/6)(2/3) = 4/9. t=5: n=2, F2 += (4/9)(1/2), S = 2/9
        self.assertAlmostEqual(inc.at(1, 1.0), 1 / 6)
        self.assertAlmostEqual(inc.at(2, 2.5), 1 / 6)
        self.assertAlmostEqual(inc.at(1, 4.0), 1 / 6 + 2 / 9)
        self.assertAlmostEqual(inc.at(2, 5.0), 1 / 6 + 2 / 9)
        self.assertAlmostEqual(inc.waiting(5.0), 2 / 9)

    def test_curves_and_survival_add_to_one(self) -> None:
        rng = np.random.default_rng(1)
        t = rng.exponential(3, 2000).round(1)
        e = rng.choice([0, 1, 2, 3], 2000, p=[0.2, 0.3, 0.4, 0.1])
        inc = aalen_johansen(t, e)
        total = inc.survival + sum(inc.cif.values())
        self.assertTrue(np.allclose(total, 1.0))

    def test_single_outcome_equals_one_minus_kaplan_meier(self) -> None:
        rng = np.random.default_rng(2)
        t = rng.exponential(2, 500).round(2)
        e = rng.choice([0, 1], 500, p=[0.3, 0.7])
        inc = aalen_johansen(t, e)
        times, s = kaplan_meier(t, e)
        for x in (0.5, 1.0, 2.0, 5.0):
            self.assertAlmostEqual(inc.at(1, x), 1 - step_at(times, s, x))

    def test_naive_estimate_exceeds_cumulative_incidence(self) -> None:
        rng = np.random.default_rng(3)
        t = rng.exponential(2, 3000)
        e = rng.choice([0, 1, 2], 3000, p=[0.2, 0.3, 0.5])
        inc = aalen_johansen(t, e)
        for x in (1.0, 3.0, 8.0):
            self.assertGreater(naive_incidence(t, e, 1, x), inc.at(1, x))

    def test_integer_weights_equal_repeated_rows(self) -> None:
        t = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
        e = np.array([1, 0, 2, 1, 0])
        w = np.array([2, 1, 3, 1, 2])
        a = aalen_johansen(t, e, w)
        b = aalen_johansen(np.repeat(t, w), np.repeat(e, w))
        for k in (1, 2):
            self.assertTrue(np.allclose(a.cif[k], b.cif[k]))


class RegressionTest(unittest.TestCase):
    def test_cox_recovers_a_known_hazard_ratio(self) -> None:
        rng = np.random.default_rng(4)
        n = 6000
        x = np.column_stack([rng.integers(0, 2, n), rng.normal(size=n)])
        rate = 0.5 * np.exp(0.7 * x[:, 0] - 0.4 * x[:, 1])
        t_event = rng.exponential(1 / rate)
        t_cens = rng.uniform(0, 4, n)
        t = np.minimum(t_event, t_cens).round(2)  # rounding creates ties
        d = (t_event <= t_cens).astype(int)
        fit = cox(t, d, x, ["a", "b"])
        self.assertAlmostEqual(fit.beta[0], 0.7, delta=0.06)
        self.assertAlmostEqual(fit.beta[1], -0.4, delta=0.04)
        self.assertTrue(np.all(fit.se > 0))

    def test_logit_recovers_known_coefficients(self) -> None:
        rng = np.random.default_rng(5)
        n = 20000
        x = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
        p = 1 / (1 + np.exp(-(x @ np.array([-1.0, 0.5, 0.8]))))
        y = rng.uniform(size=n) < p
        fit = logit(y, x, ["const", "z", "g"])
        self.assertTrue(np.allclose(fit.beta, [-1.0, 0.5, 0.8], atol=0.06))


if __name__ == "__main__":
    unittest.main()
