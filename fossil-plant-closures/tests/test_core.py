"""Checks of the survival methods on small cases worked by hand and on simulated fleets with a known answer."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import closures_core as cc  # noqa: E402


def simulate_ph(n: int, log_hr: float, base: float, seed: int, window: tuple[int, int]) -> pd.DataFrame:
    """Units with a binary covariate x and a constant yearly closure probability base · exp(log_hr · x)."""
    rng = np.random.default_rng(seed)
    born = rng.integers(1950, 2020, n)
    x = rng.integers(0, 2, n)
    p = 1 - np.exp(-base * np.exp(log_hr * x))
    life = rng.geometric(p)
    closes = born + life
    w0, w1 = window
    keep = closes >= w0
    d = pd.DataFrame({"born": born, "x": x, "closes": closes})[keep]
    d["entry"] = np.maximum(w0, d.born + 1)
    d["exit"] = np.minimum(d.closes, w1)
    d["event"] = (d.closes <= w1).astype(int)
    return d[d.entry <= d.exit].reset_index(drop=True)


class TestProductLimit(unittest.TestCase):
    def test_hand_case(self):
        # ages 1..3: four units from age 1; closures at 1 and 3, one censored at 2, one censored at 3
        t = cc.product_limit(np.array([1, 1, 1, 1]), np.array([1, 2, 3, 3]), np.array([1, 0, 1, 0]))
        self.assertEqual(t.at_risk.tolist(), [4, 3, 2])
        np.testing.assert_allclose(t.surv.to_numpy(), [0.75, 0.75, 0.375])
        self.assertEqual(cc.median_age(t), 3)

    def test_delayed_entry_recovers_truth_and_naive_does_not(self):
        units, truth = cc.simulate_fleet(20000, 3.0, 50.0, 1930, 2020, (2012, 2025), seed=1)
        ea, xa = (units.entry - units.born).to_numpy(), (units.exit - units.born).to_numpy()
        t = cc.product_limit(ea, xa, units.event.to_numpy())
        naive = cc.product_limit(np.ones_like(ea), xa, units.event.to_numpy())
        for age in (30, 50, 70):
            self.assertAlmostEqual(cc.surv_at(t, age), truth[age], delta=0.03)
        self.assertGreater(cc.surv_at(naive, 50) - truth[50], 0.1)

    def test_conditional_and_closure_probability(self):
        t = cc.product_limit(np.array([1, 1, 1, 1]), np.array([1, 2, 3, 3]), np.array([1, 0, 1, 0]))
        c = cc.conditional(t, 2)
        np.testing.assert_allclose(c.surv.to_numpy(), [1.0, 0.5])
        p = cc.closure_probability(pd.Series([0.1, 0.2], index=[1, 2]), np.array([0, 5]), 2)
        np.testing.assert_allclose(p, [1 - 0.9 * 0.8, 1 - 0.8 * 0.8])

    def test_weights(self):
        t = cc.product_limit(np.array([1, 1]), np.array([1, 2]), np.array([1, 0]), weight=np.array([3.0, 1.0]))
        self.assertAlmostEqual(t.surv.iloc[0], 0.25)


class TestCompetingRisks(unittest.TestCase):
    def test_incidences_add_up_to_one_minus_survival(self):
        rng = np.random.default_rng(2)
        ea = rng.integers(1, 10, 500)
        xa = ea + rng.integers(0, 30, 500)
        cause = rng.choice([0, 1, 2], 500, p=[0.3, 0.4, 0.3])
        ci = cc.cumulative_incidence(ea, xa, cause, (1, 2))
        np.testing.assert_allclose(ci.cif_1 + ci.cif_2, 1 - ci.surv, atol=1e-12)
        km = cc.product_limit(ea, xa, (cause > 0).astype(int), ages=ci.age.to_numpy())
        np.testing.assert_allclose(km.surv.to_numpy(), ci.surv.to_numpy())


class TestHazardModels(unittest.TestCase):
    def setUp(self):
        self.units = simulate_ph(6000, np.log(2.0), 0.03, seed=3, window=(2012, 2025))

    def test_unit_years(self):
        uy = cc.unit_years(self.units)
        self.assertEqual(len(uy), int((self.units.exit - self.units.entry + 1).sum()))
        self.assertEqual(int(uy.closed.sum()), int((self.units.event > 0).sum()))

    def test_discrete_hazard_recovers_hazard_ratio(self):
        uy = cc.unit_years(self.units)
        fit = cc.discrete_hazard(uy, "closed ~ x")
        self.assertAlmostEqual(fit.params["x"], np.log(2.0), delta=0.1)

    def test_cox_with_delayed_entry_recovers_hazard_ratio(self):
        fit = cc.cox_left_truncated(self.units, ["x"])
        self.assertAlmostEqual(fit.params["x"], np.log(2.0), delta=0.1)
        self.assertGreater(fit.ph_test.p.iloc[0], 0.001)


if __name__ == "__main__":
    unittest.main()
