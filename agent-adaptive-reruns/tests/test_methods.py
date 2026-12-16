"""The estimators and rules on cases with a known answer."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402
import rerun_rule  # noqa: E402


class Moments(unittest.TestCase):
    def test_unbiased(self):
        rng = np.random.default_rng(0)
        p = np.full(400_000, 0.3)
        y = (rng.random((len(p), 4)) < p[:, None]).astype(float)
        for a, b in ((1, 1), (2, 2), (3, 1), (2, 0)):
            self.assertAlmostEqual(common.moment(y, a, b).mean(), 0.3**a * 0.7**b, delta=0.002)

    def test_settled_facts_by_hand(self):
        y = np.array([[1, 1, 1, 0]], dtype=float)  # 3 of 6 pairs agree, and each time the other pair splits
        agree, broke, quiet, loud = common.settled_facts(y, 2)[:, 0]
        self.assertAlmostEqual(agree, 0.5)
        self.assertAlmostEqual(broke, 0.5)
        self.assertAlmostEqual(quiet, 0.25)
        self.assertAlmostEqual(loud, 0.0)


class Arcsine(unittest.TestCase):
    """Closed forms when task pass rates follow Beta(1/2, 1/2)."""

    def setUp(self):
        self.p = beta.ppf((np.arange(400_000) + 0.5) / 400_000, 0.5, 0.5)

    def test_next_run(self):
        for s in (1, 4, 7):
            p, q = self.p, 1 - self.p
            ratio = (p**s * q + q**s * p).sum() / (p**s + q**s).sum()
            self.assertAlmostEqual(ratio, 1 / (2 * (s + 1)), places=3)

    def test_ceiling(self):
        for s, value in ((2, 8 / 3), (3, 16 / 3), (4, 64 / 7)):
            p, q = self.p, 1 - self.p
            self.assertAlmostEqual((p * q).mean() / (p**s * q**2 + q**s * p**2).mean(), value, places=2)

    def test_screen_floor(self):
        rng = np.random.default_rng(1)
        p = rng.beta(0.5, 0.5, size=40)
        passes = rng.binomial(2, p, size=(200_000, 40))
        rate = np.where(passes == 1, p, passes / 2)  # split tasks rerun for ever
        variance, bias = common.screen_floor(p[None, :], 2)
        error = rate.sum(1) - p.sum()
        self.assertAlmostEqual(error.mean(), bias[0], delta=0.02)
        self.assertAlmostEqual(error.var(), variance[0], delta=0.03)


class Rules(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.p = self.rng.beta(0.5, 0.5, size=(50, 60))

    def test_budgets_are_spent(self):
        budgets = (3, 4, 8)
        for rule in (
            common.even(self.p, budgets, self.rng),
            common.drop_settled(self.p, budgets, self.rng, 2),
            common.proportional(self.p, budgets, self.rng),
        ):
            for budget, (passes, runs) in zip(budgets, rule, strict=True):
                self.assertTrue((runs.sum(1) == budget * 60).all())
                self.assertTrue(((passes >= 0) & (passes <= runs) & (runs >= 2)).all())

    def test_dropped_tasks_stay_dropped(self):
        *_, (passes, runs) = common.drop_settled(self.p, (3, 9), self.rng, 2)
        settled = runs == 2
        self.assertTrue(np.isin(passes[settled], (0, 2)).all())

    def test_spread_keeps_totals(self):
        target = self.rng.random((200, 30))
        target *= 45 / target.sum(1, keepdims=True)
        whole = common.spread(target, self.rng)
        self.assertTrue((whole.sum(1) == 45).all())
        self.assertLess(np.abs(whole - target).max(), 1.0)

    def test_published_rule(self):
        passes, runs = np.array([2, 1, 0]), np.array([2, 2, 2])
        noise = rerun_rule.noise(passes, runs)
        self.assertTrue((noise > 0).all())
        np.testing.assert_allclose(noise, common.expected_noise(passes, runs))
        extra = rerun_rule.next_round(passes, runs, 300)
        self.assertEqual(extra.sum(), 300)
        total = runs + extra
        self.assertAlmostEqual(total[1] / total[0], np.sqrt(noise[1] / noise[0]), delta=0.02)
        self.assertEqual(rerun_rule.next_round(passes, runs, 1).tolist(), [0, 1, 0])


class Boundaries(unittest.TestCase):
    def test_against_published_constants(self):
        # Jennison and Turnbull (2000), table 2.3, two-sided alpha 0.05
        for looks, constant in ((2, 1.977), (3, 2.004), (4, 2.024), (5, 2.040)):
            self.assertAlmostEqual(common.obrien_fleming(looks)[-1], constant, delta=0.006)


if __name__ == "__main__":
    unittest.main()
