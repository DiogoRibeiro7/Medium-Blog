"""The ageing methods against panels simulated with a known answer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ageing_core as ac  # noqa: E402


class TestAnchored(unittest.TestCase):
    def test_anchor_separates_ageing_from_a_period_trend(self):
        rng = np.random.default_rng(3)
        d = ac.simulate_panel(500, (2001, 2022), -0.008, 0.0, 0.10, 0.02, rng, period_trend=-0.006)
        # no ageing over ages 3-5, so the anchor's assumption holds; decline from age 5 on
        a = d["age"].clip(lower=5)
        d["log_pr"] = d["log_pr"] - (-0.008) * d["age"] + (-0.008) * (a - 5)
        prof, slope = ac.anchored_age_profile(d, "log_pr", 15, flat=(3, 5))
        self.assertAlmostEqual(slope, -0.008, delta=0.0015)
        within = ac.within_slope(d.log_pr.to_numpy(), d.age.to_numpy(), d.unit.to_numpy())
        self.assertLess(within, -0.010)  # without year effects the period trend is read as ageing


class TestBasics(unittest.TestCase):
    def test_capacity_factor(self):
        cf = ac.capacity_factor(np.array([8760.0, 8784.0]), np.array([1.0, 1.0]), np.array([2023, 2024]))
        np.testing.assert_allclose(cf, [1.0, 1.0])

    def test_lifetime_effect(self):
        self.assertEqual(ac.lifetime_effect(0.0, 20, 0.05), (0.0, 0.0))
        lost, uplift = ac.lifetime_effect(-0.02, 2, 0.0)
        self.assertAlmostEqual(lost, (1 - np.exp(-0.02)) / 2)
        self.assertAlmostEqual(uplift, 2 / (1 + np.exp(-0.02)) - 1)
        # discounting puts more weight on the early, healthier years, so the cost rises less than output falls
        lost, uplift = ac.lifetime_effect(-0.02, 25, 0.05)
        self.assertLess(uplift, lost / (1 - lost))

    def test_window_change_and_noise_null(self):
        v = np.r_[np.zeros(5), np.ones(5)]
        self.assertEqual(ac.max_window_change(v, 3, 1), (1.0, 5))
        self.assertEqual(ac.max_window_change(v, 3, -1), (0.0, -1))
        # pure noise around a flat line flags rises and falls about equally often
        rng = np.random.default_rng(0)
        series = [rng.normal(0, 0.1, 12) for _ in range(300)]
        up, dn = ac.noise_flag_counts(series, 0.15, 5, rng)
        self.assertGreater(up, 0)
        self.assertLess(abs(up - dn) / (up + dn), 0.15)

    def test_apc_rank_is_one_short(self):
        rng = np.random.default_rng(1)
        d = ac.simulate_panel(40, (2001, 2020), -0.005, 0.0, 0.1, 0.05, rng)
        rank, cols = ac.apc_rank(d.age.to_numpy(), d.year.to_numpy(), d.unit.to_numpy())
        self.assertEqual(rank, cols - 1)


class TestEstimators(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.d = ac.simulate_panel(300, (2001, 2020), -0.006, 0.004, 0.10, 0.04, self.rng)

    def test_mixed_recovers_slope_and_spread(self):
        fit = ac.fit_mixed(self.d, "log_pr ~ age", group="unit")
        self.assertAlmostEqual(fit.slope, -0.006, delta=3 * fit.slope_se + 0.0005)
        self.assertAlmostEqual(fit.slope_sd, 0.004, delta=0.0012)
        self.assertAlmostEqual(fit.resid_sd, 0.04, delta=0.004)

    def test_within_recovers_slope(self):
        b = ac.within_slope(self.d.log_pr.to_numpy(), self.d.age.to_numpy(), self.d.unit.to_numpy())
        self.assertAlmostEqual(b, -0.006, delta=0.0012)

    def test_partial_pooling_shrinks(self):
        fit = ac.fit_mixed(self.d, "log_pr ~ age", group="unit")
        ols = ac.unit_ols_slopes(self.d)
        blup = fit.slope + fit.blups.loc[ols.index, "slope"]
        self.assertLess(blup.std(), ols.std())

    def test_period_trend_looks_like_ageing_without_year_effects(self):
        d = ac.simulate_panel(300, (2001, 2020), 0.0, 0.0, 0.10, 0.04, self.rng, period_trend=-0.004)
        b = ac.within_slope(d.log_pr.to_numpy(), d.age.to_numpy(), d.unit.to_numpy())
        self.assertAlmostEqual(b, -0.004, delta=0.001)  # a period trend is read as ageing

    def test_step_is_identified_with_year_effects(self):
        d = ac.simulate_panel(400, (2001, 2020), -0.005, 0.0, 0.10, 0.03, self.rng, period_trend=0.003)
        d.loc[d.age >= 10, "log_pr"] -= 0.04
        jump, se = ac.step_at(d, "log_pr", 10)
        self.assertAlmostEqual(jump, -0.04, delta=3 * se + 0.003)

    def test_profile_with_year_effects_finds_a_kink(self):
        d = ac.simulate_panel(400, (2001, 2020), 0.0, 0.0, 0.10, 0.02, self.rng, period_trend=0.003)
        d.loc[d.age >= 10, "log_pr"] -= 0.05
        prof = ac.age_profile_with_year_effects(d, "log_pr", 15)
        # removing the line tilts the profile but keeps the jump between age 9 and age 10
        self.assertLess(prof.loc[10] - prof.loc[9], -0.03)


if __name__ == "__main__":
    unittest.main()
