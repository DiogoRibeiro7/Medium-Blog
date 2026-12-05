"""The drought methods against cases whose answer is known by construction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import droughts_core as dc  # noqa: E402


class TestCopula(unittest.TestCase):
    def test_pseudo_obs_are_uniform_within_month(self):
        rng = np.random.default_rng(1)
        month = np.repeat(np.arange(1, 13), 300)
        x = rng.normal(size=month.size) + month * 10  # a strong seasonal cycle
        u = dc.monthly_pseudo_obs(x, month)
        for m in range(1, 13):
            um = u[month == m]
            self.assertAlmostEqual(um.mean(), 0.5, places=6)
            self.assertTrue(np.all((um > 0) & (um < 1)))

    def test_independent_joint_low_is_q_squared(self):
        rng = np.random.default_rng(2)
        u, v = rng.random(400_000), rng.random(400_000)
        self.assertAlmostEqual(dc.joint_low_prob(u, v, 0.1), 0.01, delta=0.0006)

    def test_gaussian_joint_low_matches_simulation(self):
        rng = np.random.default_rng(3)
        rho = 0.5
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=400_000)
        u, v = stats.norm.cdf(z[:, 0]), stats.norm.cdf(z[:, 1])
        self.assertAlmostEqual(dc.joint_low_prob(u, v, 0.1), dc.gaussian_joint_low(rho, 0.1), delta=0.0012)
        self.assertAlmostEqual(dc.normal_scores_corr(u, v), rho, delta=0.01)

    def test_comonotone_tail_coefficient_is_one(self):
        u = np.linspace(0.001, 0.999, 999)
        self.assertAlmostEqual(dc.lower_tail_coef(u, u, 0.1), 1.0, delta=0.01)


class TestRuns(unittest.TestCase):
    def test_runs(self):
        s, n = dc.runs(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool))
        np.testing.assert_array_equal(s, [1, 4, 7])
        np.testing.assert_array_equal(n, [2, 1, 3])

    def test_markov_fit_recovers_parameters(self):
        rng = np.random.default_rng(4)
        m = dc.Markov2(0.05, 0.7)
        x = dc.simulate_markov2(m, 200_000, rng)
        f = dc.fit_markov2(x)
        self.assertAlmostEqual(f.p01, 0.05, delta=0.003)
        self.assertAlmostEqual(f.p11, 0.7, delta=0.01)
        _, lens = dc.runs(x)
        for k in (2, 4, 6):
            self.assertAlmostEqual(np.mean(lens >= k), dc.markov_run_survival(m, np.array(k)), delta=0.02)

    def test_long_runs_under_markov_are_not_flagged(self):
        rng = np.random.default_rng(5)
        x = dc.simulate_markov2(dc.Markov2(0.05, 0.6), 20_000, rng)
        res = dc.long_run_excess(x, 5, 200, rng)
        self.assertGreater(res["p_value"], 0.01)

    def test_seasonal_chain_explains_seasonal_long_runs(self):
        rng = np.random.default_rng(9)
        month = np.tile(np.repeat(np.arange(1, 13), 30), 40)
        p11 = np.where(np.isin(month, [12, 1, 2]), 0.85, 0.3)  # long spells in winter only
        p01 = np.where(np.isin(month, [12, 1, 2]), 0.15, 0.03)
        x = dc.simulate_chain(p01, p11, 0.1, 1, rng)[0]
        hom = dc.long_run_test(x, [10], 200, rng)
        sea = dc.long_run_test(x, [10], 200, rng, month=month)
        self.assertLess(hom[10]["p_value"], 0.05)  # a homogeneous chain is fooled by the seasons
        self.assertGreater(sea[10]["p_value"], 0.05)  # a seasonal chain is not


class TestExtremes(unittest.TestCase):
    def test_rolling_mean(self):
        r = dc.rolling_mean(np.arange(6.0), 3)
        self.assertTrue(np.isnan(r[:2]).all())
        np.testing.assert_allclose(r[2:], [1, 2, 3, 4])

    def test_gev_min_recovers_return_level(self):
        rng = np.random.default_rng(6)
        c, loc, scale = 0.1, -0.2, 0.03  # a GEV for the negated minima
        minima = -stats.genextreme.rvs(c, loc=loc, scale=scale, size=5000, random_state=rng)
        fit = dc.gev_min_fit(minima)
        true = -stats.genextreme.ppf(1 - 1 / 20, c, loc=loc, scale=scale)
        self.assertAlmostEqual(dc.gev_min_return_level(fit, 20), true, delta=0.003)
        # a 20-year minimum is lower than the median minimum
        self.assertLess(true, np.median(minima))


class TestGeography(unittest.TestCase):
    def test_haversine(self):
        # Lisbon to Madrid is about 503 km on the sphere
        self.assertAlmostEqual(float(dc.haversine_km(38.7223, -9.1393, 40.4168, -3.7038)), 503, delta=5)

    def test_exp_decay(self):
        d = np.linspace(0, 3000, 40)
        a, L = dc.fit_exp_decay(d, 0.8 * np.exp(-d / 700))
        self.assertAlmostEqual(a, 0.8, places=3)
        self.assertAlmostEqual(L, 700, delta=1)
        a, L = dc.fit_exp_decay(d, 0.1 + 0.3 * np.exp(-d / 900), floor=0.1)
        self.assertAlmostEqual(a, 0.3, places=3)
        self.assertAlmostEqual(L, 900, delta=1)

    def test_pooling_reduces_independent_droughts(self):
        rng = np.random.default_rng(7)
        cf = rng.gamma(2.0, 0.1, size=(5000, 10))
        p = dc.pooling_curve(cf, 0.5, [1, 10], 20, rng)
        self.assertGreater(p[1], 5 * p[10])


class TestTrend(unittest.TestCase):
    def test_mann_kendall(self):
        rng = np.random.default_rng(8)
        y = np.arange(40) * 0.5 + rng.normal(size=40)
        tau, p, slope = dc.mann_kendall_perm(y, 500, rng)
        self.assertGreater(tau, 0.5)
        self.assertLess(p, 0.01)
        self.assertAlmostEqual(slope, 0.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
