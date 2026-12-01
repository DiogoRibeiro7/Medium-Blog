"""Tests of the simulation, the methods and the evaluation on cases where the answer is known.

python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breaks_core as B  # noqa: E402

SMALL = B.Design(n_obs=81, first_origin=60, burn_in=50, rolling_window=15)


def ols(x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Reference OLS of z on (1, x): intercept, slope, sum of squared residuals."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, z, rcond=None)
    resid = z - X @ coef
    return float(coef[0]), float(coef[1]), float(resid @ resid)


class TestValidation(unittest.TestCase):
    def test_design_rejects_bad_values(self):
        for kwargs in (
            {"n_obs": 100, "first_origin": 99},
            {"rolling_window": 2},
            {"trim": 0.5},
            {"level": 1.0},
            {"alpha_grid": (0.0, 0.5)},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                B.Design(**kwargs)

    def test_scenario_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            B.Scenario("x", "x", "none", tau=10)
        with self.assertRaises(ValueError):
            B.Scenario("x", "x", "mean", tau=10, delta=0.0)
        with self.assertRaises(ValueError):
            B.Scenario("x", "x", "variance", tau=10, sigma_after=1.0)
        with self.assertRaises(ValueError):
            B.Scenario("x", "x", "persistence", tau=10, phi_after=1.0)
        with self.assertRaises(ValueError):
            B.Scenario("x", "x", phi=1.0)

    def test_panel_shape_and_finiteness_are_checked(self):
        with self.assertRaises(ValueError):
            B.naive(np.zeros((3, 10)), SMALL)
        y = np.zeros((3, SMALL.n_obs))
        y[0, 5] = np.nan
        with self.assertRaises(ValueError):
            B.ar_expanding(y, SMALL)

    def test_interval_quantile(self):
        self.assertAlmostEqual(B.Design().z, 1.6448536269514722, places=12)


class TestSimulation(unittest.TestCase):
    def test_first_replications_do_not_depend_on_how_many_are_drawn(self):
        sc = B.Scenario("m", "m", "mean", tau=40, delta=1.0, innovations="t5")
        a = B.simulate(sc, SMALL, 20, 7).y
        b = B.simulate(sc, SMALL, 200, 7).y
        np.testing.assert_array_equal(a, b[:20])

    def test_stationary_moments(self):
        d = B.Design(n_obs=301, first_origin=240, burn_in=200)
        y = B.simulate(B.Scenario("n", "n", phi=0.6), d, 4000, 1).y
        self.assertAlmostEqual(y.var(), 1 / (1 - 0.36), delta=0.03)
        r1 = np.mean(y[:, 1:] * y[:, :-1]) / np.mean(y * y)
        self.assertAlmostEqual(r1, 0.6, delta=0.01)

    def test_level_shift_moves_the_mean(self):
        sc = B.Scenario("m", "m", "mean", tau=40, delta=2.0)
        y = B.simulate(sc, SMALL, 4000, 2).y
        self.assertAlmostEqual(y[:, 50:].mean(), 2.0, delta=0.03)
        self.assertAlmostEqual(y[:, :30].mean(), 0.0, delta=0.03)

    def test_oracle_error_is_the_scaled_innovation(self):
        sc = B.Scenario("v", "v", "variance", tau=70, sigma_after=2.0)
        panel = B.simulate(sc, SMALL, 3000, 3)
        f, scale = B.oracle(panel, SMALL)
        err = panel.y[:, SMALL.targets] - f
        z = err / scale
        self.assertAlmostEqual(np.mean(z * z), 1.0, delta=0.02)
        self.assertAlmostEqual(np.mean(np.abs(z) <= SMALL.z), 0.90, delta=0.01)
        post = SMALL.targets >= 70
        self.assertAlmostEqual(np.mean(err[:, post] ** 2), 4.0, delta=0.15)


class TestMethods(unittest.TestCase):
    def setUp(self):
        sc = B.Scenario("m", "m", "mean", tau=55, delta=1.5)
        self.y = B.simulate(sc, SMALL, 5, 11).y

    def test_expanding_and_rolling_ar_match_reference_ols(self):
        exp = B.ar_expanding(self.y, SMALL)
        rol = B.ar_rolling(self.y, SMALL)
        w = SMALL.rolling_window
        for r in range(self.y.shape[0]):
            for i, t in enumerate(SMALL.origins):
                a, b, ssr = ols(self.y[r, :t], self.y[r, 1 : t + 1])
                self.assertAlmostEqual(exp.mean[r, i], a + b * self.y[r, t], places=9)
                self.assertAlmostEqual(exp.scale[r, i], np.sqrt(ssr / (t - 2)), places=9)
                a, b, ssr = ols(self.y[r, t - w : t], self.y[r, t - w + 1 : t + 1])
                self.assertAlmostEqual(rol.mean[r, i], a + b * self.y[r, t], places=9)
                self.assertAlmostEqual(rol.scale[r, i], np.sqrt(ssr / (w - 2)), places=9)

    def test_naive_and_mean(self):
        nv = B.naive(self.y, SMALL)
        mn = B.historical_mean(self.y, SMALL)
        for i, t in enumerate(SMALL.origins):
            np.testing.assert_allclose(nv.mean[:, i], self.y[:, t])
            d = np.diff(self.y[:, : t + 1], axis=1)
            np.testing.assert_allclose(nv.scale[:, i], np.sqrt(np.mean(d * d, axis=1)))
            np.testing.assert_allclose(mn.mean[:, i], self.y[:, : t + 1].mean(axis=1))
            np.testing.assert_allclose(mn.scale[:, i], self.y[:, : t + 1].std(axis=1, ddof=1))

    def test_exponential_smoothing_matches_a_plain_loop(self):
        fc = B.exponential_smoothing(self.y, SMALL)
        for r in range(self.y.shape[0]):
            for i, t in enumerate(SMALL.origins):
                best = None
                for a in SMALL.alpha_grid:
                    level, sse = self.y[r, 0], 0.0
                    for s in range(1, t + 1):
                        e = self.y[r, s] - level
                        sse += e * e
                        level += a * e
                    if best is None or sse < best[0] - 1e-12:
                        best = (sse, level, a)
                self.assertAlmostEqual(fc.mean[r, i], best[1], places=9)
                self.assertAlmostEqual(fc.scale[r, i], np.sqrt(best[0] / t), places=9)
                self.assertAlmostEqual(fc.diagnostics["alpha"][r, i], best[2])

    def test_sup_f_matches_brute_force(self):
        t = 70
        f, k, h = B.sup_f(self.y, t, 0.15)
        for r in range(self.y.shape[0]):
            x, z = self.y[r, :t], self.y[r, 1 : t + 1]
            ssr0 = ols(x, z)[2]
            best = (-np.inf, None)
            for kk in range(h + 1, t - h + 2):
                ssr = ols(x[: kk - 1], z[: kk - 1])[2] + ols(x[kk - 1 :], z[kk - 1 :])[2]
                stat = ((ssr0 - ssr) / 2) / (ssr / (t - 4))
                if stat > best[0]:
                    best = (stat, kk)
            self.assertAlmostEqual(f[r], best[0], places=7)
            self.assertEqual(k[r], best[1])

    def test_break_method_limits(self):
        never = B.ar_break(self.y, SMALL, critical_value=1e12)
        exp = B.ar_expanding(self.y, SMALL)
        np.testing.assert_array_equal(never.mean, exp.mean)
        self.assertFalse(never.diagnostics["reject"].any())
        always = B.ar_break(self.y, SMALL, critical_value=1e-9)
        self.assertTrue(always.diagnostics["reject"].all())
        for r in range(self.y.shape[0]):
            for i, t in enumerate(SMALL.origins):
                k = always.diagnostics["break_obs"][r, i]
                a, b, ssr = ols(self.y[r, k - 1 : t], self.y[r, k : t + 1])
                self.assertAlmostEqual(always.mean[r, i], a + b * self.y[r, t], places=9)
                self.assertAlmostEqual(always.scale[r, i], np.sqrt(ssr / (t - k + 1 - 2)), places=9)


class TestEvaluation(unittest.TestCase):
    def test_win_shares_split_ties(self):
        mse = np.array([[1.0, 2.0, 1.0], [1.0, 1.0, 3.0], [2.0, 3.0, 4.0]])
        np.testing.assert_allclose(B.win_shares(mse), [(0.5 + 0 + 1) / 3, (0.5 + 1 + 0) / 3, 0.0])

    def test_relative_msfe_and_interval(self):
        rng = np.random.default_rng(0)
        o = rng.chisquare(5, 500)
        m = 1.2 * o
        boot = B.bootstrap_indices(500, 300, 1)
        ratio, lo, hi = B.relative_msfe(m, o, boot)
        self.assertAlmostEqual(ratio, 1.2, places=12)
        self.assertAlmostEqual(lo, 1.2, places=9)
        self.assertAlmostEqual(hi, 1.2, places=9)
        ratio, lo, hi = B.relative_msfe(m + rng.normal(0, 1, 500), o, boot)
        self.assertLess(lo, ratio)
        self.assertGreater(hi, ratio)

    def test_diebold_mariano(self):
        rng = np.random.default_rng(3)
        e = rng.normal(size=(4000, 60))
        stat, p = B.diebold_mariano(e, rng.normal(size=(4000, 60)))
        self.assertAlmostEqual(np.mean(p < 0.05), 0.05, delta=0.012)
        stat, p = B.diebold_mariano(e, e)
        self.assertTrue(np.all(stat == 0) and np.all(p == 1))
        stat, p = B.diebold_mariano(2 * e, e)
        self.assertTrue(np.all(stat > 0))
        d = (2 * e) ** 2 - e**2
        np.testing.assert_allclose(stat, d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(60)))

    def test_regret(self):
        self.assertAlmostEqual(B.selection_regret(np.array([0.5, 0.5]), np.array([1.0, 1.4])), 0.2)

    def test_stable_world_matches_theory(self):
        """Without a break, the naive forecast's relative MSFE is 2/(1+phi) and the
        historical mean's is 1/(1-phi^2), up to estimation error that vanishes with t."""
        d = B.Design()
        phi = 0.6
        panel = B.simulate(B.Scenario("n", "n", phi=phi), d, 3000, 5)
        fo, so = B.oracle(panel, d)
        eo = panel.y[:, d.targets] - fo
        mo = B.per_replication_mse(eo)
        for fc, theory in ((B.naive(panel.y, d), 2 / (1 + phi)), (B.historical_mean(panel.y, d), 1 / (1 - phi**2))):
            err, _ = B.errors_and_coverage(panel.y, fc, d)
            self.assertAlmostEqual(B.per_replication_mse(err).mean() / mo.mean(), theory, delta=0.03 * theory)

    def test_null_rejection_rate_is_about_five_percent(self):
        d = B.Design()
        crit, _ = B.null_critical_value(d, 3000, 0.6, 21)
        y = B.simulate(B.Scenario("n", "n", phi=0.6), d, 3000, 22).y
        f, _, _ = B.sup_f(y, d.first_origin, d.trim)
        self.assertAlmostEqual(np.mean(f > crit), 0.05, delta=0.015)


if __name__ == "__main__":
    unittest.main()
