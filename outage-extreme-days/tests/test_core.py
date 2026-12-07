from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extremes import fit_gpd, hill, ieee_threshold, lognormal_exceedance, major_event_days  # noqa: E402


class TestIEEE(unittest.TestCase):
    def test_threshold_by_hand(self) -> None:
        x = np.array([0.0, 1.0, np.e, np.e**2])
        th = ieee_threshold(x)
        self.assertEqual(th.days, 3)  # the zero day is left out
        self.assertAlmostEqual(th.alpha, 1.0)
        self.assertAlmostEqual(th.beta, 1.0)
        self.assertAlmostEqual(th.value, np.exp(3.5))

    def test_lognormal_days_exceed_at_the_nominal_rate(self) -> None:
        rng = np.random.default_rng(1)
        idx = pd.date_range("2000-01-01", "2029-12-31", freq="D")
        s = pd.Series(np.exp(rng.normal(1.0, 0.8, len(idx))), index=idx)
        med = major_event_days(s)
        self.assertEqual(sorted(set(med.index.year))[0], 2005)
        self.assertAlmostEqual(med.med.mean(), lognormal_exceedance(), delta=0.0015)
        self.assertAlmostEqual(lognormal_exceedance() * 365, 2.27, places=2)


class TestTails(unittest.TestCase):
    def test_gpd_recovers_known_parameters(self) -> None:
        rng = np.random.default_rng(2)
        from scipy import stats

        y = stats.genpareto.rvs(0.3, scale=2.0, size=20000, random_state=rng)
        fit = fit_gpd(y, 0.0)
        self.assertAlmostEqual(fit.xi, 0.3, delta=0.03)
        self.assertAlmostEqual(fit.sigma, 2.0, delta=0.06)
        self.assertLess(fit.xi_se, 0.02)

    def test_return_level_inverts_the_survival(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.pareto(2.0, 50000) + 1
        fit = fit_gpd(x, np.quantile(x, 0.9))
        level = fit.return_level(per_period=100, periods=10)
        self.assertAlmostEqual(fit.survival(level) * 100 * 10, 1.0, places=6)

    def test_hill_recovers_a_pareto_index(self) -> None:
        rng = np.random.default_rng(4)
        x = rng.pareto(1.5, 100000) + 1
        self.assertAlmostEqual(hill(x, 2000), 1.5, delta=0.08)


if __name__ == "__main__":
    unittest.main()
