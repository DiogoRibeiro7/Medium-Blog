"""Tests on small fixed inputs: no downloads, no derived tables."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battery import Battery, profit, schedule  # noqa: E402
from evaluation import bootstrap_capture_diff, concentration, day_rank_corr, score  # noqa: E402
from features import Panel, easter, holidays, last_known, nth_weekday  # noqa: E402
from fetch import clock_change_days  # noqa: E402
from forecasters import naive, ridge_fit, spo_grad  # noqa: E402


def peak_day(low: float = 0.0, high: float = 100.0) -> np.ndarray:
    p = np.full(24, 50.0)
    p[0:3], p[18:21] = low, high
    return p


class BatteryTest(unittest.TestCase):
    def test_one_cycle_against_hand_calculation(self) -> None:
        b = Battery()
        s = schedule(peak_day()[None, :], b)
        # 2 MWh stored, delivered with efficiency eta: 2 * eta MWh sold at 100, bought at 0
        self.assertAlmostEqual(profit(peak_day()[None, :], s)[0], 100 * 2 * b.eta, places=6)
        self.assertAlmostEqual(s[0, 0].sum(), 2 / b.eta, places=6)
        self.assertTrue((s[0, 0, 18:] < 1e-9).all() and (s[0, 1, :18] < 1e-9).all())

    def test_flat_prices_do_not_pay_for_the_losses(self) -> None:
        s = schedule(np.full((1, 24), 40.0))
        self.assertAlmostEqual(profit(np.full((1, 24), 40.0), s)[0], 0.0, places=9)

    def test_small_spread_below_the_round_trip_loss(self) -> None:
        p = np.full(24, 90.0)
        p[18:21] = 100.0  # 100 * 0.85 < 90: a cycle loses money
        self.assertAlmostEqual(profit(p[None, :], schedule(p[None, :]))[0], 0.0, places=9)

    def test_decision_does_not_change_under_positive_scaling(self) -> None:
        rng = np.random.default_rng(1)
        p = rng.normal(60, 25, size=(10, 24))
        self.assertTrue(np.allclose(profit(p, schedule(p)), profit(p, schedule(3.7 * p)), atol=1e-6))

    def test_days_solved_together_equal_days_solved_alone(self) -> None:
        rng = np.random.default_rng(2)
        p = rng.normal(60, 25, size=(70, 24))
        together = profit(p, schedule(p))
        alone = np.array([profit(p[i : i + 1], schedule(p[i : i + 1]))[0] for i in range(len(p))])
        self.assertTrue(np.allclose(together, alone, atol=1e-6))

    def test_perfect_foresight_is_an_upper_bound(self) -> None:
        rng = np.random.default_rng(3)
        p = rng.normal(60, 25, size=(30, 24))
        f = p + rng.normal(0, 15, size=p.shape)
        self.assertTrue((profit(p, schedule(f)) <= profit(p, schedule(p)) + 1e-6).all())


class SpoTest(unittest.TestCase):
    def test_gradient_vanishes_at_the_truth(self) -> None:
        rng = np.random.default_rng(4)
        target = rng.normal(0, 1, size=(5, 24))
        g = spo_grad(target, target, schedule(target), Battery())
        self.assertTrue(np.allclose(g, 0.0, atol=1e-8))

    def test_gradient_pushes_a_wrong_peak_down(self) -> None:
        truth = peak_day()[None, :] / 50
        wrong = truth.copy()
        wrong[0, 18:21], wrong[0, 6:9] = 1.0, 2.0  # forecast puts the peak in the morning
        g = spo_grad(wrong, truth, schedule(truth), Battery())
        self.assertGreater(g[0, 6:9].sum(), 0)  # raising the loss, so gradient descent lowers the false peak
        self.assertLess(g[0, 18:21].sum(), 0)


class CalendarTest(unittest.TestCase):
    def test_easter_and_us_holidays(self) -> None:
        self.assertEqual(easter(2024), date(2024, 3, 31))
        self.assertEqual(easter(2025), date(2025, 4, 20))
        self.assertEqual(nth_weekday(2024, 11, 3, 4), date(2024, 11, 28))
        self.assertEqual(nth_weekday(2025, 5, 0, -1), date(2025, 5, 26))
        self.assertIn(date(2024, 5, 9), holidays("de", range(2024, 2025)))  # Ascension
        self.assertIn(date(2024, 6, 19), holidays("tx", range(2024, 2025)))

    def test_clock_changes(self) -> None:
        de = clock_change_days("Europe/Berlin")
        self.assertIn(pd.Timestamp("2024-03-31"), de)
        self.assertIn(pd.Timestamp("2024-10-27"), de)
        self.assertIn(pd.Timestamp("2024-11-03"), clock_change_days("America/Chicago"))


class FeatureTest(unittest.TestCase):
    def test_last_known_falls_back_over_a_missing_day(self) -> None:
        a = np.arange(5 * 24, dtype=float).reshape(5, 24)
        a[2] = np.nan
        lag = last_known(a, 1, 2)
        self.assertTrue(np.isnan(lag[0]).all())
        self.assertTrue(np.array_equal(lag[3], a[1]))  # day 2 is missing, so day 3 sees day 1
        self.assertTrue(np.array_equal(lag[4], a[3]))

    def test_naive_uses_the_last_earlier_day(self) -> None:
        dates = pd.DatetimeIndex(["2024-03-29", "2024-03-30", "2024-04-01"])
        price = np.arange(3 * 24, dtype=float).reshape(3, 24)
        empty = np.zeros((3, 24, 1))
        panel = Panel("de", dates, price, np.zeros(3), np.ones(3), empty, empty, ["x"], ["x"])
        self.assertTrue(np.array_equal(naive(panel, np.array([2]), 1)[0], price[1]))

    def test_ridge_recovers_a_linear_rule(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=(400, 24, 3))
        y = 0.5 + x @ np.array([1.0, -2.0, 0.0])
        coef = ridge_fit(x, y, 1e-6)
        self.assertTrue(np.allclose(coef[:, 0], 0.5, atol=1e-6))
        self.assertTrue(np.allclose(coef[:, 1:], [1.0, -2.0, 0.0], atol=1e-6))


class EvaluationTest(unittest.TestCase):
    def test_rank_correlation(self) -> None:
        a = np.arange(24, dtype=float)[None, :]
        self.assertAlmostEqual(day_rank_corr(a, a)[0], 1.0)
        self.assertAlmostEqual(day_rank_corr(a, -a)[0], -1.0)
        self.assertEqual(day_rank_corr(a, np.zeros((1, 24)))[0], 0.0)

    def test_perfect_forecast_captures_everything(self) -> None:
        rng = np.random.default_rng(6)
        p = rng.normal(60, 25, size=(20, 24))
        best = profit(p, schedule(p))
        self.assertAlmostEqual(score(p, p, best, Battery()).capture, 1.0, places=9)

    def test_bootstrap_of_identical_strategies(self) -> None:
        dates = pd.date_range("2024-01-01", periods=70, freq="D")
        a = np.linspace(1, 2, 70)
        d, lo, hi, _ = bootstrap_capture_diff(a, a, a + 1, dates, reps=200)
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))

    def test_concentration(self) -> None:
        c = concentration(np.array([10.0] + [1.0] * 99), shares=(0.01,))
        self.assertAlmostEqual(c[0.01], 10 / 109)


if __name__ == "__main__":
    unittest.main()
