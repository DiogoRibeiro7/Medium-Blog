"""Unit tests for boundaries.py on constructed curves and series (no downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boundaries as B  # noqa: E402
from analysis import breakeven  # noqa: E402

RNG = np.random.default_rng(20261207)


def toy_series(n_years: int = 4) -> np.ndarray:
    """A seasonal temperature series with noise, mean 11 C, amplitude 8 C."""
    days = np.arange(365 * n_years)
    return 11 + 8 * np.sin(2 * np.pi * (days - 110) / 365) + RNG.normal(0, 3, days.size)


def v_curve(temps: np.ndarray) -> B.CityCurve:
    """A curve with a minimum near 18 C, rising on both sides (fitted to a known shape by least squares)."""
    base = B.CityCurve.from_series("toy", temps, np.zeros((1, 5)), np.array([0.0]))
    grid = np.linspace(temps.min(), temps.max(), 200)
    target = 0.02 * np.maximum(18 - grid, 0) + 0.09 * np.maximum(grid - 18, 0) ** 1.5
    coefs, *_ = np.linalg.lstsq(base.basis(grid), target, rcond=None)
    curve = B.CityCurve.from_series("toy", temps, coefs[None, :], np.array([0.0]))
    return B.CityCurve.from_series("toy", temps, coefs[None, :], curve.search_mmt(temps))


class BasisTest(unittest.TestCase):
    def setUp(self) -> None:
        self.knots = np.array([2.0, 9.0, 14.0])
        self.bounds = (-5.0, 25.0)

    def test_partition_of_unity_without_first_column(self) -> None:
        x = np.linspace(-5, 25, 301)
        b = B.bs_basis(x, self.knots, self.bounds)
        self.assertEqual(b.shape, (301, 5))
        self.assertTrue(np.all(b >= -1e-12))
        self.assertTrue(np.all(b.sum(axis=1) <= 1 + 1e-12))
        np.testing.assert_allclose(B.bs_basis(np.array([-5.0]), self.knots, self.bounds), 0.0, atol=1e-12)
        np.testing.assert_allclose(B.bs_basis(np.array([25.0]), self.knots, self.bounds)[0, -1], 1.0, atol=1e-9)

    def test_extrapolation_continues_the_end_polynomials(self) -> None:
        # A quadratic Taylor expansion of a quadratic piece is the piece itself.
        t = np.sort(np.concatenate([[-5.0] * 3, self.knots, [25.0] * 3]))
        ref = BSpline(t, np.eye(6), 2, extrapolate=True)
        x = np.array([-9.0, -6.0, -5.5, 26.0, 30.0])
        np.testing.assert_allclose(B.bs_basis(x, self.knots, self.bounds), ref(x)[:, 1:], atol=1e-10)


class AccountTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temps = toy_series()
        self.curve = v_curve(self.temps)
        self.deaths = np.array([1000.0])

    def test_flat_curve_attributes_nothing(self) -> None:
        flat = B.CityCurve.from_series("flat", self.temps, np.zeros((1, 5)), np.array([10.0]))
        acc = B.attributable_by_day(flat, self.temps, self.deaths, self.temps)
        self.assertAlmostEqual(float(acc.heat.sum() + acc.cold.sum()), 0.0, places=12)

    def test_sides_partition_the_days(self) -> None:
        acc = B.attributable_by_day(self.curve, self.temps, self.deaths, self.temps)
        both = (acc.heat[:, 0] != 0) & (acc.cold[:, 0] != 0)
        self.assertFalse(both.any())
        self.assertTrue(np.all(acc.heat[self.temps < self.curve.mmt[0], 0] == 0))

    def test_no_shift_no_effect(self) -> None:
        eff = B.warming_by_day(self.curve, self.temps, self.deaths, delta=0.0)
        self.assertAlmostEqual(float(np.abs(eff.net()).sum()), 0.0, places=12)

    def test_full_adaptation_cancels_the_shift(self) -> None:
        eff = B.warming_by_day(self.curve, self.temps, self.deaths, delta=1.5, adaptation=1.0)
        self.assertAlmostEqual(float(np.abs(eff.extra_heat).sum() + np.abs(eff.avoided_cold).sum()), 0.0, places=10)

    def test_partial_adaptation_is_a_smaller_shift(self) -> None:
        a = B.warming_by_day(self.curve, self.temps, self.deaths, delta=2.0, adaptation=0.5)
        b = B.warming_by_day(self.curve, self.temps, self.deaths, delta=1.0)
        self.assertAlmostEqual(float(a.net().sum()), float(b.net().sum()), places=10)

    def test_warming_adds_heat_and_removes_cold(self) -> None:
        eff = B.warming_by_day(self.curve, self.temps, self.deaths, delta=1.5)
        self.assertGreater(float(eff.extra_heat.sum()), 0)
        self.assertGreater(float(eff.avoided_cold.sum()), 0)

    def test_moderate_cold_weight(self) -> None:
        full = B.attributable_by_day(self.curve, self.temps, self.deaths, self.temps, moderate_cold_weight=1.0)
        same = B.attributable_by_day(self.curve, self.temps, self.deaths, self.temps)
        np.testing.assert_array_equal(full.cold, same.cold)
        zero = B.attributable_by_day(self.curve, self.temps, self.deaths, self.temps, moderate_cold_weight=0.0)
        cut = np.percentile(self.temps, B.EXTREME_COLD_PERCENTILE)
        moderate = (self.temps >= cut) & (self.temps < self.curve.mmt[0])
        self.assertTrue(np.all(zero.cold[moderate, 0] == 0))
        np.testing.assert_array_equal(zero.heat, full.heat)
        self.assertLess(float(zero.cold.sum()), float(full.cold.sum()))


class BreakevenTest(unittest.TestCase):
    def test_linear_crossing(self) -> None:
        self.assertAlmostEqual(breakeven([0.0, 1.0, 2.0], [-2.0, -1.0, 1.0]), 1.5)

    def test_no_crossing(self) -> None:
        self.assertIsNone(breakeven([0.0, 1.0], [-2.0, -1.0]))


if __name__ == "__main__":
    unittest.main()
