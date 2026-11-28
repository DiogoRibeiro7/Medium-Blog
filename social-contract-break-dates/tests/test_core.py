"""Unit tests on simulated data; no downloads needed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis  # noqa: E402
import core  # noqa: E402


def kinked(t: np.ndarray, kinks: tuple[int, ...], slopes: tuple[float, ...], level: float = 10.0) -> np.ndarray:
    y = level + slopes[0] * (t - t[0])
    for k, (a, b) in zip(kinks, zip(slopes[:-1], slopes[1:], strict=True), strict=True):
        y = y + (b - a) * np.clip(t - k, 0, None)
    return y


class KinkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.t = np.arange(1960, 2020)
        self.rng = np.random.default_rng(1)

    def test_single_kink_recovered(self) -> None:
        y = kinked(self.t, (1981,), (0.0, -0.5)) + self.rng.normal(0, 0.2, len(self.t))
        fit = core.fit_kinks(y, self.t, 1)
        self.assertLessEqual(abs(fit.kinks[0] - 1981), 1)
        self.assertAlmostEqual(fit.slopes()[1], -0.5, delta=0.05)

    def test_two_kinks_recovered_and_preferred_by_bic(self) -> None:
        y = kinked(self.t, (1969, 1981), (-0.04, 0.13, -0.07)) + self.rng.normal(0, 0.05, len(self.t))
        fits = [core.fit_kinks(y, self.t, m) for m in (0, 1, 2)]
        self.assertEqual(int(np.argmin([f.bic for f in fits])), 2)
        self.assertLessEqual(abs(fits[2].kinks[0] - 1969), 1)
        self.assertLessEqual(abs(fits[2].kinks[1] - 1981), 1)

    def test_grid_matches_direct_search(self) -> None:
        ys = np.column_stack([np.cumsum(self.rng.normal(size=len(self.t))) for _ in range(5)])
        for m in (1, 2):
            grid = core.KinkGrid(self.t, m).best(ys)
            for j in range(ys.shape[1]):
                self.assertEqual(tuple(int(k) for k in grid[j]), core.fit_kinks(ys[:, j], self.t, m).kinks)

    def test_fast_bootstrap_matches_slow(self) -> None:
        y = kinked(self.t, (1979,), (0.3, -0.4)) + self.rng.normal(0, 0.5, len(self.t))
        slow = core.bootstrap_kinks(y, self.t, 1, reps=20, seed=3)
        fast = core.bootstrap_kinks_fast(y, self.t, 1, reps=20, seed=3)
        np.testing.assert_array_equal(slow, fast)

    def test_turn_probability(self) -> None:
        draws = np.array([[1965, 1980], [1960, 1990], [1979, 1999], [1950, 2000]])
        self.assertEqual(core.turn_probability(draws, (1964, 1970)), 0.25)
        self.assertEqual(core.turn_probability(draws, (1977, 1985)), 0.5)

    def test_no_kink_pvalue_is_large_for_a_line(self) -> None:
        y = 2.0 + 0.1 * (self.t - 1960) + self.rng.normal(0, 0.3, len(self.t))
        self.assertGreater(core.bootstrap_no_kink_pvalue(y, self.t, reps=99, seed=5), 0.05)


class SynthTests(unittest.TestCase):
    def test_weights_recover_a_convex_combination(self) -> None:
        rng = np.random.default_rng(2)
        donors = np.cumsum(rng.normal(size=(40, 6)), axis=0)
        true = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])
        treated = donors @ true
        w = core.synth_weights(treated, donors)
        np.testing.assert_allclose(w, true, atol=1e-3)
        self.assertAlmostEqual(w.sum(), 1.0)

    def test_placebo_p_value_bounds(self) -> None:
        rng = np.random.default_rng(4)
        donors = np.cumsum(rng.normal(size=(50, 8)), axis=0)
        treated = donors[:, :3].mean(axis=1).copy()
        pre = np.arange(50) < 25
        treated[~pre] -= 15.0  # a large break after the treatment year
        main, placebos, p = core.placebo_rank(treated, donors, pre)
        self.assertEqual(len(placebos), 8)
        self.assertAlmostEqual(p, 1 / 9)
        self.assertLess(main.gap[~pre].mean(), -10)


class GapFillTests(unittest.TestCase):
    def test_only_short_interior_gaps_are_filled(self) -> None:
        s = pd.Series([np.nan, 1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, np.nan, 9, np.nan])
        out = analysis.fill_short_gaps(s, 3)
        self.assertTrue(np.isnan(out[0]))
        self.assertEqual(out[2], 2.0)
        self.assertEqual(out[3], 3.0)
        self.assertTrue(out[5:9].isna().all())
        self.assertTrue(np.isnan(out[10]))


if __name__ == "__main__":
    unittest.main()
