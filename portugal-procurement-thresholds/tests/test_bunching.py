"""The bunching estimator finds bunching that was planted and none where there is none."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bunching  # noqa: E402


def smooth_prices(n: int, seed: int) -> np.ndarray:
    """Log-normal contract prices: a smooth density with no threshold."""
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(np.log(12_000), 0.9, n))


class BinCounts(unittest.TestCase):
    def test_half_open_bins(self):
        left, counts = bunching.bin_counts(np.array([0.0, 499.99, 500.0, 999.0, 1000.0]), 0, 1000, 500)
        np.testing.assert_array_equal(left, [0, 500])
        np.testing.assert_array_equal(counts, [2, 2])  # 1000 falls outside [0, 1000)

    def test_width_must_divide_range(self):
        with self.assertRaises(ValueError):
            bunching.bin_counts(np.array([1.0]), 0, 1000, 300)


class Estimate(unittest.TestCase):
    kw = dict(width=500, lo=10_000, hi=30_000, z_lo=18_000, z_hi=22_000, reps=100)

    def test_no_bunching_on_a_smooth_density(self):
        est = bunching.estimate(smooth_prices(400_000, 1), 20_000, **self.kw)
        self.assertLess(abs(est.excess), 3 * est.se_excess + 1)
        self.assertLess(abs(est.excess_ratio), 0.05)

    def test_recovers_planted_bunching(self):
        rng = np.random.default_rng(2)
        prices = smooth_prices(400_000, 3)
        above = np.flatnonzero((prices >= 20_000) & (prices < 21_500))
        movers = rng.choice(above, size=above.size // 2, replace=False)
        prices[movers] = rng.uniform(19_000, 20_000, movers.size)  # half of them slip under the limit
        est = bunching.estimate(prices, 20_000, **self.kw)
        self.assertGreater(est.excess, 5 * est.se_excess)
        self.assertAlmostEqual(est.excess / movers.size, 1.0, delta=0.15)
        self.assertAlmostEqual(est.missing / movers.size, 1.0, delta=0.2)
        self.assertGreater(est.excess_value, 0.9 * movers.size * 19_000)

    def test_round_number_heaping_alone_is_not_bunching(self):
        rng = np.random.default_rng(4)
        prices = smooth_prices(400_000, 5)
        # Ten percent of prices are rounded to the nearest thousand, everywhere.
        pick = rng.random(prices.size) < 0.10
        prices[pick] = np.round(prices[pick], -3)
        est = bunching.estimate(prices, 20_000, **self.kw)
        self.assertLess(abs(est.excess_ratio), 0.06)

    def test_window_must_contain_threshold(self):
        with self.assertRaises(ValueError):
            bunching.estimate(smooth_prices(1000, 6), 20_000, width=500, lo=10_000, hi=30_000, z_lo=20_500, z_hi=22_000)


class BelowAbove(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(bunching.below_above(np.array([18_999.0, 19_000, 19_999, 20_000, 20_999, 21_000]), 20_000, 1_000), (2, 2))


if __name__ == "__main__":
    unittest.main()
