"""Checks of the methods on simulated data with known answers. No network, no sources."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import fit_fixed, fit_segmented, hinges, quantile_fit  # noqa: E402
from prep import cell_weights, day_length, hourly_mean  # noqa: E402


def simulated(n: int = 3650, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = rng.normal(13, 8, n)
    weekend = rng.integers(0, 2, n).astype(float)
    X = np.column_stack([np.ones(n), weekend])
    y = 50_000 - 4_000 * weekend + 2_000 * np.maximum(14 - t, 0) + 900 * np.maximum(t - 21, 0)
    return X, y + rng.normal(0, 1_500, n), t


class TestSegmented(unittest.TestCase):
    def test_recovers_breakpoints_and_slopes(self) -> None:
        X, y, t = simulated()
        f = fit_segmented(X, y, t)
        self.assertAlmostEqual(f.tau_h, 14.0, delta=0.5)
        self.assertAlmostEqual(f.tau_c, 21.0, delta=1.0)
        self.assertAlmostEqual(f.b_h, 2_000, delta=60)
        self.assertAlmostEqual(f.b_c, 900, delta=120)

    def test_shortcut_finds_the_least_squares_minimum(self) -> None:
        X, y, t = simulated(seed=1)
        f = fit_segmented(X, y, t, step=1.0)
        for th, tc in [
            (f.tau_h - 1, f.tau_c),
            (f.tau_h + 1, f.tau_c),
            (f.tau_h, f.tau_c + 1),
            (f.tau_h, f.tau_c - 1),
        ]:
            if tc >= th:
                self.assertGreaterEqual(fit_fixed(X, y, t, th, tc).loss, f.loss)

    def test_quantile_regression_recovers_a_shifted_quantile(self) -> None:
        rng = np.random.default_rng(2)
        n = 2000
        t = rng.uniform(-5, 30, n)
        X = np.ones((n, 1))
        e = rng.normal(0, 1, n) * (1 + 0.1 * np.maximum(14 - t, 0))  # wider spread on cold days
        y = 100 + 3 * np.maximum(14 - t, 0) + e
        Z = np.column_stack([X, hinges(t, 14, 40)])
        b90 = quantile_fit(Z, y, 0.9)
        # the 0.9 quantile of e rises by 0.1 * 1.2816 for each degree below 14
        self.assertAlmostEqual(b90[1], 3 + 0.1 * 1.2816, delta=0.08)


class TestPrep(unittest.TestCase):
    def test_day_length(self) -> None:
        days = pd.DatetimeIndex(["2024-03-20", "2024-06-21", "2024-12-21"])
        d = day_length(52.0, days)
        self.assertAlmostEqual(d[0], 12.0, delta=0.2)
        self.assertAlmostEqual(d[1], 16.4, delta=0.3)
        self.assertAlmostEqual(d[2], 7.6, delta=0.3)

    def test_hourly_mean_of_quarter_hours(self) -> None:
        sec = [0, 900, 1800, 2700, 3600]
        s = hourly_mean(sec, [1.0, 2.0, 3.0, None, 10.0])
        self.assertEqual(list(s.to_numpy()), [2.0, 10.0])

    def test_cell_weights_go_to_the_nearest_cell_in_the_territory(self) -> None:
        places = pd.DataFrame(
            {
                "name": ["A", "B", "C", "Los Angeles", "Far"],
                "lat": [34.0, 37.7, 32.8, 34.05, 41.0],
                "lon": [-118.2, -122.0, -117.1, -118.24, -124.0],
                "country": ["US"] * 5,
                "admin1": ["CA"] * 5,
                "population": [100, 300, 200, 4000, 50],
            }
        )
        w = cell_weights(places)
        ca = w[w.system == "CAISO"].set_index("city").population
        self.assertEqual(ca["Los Angeles"], 100)  # the city itself is left out, its own utility
        self.assertEqual(ca["San Francisco Bay"], 300)
        self.assertEqual(ca["San Diego"], 200)  # "Far" is more than 300 km from every cell


if __name__ == "__main__":
    unittest.main()
