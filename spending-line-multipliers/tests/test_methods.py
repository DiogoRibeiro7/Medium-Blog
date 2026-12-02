"""Offline tests of the methods on synthetic data."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measures as M  # noqa: E402


def quarterly(values: np.ndarray, start: str = "2000Q1") -> pd.Series:
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="Q"))


class SeasonalTests(unittest.TestCase):
    def test_removes_a_stable_pattern(self) -> None:
        n = 60
        trend = 100 * 1.01 ** np.arange(n)
        factor = np.tile([0.9, 1.15, 0.95, 1.0], n // 4)
        x = quarterly(trend * factor)
        sa = M.seasonal_adjust(x)
        ratio = (sa / quarterly(trend)).iloc[8:-8]
        self.assertLess(float(ratio.std()), 0.01, "adjusted series follows the trend")
        self.assertLess(float(sa.pct_change().iloc[8:-8].std()), 0.01)

    def test_median_keeps_a_one_off_cut(self) -> None:
        n = 60
        x = 100 * np.tile([1.0, 1.3, 1.0, 1.3], n // 4)
        x[31] *= 0.8  # a suspended bonus in one fourth quarter
        median = M.seasonal_adjust(quarterly(x))
        mean = M.seasonal_adjust(quarterly(x), method="mean")
        self.assertLess(median.iloc[31] / median.iloc[30], 0.85, "the cut stays in the adjusted series")
        self.assertGreater(mean.iloc[31] / mean.iloc[30], median.iloc[31] / median.iloc[30], "a mean factor absorbs part of it")

    def test_additive_when_not_positive(self) -> None:
        x = quarterly(np.tile([0.0, 2.0, 1.0, 1.0], 12))
        sa = M.seasonal_adjust(x)
        self.assertTrue(np.isfinite(sa).all())


class RegressionTests(unittest.TestCase):
    def test_iv_equals_ols_when_instrument_is_regressor(self) -> None:
        rng = np.random.default_rng(1)
        n = 400
        x = rng.normal(size=n)
        w = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = 2 * x + w @ np.array([1.0, -0.5]) + rng.normal(size=n)
        r = M.iv_cluster(y, x, x, w, np.repeat(np.arange(20), 20))
        ols = np.linalg.lstsq(np.column_stack([x, w]), y, rcond=None)[0]
        self.assertAlmostEqual(r["beta"][0], ols[0], places=10)

    def test_iv_removes_endogeneity(self) -> None:
        rng = np.random.default_rng(2)
        n = 5000
        z = rng.normal(size=n)
        u = rng.normal(size=n)
        x = z + u
        y = 1.5 * x + 2 * u + rng.normal(size=n)
        w = np.ones((n, 1))
        r = M.iv_cluster(y, x, z, w, np.repeat(np.arange(50), 100))
        self.assertAlmostEqual(r["beta"][0], 1.5, delta=0.1)
        self.assertGreater(r["first_stage_f"][0], 100)

    def test_dummies_drop_first_level(self) -> None:
        d = M.dummies(pd.Series(["a", "b", "c", "a"]))
        self.assertEqual(d.shape, (4, 2))
        self.assertEqual(d.sum(), 2)

    def test_wild_cluster_p(self) -> None:
        rng = np.random.default_rng(3)
        groups = np.repeat(np.arange(26), 8)
        x = rng.normal(size=len(groups))
        X = np.column_stack([x, np.ones(len(groups))])
        strong = M.wild_cluster_p(3 * x + rng.normal(size=len(groups)), X, groups, 0, draws=199)
        null = M.wild_cluster_p(rng.normal(size=len(groups)), X, groups, 0, draws=199)
        self.assertLess(strong, 0.02)
        self.assertGreater(null, 0.02)


class ProjectionTests(unittest.TestCase):
    def test_cumulate_and_change(self) -> None:
        f = pd.DataFrame({"geo": ["A"] * 4, "gdp": [100.0, 110.0, 120.0, 130.0], "g": [10.0, 12.0, 11.0, 15.0]})
        c = M.cumulate(f, "g", 1)
        # t = 1: (12 - 10) + (11 - 10) over GDP at t - 1 (100), in %
        self.assertAlmostEqual(c.iloc[1], 3.0)
        self.assertAlmostEqual(M.change(f, "g", 0).iloc[2], 100 * (11 - 12) / 110)
        self.assertAlmostEqual(M.ratio(f, "g").iloc[1], 10.0)

    def test_projection_recovers_a_known_multiplier(self) -> None:
        rng = np.random.default_rng(4)
        rows = []
        for geo in range(20):
            g = 20 + np.cumsum(rng.normal(0, 1, 80))
            shock = np.diff(g, prepend=g[0])
            y = 100 + np.cumsum(rng.normal(0.5, 1, 80)) + 0.8 * (g - g[0])
            c = 60 + 0.5 * (y - 100) + rng.normal(0, 0.5, 80)
            q = pd.period_range("2000Q1", periods=80, freq="Q")
            rows.append(pd.DataFrame({"geo": f"C{geo}", "quarter": q, "gdp": y + 1000, "consumption": c, "g": g, "shock": shock}))
        f = pd.concat(rows, ignore_index=True)
        ctrl = M.controls(f, ["gdp", "g"], lags=2)
        r = M.projection(f, "gdp", ["g"], 4, ctrl, pd.Series(True, index=f.index))
        self.assertAlmostEqual(r["beta"][0], 0.8, delta=0.15)


class ThresholdTests(unittest.TestCase):
    def test_debt_ratio_threshold(self) -> None:
        m = M.debt_ratio_threshold(45, 100)
        self.assertAlmostEqual(m, 1 / 1.45)
        self.assertAlmostEqual(M.debt_ratio_change(m, 45, 100), 0.0)
        self.assertLess(M.debt_ratio_change(0.2, 45, 100), 0)
        self.assertGreater(M.debt_ratio_change(1.0, 45, 100), 0)


if __name__ == "__main__":
    unittest.main()
