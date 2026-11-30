"""Unit tests on simulated data: the estimators recover what was put in."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import methods as m  # noqa: E402
import panel as pn  # noqa: E402


class TestZigzag(unittest.TestCase):
    def test_turning_points(self):
        x = pd.Series([2, 3, 5, 8, 7, 7.5, 6, 4, 4.2, 6, 9, 8.5, 7], index=range(2000, 2013), dtype=float)
        self.assertEqual(m.zigzag(x, 1.0), [(2000, "T"), (2003, "P"), (2007, "T"), (2010, "P"), (2012, "T")])

    def test_small_moves_ignored(self):
        x = pd.Series([5, 5.4, 5.1, 5.5, 5.2], index=range(5), dtype=float)
        self.assertEqual(m.zigzag(x, 1.0), [])

    def test_phase_labels(self):
        x = pd.Series([1, 2, 3, 2, 1, 0], index=range(6), dtype=float)
        lab, pts = m.phase_labels(x, 1.0)
        self.assertEqual(pts, [(0, "T"), (2, "P"), (5, "T")])
        self.assertTrue(pd.isna(lab[0]))
        self.assertEqual(list(lab[1:]), ["up", "up", "down", "down", "down"])


class TestWithin(unittest.TestCase):
    def test_matches_dummy_regression(self):
        rng = np.random.default_rng(1)
        g = np.repeat(np.arange(4), 30)
        X = rng.normal(size=(120, 2))
        y = X @ np.array([1.5, -0.7]) + g * 2.0 + rng.normal(size=120)
        D = np.column_stack([X] + [(g == k).astype(float) for k in range(4)])
        b_dummy = np.linalg.lstsq(D, y, rcond=None)[0][:2]
        np.testing.assert_allclose(m.within_ols(g, X, y), b_dummy, atol=1e-10)

    def test_integer_weights_equal_duplication(self):
        rng = np.random.default_rng(2)
        g = np.repeat(np.arange(3), 20)
        X = rng.normal(size=(60, 1))
        y = 0.8 * X[:, 0] + g + rng.normal(size=60)
        w = rng.integers(0, 3, 60).astype(float)
        idx = np.repeat(np.arange(60), w.astype(int))
        np.testing.assert_allclose(m.within_ols(g, X, y, w), m.within_ols(g[idx], X[idx], y[idx]), atol=1e-10)

    def test_block_weights(self):
        rng = np.random.default_rng(3)
        w = m.block_weights(47, 6, rng)
        self.assertEqual(w.sum(), 47)
        self.assertEqual(len(w), 47)


def simulated_panel(rise_effect: float, fall_effect: float, n_countries: int = 12, years: int = 60, seed: int = 0) -> pd.DataFrame:
    """g responds to each yearly rise in u by rise_effect and to each yearly fall by -fall_effect,
    spread evenly over the year of the change and the next one."""
    rng = np.random.default_rng(seed)
    frames = {}
    for i in range(n_countries):
        du = rng.normal(0, 0.8, years)
        up, dn = np.clip(du, 0, None), np.clip(du, None, 0)
        effect = rise_effect * up - fall_effect * dn  # fall_effect is the gain per point of fall
        dg = 0.5 * effect + 0.5 * np.concatenate([[0.0], effect[:-1]]) + rng.normal(0, 0.2, years)
        t = np.arange(1960, 1960 + years)
        frames[f"C{i}"] = pd.DataFrame({"u": 5 + np.cumsum(du), "du": du, "g": np.cumsum(dg)}, index=pd.Index(t, name="t"))
    return pd.concat(frames, names=["c", "t"])


class TestLocalProjection(unittest.TestCase):
    # 40 countries x 120 years: large enough that the future shocks inside x_{t+h} - x_{t-1}
    # leave an estimation error of about 0.05.
    def test_recovers_asymmetric_responses(self):
        p = simulated_panel(rise_effect=-1.0, fall_effect=0.25, n_countries=40, years=120)
        r = m.lp_responses(m.lp_design(p, "g", 3, lags=2, start=1963, end=2079))
        self.assertAlmostEqual(r[0], -1.0, delta=0.12)
        self.assertAlmostEqual(r[1], 0.25, delta=0.12)

    def test_symmetric_case(self):
        p = simulated_panel(rise_effect=-0.6, fall_effect=0.6, n_countries=40, years=120, seed=4)
        rise, fall = m.lp_responses(m.lp_design(p, "g", 4, lags=2, start=1963, end=2079))
        self.assertAlmostEqual(rise, -fall, delta=0.15)

    def test_unemployment_path_starts_at_one(self):
        p = simulated_panel(-1.0, 0.25)
        rise, fall = m.lp_responses(m.lp_design(p, "u", 0, lags=2, start=1963, end=2019))
        self.assertAlmostEqual(rise, 1.0, places=10)
        self.assertAlmostEqual(fall, -1.0, places=10)


class TestDistributedLag(unittest.TestCase):
    def test_long_run_sums(self):
        rng = np.random.default_rng(5)
        n = 400
        du = pd.Series(rng.normal(0, 1, n))
        up, dn = du.clip(lower=0), du.clip(upper=0)
        dx = -0.6 * up - 0.6 * up.shift(1).fillna(0) + 0.2 * dn + rng.normal(0, 0.1, n)
        res = m.dl_asymmetry(dx, du, k=2, nw_lags=2)
        self.assertAlmostEqual(res.rise, -1.2, delta=0.05)
        self.assertAlmostEqual(res.fall, -0.2, delta=0.05)
        self.assertLess(res.p_symmetry, 0.001)


class TestPanelHelpers(unittest.TestCase):
    def test_fill_short_gaps(self):
        s = pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0])
        out = pn.fill_short_gaps(s, 3)
        self.assertEqual(out[1], 2.0)
        self.assertTrue(out[3:7].isna().all())

    def test_chain_keeps_west_levels_and_unified_changes(self):
        years = pd.RangeIndex(1988, 1995)
        west = pd.Series([100.0, 102, 104, 106, np.nan, np.nan, np.nan], index=years)
        unified = pd.Series([np.nan, np.nan, np.nan, 90, 99, 108.9, 108.9], index=years)
        out = np.exp(pn._chain(west, unified))
        np.testing.assert_allclose(out.loc[1988:1991], west.loc[1988:1991])
        np.testing.assert_allclose(out.loc[1992] / out.loc[1991], 1.1)
        np.testing.assert_allclose(out.loc[1994] / out.loc[1993], 1.0)


if __name__ == "__main__":
    unittest.main()
