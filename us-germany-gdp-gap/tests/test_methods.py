"""Unit tests for methods.py on constructed data (no downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import methods  # noqa: E402


def toy_panel() -> pd.DataFrame:
    """Two countries with known growth in every part; nominal GDP built as real x deflator."""
    years = np.arange(2000, 2011)
    t = years - 2000
    m = pd.DataFrame(index=years)
    m["usa_population"] = 100 * np.exp(0.010 * t)
    m["deu_population"] = 50 * np.exp(0.002 * t)
    m["usa_gdp_real_pc"] = 40 * np.exp(0.020 * t)
    m["deu_gdp_real_pc"] = 30 * np.exp(0.012 * t)
    m["usa_gdp_deflator"] = 100 * np.exp(0.025 * t)
    m["deu_gdp_deflator"] = 100 * np.exp(0.015 * t)
    m["usd_per_deu"] = 1.2 * np.exp(-0.01 * t)
    for a in ("usa", "deu"):
        m[f"{a}_gdp_real"] = m[f"{a}_gdp_real_pc"] * m[f"{a}_population"]
        m[f"{a}_gdp_nominal"] = m[f"{a}_gdp_real"] * m[f"{a}_gdp_deflator"] / 100
    m["ratio_usd"] = m["usa_gdp_nominal"] / (m["deu_gdp_nominal"] * m["usd_per_deu"])
    return m


class TestDecomposition(unittest.TestCase):
    def test_parts_recover_known_growth(self):
        d = methods.ratio_decomposition(toy_panel(), 2000, 2010)
        self.assertAlmostEqual(d["real_per_head"], 10 * (0.020 - 0.012), places=10)
        self.assertAlmostEqual(d["population"], 10 * (0.010 - 0.002), places=10)
        self.assertAlmostEqual(d["prices"], 10 * (0.025 - 0.015), places=10)
        self.assertAlmostEqual(d["exchange_rate"], 10 * 0.01, places=10)
        self.assertAlmostEqual(d["total"], sum(d[c] for c in methods.COMPONENTS), places=12)

    def test_path_starts_at_zero(self):
        p = methods.decomposition_path(toy_panel(), 2000, 2010)
        self.assertTrue(np.allclose(p.loc[2000, list(methods.COMPONENTS)], 0.0))
        self.assertEqual(len(p), 11)

    def test_broken_identity_is_rejected(self):
        m = toy_panel()
        m.loc[2010, "ratio_usd"] *= 1.01
        with self.assertRaises(ValueError):
            methods.ratio_decomposition(m, 2000, 2010)


class TestOLS(unittest.TestCase):
    def test_recovers_coefficients(self):
        rng = np.random.default_rng(7)
        n = 4000
        x = rng.normal(size=(n, 2))
        y = 0.5 + 1.5 * x[:, 0] - 0.7 * x[:, 1] + rng.normal(scale=0.3, size=n)
        res = methods.ols_hac(y, x, ("a", "b"), lags=2)
        self.assertAlmostEqual(res.get("a")[0], 1.5, delta=0.03)
        self.assertAlmostEqual(res.get("b")[0], -0.7, delta=0.03)
        total, se = res.sum_of(("a", "b"))
        self.assertAlmostEqual(total, 0.8, delta=0.05)
        self.assertGreater(se, 0)

    def test_hac_close_to_classical_without_autocorrelation(self):
        rng = np.random.default_rng(11)
        n = 5000
        x = rng.normal(size=(n, 1))
        y = 2.0 * x[:, 0] + rng.normal(size=n)
        res = methods.ols_hac(y, x, ("x",), lags=2)
        classical = 1 / np.sqrt(n)
        self.assertAlmostEqual(res.get("x")[1], classical, delta=0.2 * classical)

    def test_hac_wider_with_positive_autocorrelation(self):
        rng = np.random.default_rng(3)
        n = 3000
        e = np.zeros(n)
        u = np.zeros(n)
        for i in range(1, n):
            e[i] = 0.7 * e[i - 1] + rng.normal()
            u[i] = 0.7 * u[i - 1] + rng.normal()
        res0 = methods.ols_hac(u, e[:, None], ("x",), lags=0)
        res8 = methods.ols_hac(u, e[:, None], ("x",), lags=8)
        self.assertGreater(res8.get("x")[1], res0.get("x")[1])

    def test_missing_values_rejected(self):
        with self.assertRaises(ValueError):
            methods.ols_hac(np.array([1.0, np.nan, 2.0]), np.array([[1.0], [2.0], [3.0]]), ("x",))

    def test_partial_out_matches_multiple_regression(self):
        rng = np.random.default_rng(5)
        n = 500
        z = rng.normal(size=(n, 2))
        x = z @ np.array([0.5, -0.3]) + rng.normal(size=n)
        y = 0.8 * x + z @ np.array([1.0, 2.0]) + rng.normal(size=n)
        ry, rx = methods.partial_out(y, x, z)
        slope = float(rx @ ry / (rx @ rx))
        full = methods.ols_hac(y, np.column_stack([x, z]), ("x", "z1", "z2"))
        self.assertAlmostEqual(slope, full.get("x")[0], places=10)


class TestCounterfactuals(unittest.TestCase):
    def test_saving_counterfactual(self):
        years = [2000, 2001]
        rate = pd.Series([10.0, 6.0], index=years)
        income = pd.Series([80.0, 100.0], index=years)
        gdp = pd.Series([100.0, 125.0], index=years)
        out = methods.saving_counterfactual(rate, income, gdp, 2000)
        self.assertAlmostEqual(out.loc[2000], 0.0)
        self.assertAlmostEqual(out.loc[2001], 0.04 * 100 / 125 * 100)

    def test_valuation_level_effect(self):
        v = pd.Series([20.0, 40.0], index=[2000, 2001])
        share = pd.Series([0.7, 0.7], index=[2000, 2001])
        out = methods.valuation_level_effect(0.1, v, 2000, share)
        self.assertAlmostEqual(out.loc[2001], 0.1 * np.log(2) * 0.7 * 100)
        self.assertAlmostEqual(methods.scenario_level_effect(0.1, 40, 20, 0.7), -out.loc[2001])


if __name__ == "__main__":
    unittest.main()
