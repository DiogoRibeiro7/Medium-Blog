"""Tests for measures.py on hand-built inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measures  # noqa: E402


class ChangeTests(unittest.TestCase):
    def test_log_change_adds_up(self) -> None:
        s = pd.Series({2008: 100.0, 2013: 80.0})
        e = pd.Series({2008: 50.0, 2013: 45.0})
        split = measures.wage_bill_split(s, e, 2008, 2013)
        self.assertAlmostEqual(split["total"], 100 * np.log(0.8 * 0.9))
        self.assertAlmostEqual(split["pay"] + split["jobs"], split["total"])
        self.assertAlmostEqual(split["jobs_share"], np.log(0.9) / np.log(0.72))

    def test_trough_peak_and_recovery(self) -> None:
        s = pd.Series({2007: 100.0, 2008: 98.0, 2009: 90.0, 2010: 95.0, 2011: 101.0})
        self.assertEqual(measures.trough(s, 2007, 2011), (2009, 90.0))
        self.assertEqual(measures.peak(s, 2009, 2010), (2010, 95.0))
        self.assertEqual(measures.first_year_at_or_above(s, 100.0, 2008), 2011)
        self.assertIsNone(measures.first_year_at_or_above(s, 120.0, 2008))


class DebtTests(unittest.TestCase):
    def test_parts_add_up_and_isolate_inflation(self) -> None:
        # Debt 100% of GDP, no primary deficit, no interest, no real growth, 10% inflation, nothing else.
        years = [2007, 2008]
        debt = pd.Series([100.0, 100 / 1.1], index=years)
        zero = pd.Series([0.0, 0.0], index=years)
        real = pd.Series([1.0, 1.0], index=years)
        nom = pd.Series([1.0, 1.1], index=years)
        d = measures.debt_decomposition(debt, zero, zero, real, nom, 2007, 2008)
        self.assertAlmostEqual(d.loc[2008, "inflation"], -100 * 0.1 / 1.1)
        self.assertAlmostEqual(d.loc[2008, "stock_flow"], 0.0)
        self.assertAlmostEqual(d.loc[2008, "real_growth"], 0.0)

    def test_growth_and_interest(self) -> None:
        # Debt 60%, interest 3% of GDP, real growth 2%, no inflation, primary surplus 1%, a 5-point bank rescue.
        years = [2010, 2011]
        d0 = 60.0
        d1 = (d0 * 1.0 + 3.0 * 1.02 - 1.0 * 1.02 + 5.0 * 1.02) / 1.02
        debt = pd.Series([d0, d1], index=years)
        d = measures.debt_decomposition(debt, pd.Series([0.0, 1.0], index=years), pd.Series([0.0, 3.0], index=years),
                                        pd.Series([1.0, 1.02], index=years), pd.Series([1.0, 1.02], index=years), 2010, 2011)  # fmt: skip
        self.assertAlmostEqual(d.loc[2011, "interest"], 3.0)
        self.assertAlmostEqual(d.loc[2011, "primary_deficit"], -1.0)
        self.assertAlmostEqual(d.loc[2011, "real_growth"], -0.02 / 1.02 * 60)
        self.assertAlmostEqual(d.loc[2011, "stock_flow"], 5.0)
        self.assertAlmostEqual(d.loc[2011, ["primary_deficit", "interest", "real_growth", "inflation", "stock_flow"]].sum(), d1 - d0)


class RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        n = 40
        self.peg = (np.arange(n) % 2).astype(float)
        self.x = rng.normal(size=n)
        self.y = 1 + 3 * self.peg - 0.5 * self.x + rng.normal(scale=0.5, size=n)
        self.X = np.column_stack([np.ones(n), self.peg, self.x])

    def test_ols_recovers_and_hc3_positive(self) -> None:
        b, se = measures.ols(self.y, self.X)
        self.assertAlmostEqual(b[1], 3, delta=0.5)
        self.assertTrue((se > 0).all())
        np.testing.assert_allclose(b, np.linalg.lstsq(self.X, self.y, rcond=None)[0])

    def test_hc3_matches_formula_by_hand(self) -> None:
        X, y = self.X, self.y
        b, se = measures.ols(y, X)
        e = y - X @ b
        inv = np.linalg.inv(X.T @ X)
        h = np.diag(X @ inv @ X.T)
        meat = sum(np.outer(X[i], X[i]) * (e[i] / (1 - h[i])) ** 2 for i in range(len(y)))
        np.testing.assert_allclose(se, np.sqrt(np.diag(inv @ meat @ inv)))

    def test_permutation_detects_and_ignores(self) -> None:
        self.assertLess(measures.permutation_pvalue(self.y, self.X, 1, draws=999), 0.01)
        noise = np.random.default_rng(2).normal(size=len(self.y))
        self.assertGreater(measures.permutation_pvalue(noise, self.X, 1, draws=999), 0.05)

    def test_leave_one_out(self) -> None:
        loo = measures.leave_one_out(self.y, self.X, 1)
        self.assertEqual(len(loo), len(self.y))
        self.assertTrue((abs(loo - 3) < 1).all())


if __name__ == "__main__":
    unittest.main()
