"""Tests for measures.py on hand-built inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measures  # noqa: E402


class PositionTests(unittest.TestCase):
    def test_relative_ignores_eu_column(self) -> None:
        s = pd.Series({"A": 10.0, "B": 20.0, "C": 30.0, "EU": 99.0})
        np.testing.assert_allclose(measures.relative(s).to_numpy(), [-10, 0, 10])

    def test_between_share_extremes(self) -> None:
        same = pd.DataFrame({"c": ["a", "a", "b", "b"], "v": [1.0, 1.0, 3.0, 3.0]})
        self.assertAlmostEqual(measures.between_share(same, "v", "c"), 1.0)
        none = pd.DataFrame({"c": ["a", "a", "b", "b"], "v": [1.0, 3.0, 1.0, 3.0]})
        self.assertAlmostEqual(measures.between_share(none, "v", "c"), 0.0)

    def test_reliability(self) -> None:
        est = pd.Series([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(measures.reliability(est, pd.Series([0.0] * 4)), 1.0)
        self.assertAlmostEqual(measures.reliability(est, pd.Series([0.5] * 4)), 1 - 0.25 / est.var())


class PanelTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        rows = []
        for c in range(27):
            u = rng.normal()
            for p in range(3):
                x = rng.normal()
                rows.append({"c": c, "p": p, "x": x, "z": rng.normal(), "y": 2.0 * x + 3 * p + u + rng.normal(scale=0.5)})
        self.d = pd.DataFrame(rows)

    def test_design_and_recovery(self) -> None:
        X = measures.design(self.d, ["x", "z"], ["p"])
        self.assertEqual(X.shape, (81, 1 + 2 + 2))
        b, se = measures.ols_cluster(self.d["y"].to_numpy(), X, self.d["c"].to_numpy())
        self.assertAlmostEqual(b[1], 2.0, delta=0.3)
        self.assertTrue((se > 0).all())

    def test_cluster_se_matches_formula(self) -> None:
        X = measures.design(self.d, ["x"], [])
        y = self.d["y"].to_numpy()
        cl = self.d["c"].to_numpy()
        b, se = measures.ols_cluster(y, X, cl)
        e = y - X @ b
        inv = np.linalg.inv(X.T @ X)
        meat = sum(np.outer(X[cl == g].T @ e[cl == g], X[cl == g].T @ e[cl == g]) for g in np.unique(cl))
        n, k, G = len(y), X.shape[1], 27
        np.testing.assert_allclose(se, np.sqrt(np.diag(G / (G - 1) * (n - 1) / (n - k) * inv @ meat @ inv)))

    def test_wild_bootstrap_detects_and_ignores(self) -> None:
        X = measures.design(self.d, ["x", "z"], ["p"])
        y = self.d["y"].to_numpy()
        cl = self.d["c"].to_numpy()
        self.assertLess(measures.wild_cluster_p(y, X, cl, 1, draws=499), 0.01)
        self.assertGreater(measures.wild_cluster_p(y, X, cl, 2, draws=499), 0.05)

    def test_leave_one_cluster_out(self) -> None:
        X = measures.design(self.d, ["x"], ["p", "c"])
        loo = measures.leave_one_cluster_out(self.d["y"].to_numpy(), X, self.d["c"].to_numpy(), 1)
        self.assertEqual(len(loo), 27)
        self.assertTrue((abs(loo - 2) < 0.5).all())


class CrossSectionTests(unittest.TestCase):
    def test_hc3_and_permutation(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=30)
        y = 1 + 2 * x + rng.normal(scale=0.5, size=30)
        X = np.column_stack([np.ones(30), x])
        b, se = measures.ols_hc3(y, X)
        np.testing.assert_allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
        self.assertTrue((se > 0).all())
        self.assertLess(measures.permutation_p(y, X, 1, draws=999), 0.01)
        self.assertGreater(measures.permutation_p(rng.normal(size=30), X, 1, draws=999), 0.05)

    def test_freedman_lane_keeps_correlated_regressors_apart(self) -> None:
        # y depends on z only; x is a noisy copy of z. Reshuffling x itself would credit x with z's effect.
        rng = np.random.default_rng(11)
        z = rng.normal(size=40)
        x = z + rng.normal(scale=0.3, size=40)
        y = 3 * z + rng.normal(scale=1.0, size=40)
        X = np.column_stack([np.ones(40), x, z])
        self.assertGreater(measures.permutation_p(y, X, 1, draws=1999), 0.05)
        self.assertLess(measures.permutation_p(y, X, 2, draws=1999), 0.01)


if __name__ == "__main__":
    unittest.main()
