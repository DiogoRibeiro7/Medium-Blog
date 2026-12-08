"""Deterministic tests for the feature-selection study. No network access is needed."""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402
import check_output as C  # noqa: E402


class TestScores(unittest.TestCase):
    def test_auc_matches_sklearn_with_ties(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 300)
        s = np.round(rng.normal(size=300) + y, 1)  # rounding creates ties
        self.assertAlmostEqual(A.auc(y, s), roc_auc_score(y, s), places=12)

    def test_auc_single_class_is_nan(self) -> None:
        self.assertTrue(math.isnan(A.auc(np.ones(5, dtype=int), np.arange(5.0))))


class TestRidge(unittest.TestCase):
    def test_subset_coefficients_match_direct_solution(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.normal(size=(80, 12))
        y = rng.integers(0, 2, 80)
        model = A.RidgeClassifier(X, y, lam=0.7)
        S = np.array([1, 4, 5, 9])
        Xc = X[:, S] - X[:, S].mean(axis=0)
        t = np.where(y == 1, 1.0, -1.0)
        direct = np.linalg.solve(Xc.T @ Xc + 0.7 * np.eye(len(S)), Xc.T @ (t - t.mean()))
        np.testing.assert_allclose(model.coef(S), direct, rtol=1e-10, atol=1e-12)


class TestAnnealing(unittest.TestCase):
    def test_hanley_mcneil_matches_simulation_under_exponential_scores(self) -> None:
        # With negatives ~ Exp(1) and positives ~ Exp(rate 0.25), the AUC is 1 / (1 + 0.25) = 0.8 and the
        # Hanley-McNeil approximations Q1 and Q2 are exact, so the formula must match the simulated spread.
        rng = np.random.default_rng(11)
        n1, n0 = 30, 60
        y = np.r_[np.ones(n1, dtype=int), np.zeros(n0, dtype=int)]
        values = [A.auc(y, np.r_[rng.exponential(4.0, n1), rng.exponential(1.0, n0)]) for _ in range(4000)]
        self.assertAlmostEqual(float(np.mean(values)), 0.8, delta=0.005)
        self.assertAlmostEqual(float(np.std(values)) / A.hanley_mcneil_se(0.8, n1, n0), 1.0, delta=0.05)

    def test_acceptance_probability(self) -> None:
        self.assertEqual(A.acceptance_probability(0.2, 1.0), 1.0)
        self.assertEqual(A.acceptance_probability(0.0, 1.0), 1.0)
        self.assertAlmostEqual(A.acceptance_probability(-0.1, 0.05), math.exp(-2.0))
        self.assertEqual(A.acceptance_probability(-0.1, 0.0), 0.0)

    def test_finds_the_optimum_of_a_toy_objective(self) -> None:
        target = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1], dtype=bool)

        def objective(mask: np.ndarray) -> float:
            return -float(np.sum(mask != target))

        choice = A.simulated_annealing(len(target), objective, 3000, np.random.default_rng(3))
        self.assertEqual(choice.criterion, 0.0)
        np.testing.assert_array_equal(choice.subset, np.flatnonzero(target))

    def test_start_density_sets_the_size_of_the_starting_subset(self) -> None:
        def flat(mask: np.ndarray) -> float:
            return 0.0

        sizes = [
            A.simulated_annealing(400, flat, 1, np.random.default_rng(s), start_density=0.1).start_size
            for s in range(20)
        ]
        self.assertAlmostEqual(float(np.mean(sizes)) / 400, 0.1, delta=0.02)
        half = A.simulated_annealing(400, flat, 1, np.random.default_rng(0)).start_size
        self.assertGreater(half, 150)

    def test_forward_stepwise_follows_additive_gains(self) -> None:
        gains = np.array([0.1, 0.5, 0.0, 0.3, 0.2])

        def objective(mask: np.ndarray) -> float:
            return float(gains[mask].sum() - 0.25 * mask.sum())

        choice = A.forward_stepwise(len(gains), objective, max_size=5)
        np.testing.assert_array_equal(choice.subset, np.array([1, 3]))


class TestSplitsAndPreparation(unittest.TestCase):
    def test_stratified_split_is_a_partition_with_class_shares(self) -> None:
        y = np.array([0] * 60 + [1] * 20)
        tr, va, te = A.stratified_split(y, np.random.default_rng(4))
        allrows = np.concatenate([tr, va, te])
        self.assertEqual(len(allrows), len(y))
        self.assertEqual(len(set(allrows.tolist())), len(y))
        self.assertEqual(int(y[tr].sum()), 10)
        self.assertEqual(int(y[va].sum()), 5)
        self.assertEqual(int(y[te].sum()), 5)

    def test_prepare_uses_training_rows_only(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.normal(size=(40, 4))
        X[:, 2] = 3.0  # constant: dropped
        X[:30:2, 3] = np.nan  # 15 of the 30 training rows missing: kept (share 0.5)
        X[:30, 1] = np.where(np.arange(30) < 16, np.nan, X[:30, 1])  # 16 of 30 missing: dropped
        y = np.array([0, 1] * 20)
        tr, va, te = np.arange(30), np.arange(30, 35), np.arange(35, 40)
        P = A.prepare(X, y, tr, va, te)
        np.testing.assert_array_equal(P.kept, np.array([0, 3]))
        np.testing.assert_allclose(P.Xtr.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(P.Xtr.std(axis=0), 1.0, atol=1e-12)
        self.assertFalse(np.isnan(P.Xva).any())


class TestPinnedDownloads(unittest.TestCase):
    def test_fetch_accepts_only_the_pinned_digest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "source.bin"
            src.write_bytes(b"pinned bytes")
            good = hashlib.sha256(b"pinned bytes").hexdigest()
            cache = Path(d) / "cache"
            A.SOURCES["test.bin"] = {"sha256": good, "urls": [src.as_uri()]}
            A.SOURCES["bad.bin"] = {"sha256": "0" * 64, "urls": [src.as_uri()]}
            try:
                self.assertEqual(A.fetch("test.bin", cache), b"pinned bytes")
                with self.assertRaises(RuntimeError):
                    A.fetch("bad.bin", cache)
            finally:
                del A.SOURCES["test.bin"], A.SOURCES["bad.bin"]


class TestCheckOutput(unittest.TestCase):
    def test_rounding_passes_and_real_changes_fail(self) -> None:
        base = ["sa_cv_1000        26.6     0.967   0.962 +0.004 [+0.002,+0.006]    29/1       0.66"]
        ok = ["sa_cv_1000        26.8     0.967   0.963 +0.004 [-0.000,+0.006]    29/1       0.65"]
        self.assertEqual(C.compare(base, ok), [])
        self.assertTrue(
            C.compare(base, ["sa_cv_1000        28.6     0.967   0.962 +0.004 [+0.002,+0.006]    29/1       0.66"])
        )
        self.assertTrue(
            C.compare(base, ["sa_cv_1000        26.6     0.967   0.912 +0.004 [+0.002,+0.006]    29/1       0.66"])
        )
        self.assertTrue(
            C.compare(base, ["sa_cv_1000        26.6     0.967   0.962 +0.004 [+0.002,+0.006]    24/6       0.66"])
        )
        self.assertTrue(
            C.compare(base, ["sa_1000           26.6     0.967   0.962 +0.004 [+0.002,+0.006]    29/1       0.66"])
        )


if __name__ == "__main__":
    unittest.main()
