"""The methods on cases with a known answer. Run from the folder: python -m unittest discover -s tests -v"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import wcb_core as W  # noqa: E402


def panel(seed=0, G=9, T=12):
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(G, T)) + rng.normal(size=(G, 1)) + rng.normal(size=(1, T))
    D = np.zeros((G, T))
    D[2, 5:] = 1
    D[6, 8:] = 1
    return Y, D, rng


def dummies_fit(Y, D):
    """b and its CR1 t from an explicit regression on country and year dummies."""
    G, T = Y.shape
    X = np.column_stack(
        [D.ravel()]
        + [np.repeat(np.eye(G), T, axis=0)[:, g] for g in range(G)]
        + [np.tile(np.eye(T), (G, 1))[:, t] for t in range(1, T)]
    )
    y = Y.ravel()
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in range(G):
        s = X[g * T : (g + 1) * T].T @ e[g * T : (g + 1) * T]
        meat += np.outer(s, s)
    V = W.cr1_factor(G, T) * XtX_inv @ meat @ XtX_inv
    return beta[0], beta[0] / math.sqrt(V[0, 0])


class TwoWayFixedEffects(unittest.TestCase):
    def test_demeaning_matches_dummy_regression(self):
        Y, D, _ = panel()
        f = W.fit(W.demean2(Y), W.demean2(D))
        b, t = dummies_fit(Y, D)
        self.assertAlmostEqual(f.b, b)
        self.assertAlmostEqual(f.t_cr1, t)

    def test_demeaned_rows_and_columns_sum_to_zero(self):
        Y, _, _ = panel()
        Z = W.demean2(Y)
        self.assertTrue(np.allclose(Z.sum(axis=0), 0) and np.allclose(Z.sum(axis=1), 0))


class WildBootstrap(unittest.TestCase):
    def test_webb_weights_have_mean_zero_and_variance_one(self):
        self.assertAlmostEqual(W.WEBB.mean(), 0.0)
        self.assertAlmostEqual((W.WEBB**2).mean(), 1.0)

    def test_fast_t_matches_refitting_each_bootstrap_sample(self):
        Y, D, rng = panel(1)
        Yt, Dt = W.demean2(Y), W.demean2(D)
        f = W.fit(Yt, Dt)
        V = rng.choice(W.WEBB, size=(6, Y.shape[0]))
        for restricted in (True, False):
            fast = W.wild_t(Yt, Dt, V, restricted)
            slow = []
            for v in V:
                if restricted:
                    fb = W.fit(W.demean2(Yt * v[:, None]), Dt)
                    slow.append(fb.b / fb.se_cr1)
                else:
                    ys = f.b * Dt + (Yt - f.b * Dt) * v[:, None]
                    fb = W.fit(W.demean2(ys), Dt)
                    slow.append((fb.b - f.b) / fb.se_cr1)
            self.assertTrue(np.allclose(fast, slow))

    def test_restricted_bootstrap_cannot_reject_with_one_treated_country(self):
        rng = np.random.default_rng(5)
        rejections = 0
        for _ in range(40):
            Y = rng.normal(size=(15, 30))
            D = np.zeros_like(Y)
            D[int(rng.integers(15)), 15:] = 1
            Yt, Dt = W.demean2(Y), W.demean2(D)
            f = W.fit(Yt, Dt)
            rejections += W.p_wild(Yt, Dt, f.t_cr1, rng, 499, restricted=True) < 0.05
        self.assertEqual(rejections, 0)


class Randomization(unittest.TestCase):
    def test_fast_t_matches_refitting_each_assignment(self):
        Y, D, rng = panel(2)
        Yt, Dt = W.demean2(Y), W.demean2(D)
        perms, exact = W.ri_permutations(Y.shape[0], np.flatnonzero(D.any(axis=1)), rng, 50)
        self.assertTrue(exact)
        self.assertEqual(len(perms), 9 * 8)
        fast = W.ri_t(Yt, Dt, perms[:10])
        slow = []
        for p in perms[:10]:
            fb = W.fit(Yt, W.demean2(D[p]))
            slow.append(fb.b / fb.se_cr1)
        self.assertTrue(np.allclose(fast, slow))

    def test_one_treated_country_gives_g_assignments_and_p_at_least_one_over_g(self):
        rng = np.random.default_rng(3)
        Y = rng.normal(size=(10, 20))
        D = np.zeros_like(Y)
        D[4, 10:] = 1
        perms, exact = W.ri_permutations(10, np.array([4]), rng, 99)
        self.assertTrue(exact)
        self.assertEqual(len(perms), 10)
        self.assertTrue(any((p == np.arange(10)).all() for p in perms))
        Yt, Dt = W.demean2(Y), W.demean2(D)
        p = W.p_ri(Yt, Dt, W.fit(Yt, Dt).t_cr1, np.array([4]), rng, 99)
        self.assertGreaterEqual(p, 0.1 - 1e-12)


if __name__ == "__main__":
    unittest.main()
