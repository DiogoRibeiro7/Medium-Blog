"""Tests of the methods on cases where the answer is known.

python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pca_core as P  # noqa: E402


class TestPCA(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(5, 5))
        self.X = rng.normal(size=(2000, 5)) @ A

    def test_eigendecomposition_matches_svd(self):
        _, lam, V = P.pca_eig(self.X)
        lam_svd, V_svd = P.pca_svd(self.X)
        np.testing.assert_allclose(lam, lam_svd, rtol=1e-10)
        np.testing.assert_allclose(V, V_svd, atol=1e-8)

    def test_eigenvectors_orthonormal_and_scores_uncorrelated(self):
        mean, lam, V = P.pca_eig(self.X)
        np.testing.assert_allclose(V.T @ V, np.eye(5), atol=1e-12)
        Z = (self.X - mean) @ V
        np.testing.assert_allclose(np.cov(Z, rowvar=False), np.diag(lam), atol=1e-8)

    def test_trace_is_total_variance(self):
        _, lam, _ = P.pca_eig(self.X)
        self.assertAlmostEqual(lam.sum(), np.var(self.X, axis=0, ddof=1).sum(), places=8)

    def test_projected_variance_peaks_at_first_axis(self):
        S = np.array([[2.0, 0.8], [0.8, 1.0]])
        theta = np.radians(np.arange(0, 180, 0.01))
        var = P.projected_variance(S, theta)
        lam = np.linalg.eigvalsh(S)
        self.assertAlmostEqual(var.max(), lam[1], places=6)
        self.assertAlmostEqual(var.min(), lam[0], places=6)
        self.assertAlmostEqual(theta[var.argmax()], P.first_axis_angle(S), places=3)

    def test_correlation_matrix_eigenvalues(self):
        for rho in (0.2, 0.5, 0.9):
            w = np.linalg.eigvalsh(np.array([[1, rho], [rho, 1]]))
            np.testing.assert_allclose(w, [1 - rho, 1 + rho])


class TestMonitoring(unittest.TestCase):
    def test_spe_is_squared_distance_to_subspace(self):
        rng = np.random.default_rng(1)
        Z = rng.normal(size=(3000, 3)) * [3.0, 1.0, 0.1]
        m = P.PCAMonitor(2).fit(Z)
        x = np.array([[0.0, 0.0, 2.0]])
        self.assertAlmostEqual(float(m.spe(x)[0]), 4.0, delta=0.05)

    def test_t2_of_full_pca_is_mahalanobis(self):
        rng = np.random.default_rng(2)
        Z = rng.normal(size=(4000, 4)) @ rng.normal(size=(4, 4))
        m = P.PCAMonitor(4).fit(Z)
        t2, spe = m.statistics(Z[:50])
        D = Z[:50] - Z.mean(axis=0)
        maha = np.einsum("ij,jk,ik->i", D, np.linalg.inv(np.cov(Z, rowvar=False)), D)
        np.testing.assert_allclose(t2, maha, rtol=1e-6)
        np.testing.assert_allclose(spe, 0, atol=1e-10)

    def test_jackson_mudholkar_close_to_chi_square_for_equal_eigenvalues(self):
        # SPE / λ is chi-square with m degrees of freedom when the m residual eigenvalues equal λ
        for m in (3, 6, 12):
            lim = P.jackson_mudholkar_limit(np.full(m, 0.5), 0.01)
            exact = 0.5 * stats.chi2.ppf(0.99, m)
            self.assertLess(abs(lim / exact - 1), 0.02)

    def test_skab_limit_differs_from_jackson_mudholkar(self):
        rng = np.random.default_rng(3)
        Z = rng.normal(size=(400, 6)) * [3, 2, 1, 0.6, 0.4, 0.3]
        Z = (Z - Z.mean(0)) / Z.std(0)
        w = np.sort(np.linalg.eigvalsh(np.cov(Z.T)))[::-1]
        jm = P.jackson_mudholkar_limit(w[3:], 0.001)
        sk = P.skab_implementation_limit(Z, 3, 0.999)
        self.assertGreater(abs(sk / jm - 1), 0.1)


class TestPumps(unittest.TestCase):
    def test_affinity_laws(self):
        s = np.array([0.5, 1.0])
        C = P.pump_curves(s, np.zeros(2))
        np.testing.assert_allclose(C[:, 0], s)
        np.testing.assert_allclose(C[:, 1], s**2)
        np.testing.assert_allclose(C[:, 2], s**3)

    def test_faults_change_only_their_sensors(self):
        X0, _, _ = P.simulate_pumps(np.random.default_rng(4), 100)
        Xa, _, _ = P.simulate_pumps(np.random.default_rng(4), 100, "bearing")
        Xb, _, _ = P.simulate_pumps(np.random.default_rng(4), 100, "impeller")
        np.testing.assert_allclose((Xa - X0)[:, 4], 0.08)
        np.testing.assert_allclose((Xa - X0)[:, 5], 0.05)
        np.testing.assert_allclose(np.delete(Xa - X0, [4, 5], axis=1), 0)
        np.testing.assert_allclose(Xb[:, 0], 0.96 * X0[:, 0])
        np.testing.assert_allclose(np.delete(Xb - X0, [0, 1], axis=1), 0)


class TestSKABHelpers(unittest.TestCase):
    def test_family_labels(self):
        self.assertEqual(P.family("valve1/3"), "inlet valve")
        self.assertEqual(P.family("valve2/0"), "outlet valve")
        self.assertEqual(P.family("other/4"), "leak or addition")
        self.assertEqual(P.family("other/9"), "rotor imbalance")
        self.assertEqual(P.family("other/13"), "cavitation")
        self.assertEqual(P.family("other/14"), "warm water")


if __name__ == "__main__":
    unittest.main()
