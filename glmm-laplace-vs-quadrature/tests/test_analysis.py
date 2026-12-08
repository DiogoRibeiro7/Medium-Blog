"""Deterministic tests for the integration rules and the fits. Only the lme4 comparison reads a data file."""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate, special

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402
import check_output as C  # noqa: E402


def toy() -> A.Clustered:
    """Three clusters of different sizes: no events, one event in four, every trial an event (binomial)."""
    rows = [("a", 0.0, 0, 1), ("a", 1.0, 0, 1), ("b", -1.0, 0, 1), ("b", 0.0, 1, 1), ("b", 1.0, 0, 1), ("b", 2.0, 0, 1)]
    rows += [("c", 0.5, 3, 3), ("c", 1.5, 2, 2)]
    X = np.array([[1.0, x] for _, x, _, _ in rows])
    y = np.array([float(r[2]) for r in rows])
    n = np.array([float(r[3]) for r in rows])
    return A.pack("toy", ("intercept", "x"), [r[0] for r in rows], X, y, n)


def exact_by_quad(data: A.Clustered, theta: np.ndarray) -> np.ndarray:
    """log L_i by direct integration over b, written independently of the analysis code."""
    beta, sigma = theta[:-1], math.exp(theta[-1])
    out = []
    for i in range(data.m):
        keep = data.n[i] > 0
        eta, y, n = data.X[i, keep] @ beta, data.y[i, keep], data.n[i, keep]

        def g(b: float, eta: np.ndarray = eta, y: np.ndarray = y, n: np.ndarray = n) -> float:
            p = special.expit(eta + b)
            return (
                float(np.prod(p**y * (1 - p) ** (n - y)))
                * math.exp(-0.5 * (b / sigma) ** 2)
                / (sigma * math.sqrt(2 * math.pi))
            )

        val, _ = integrate.quad(g, -np.inf, np.inf, epsabs=0.0, epsrel=1e-12, limit=400)
        out.append(math.log(val))
    return np.array(out)


class TestPack(unittest.TestCase):
    def test_clusters_are_padded_and_padding_contributes_nothing(self) -> None:
        d = toy()
        self.assertEqual(d.m, 3)
        self.assertEqual(d.sizes.tolist(), [2, 4, 2])
        self.assertEqual(d.n[0, 2:].tolist(), [0.0, 0.0])
        b = np.array([[0.3], [0.3], [0.3]])
        self.assertTrue(np.all(np.isfinite(A.conditional_loglik(d.X @ np.array([0.1, 0.2]), d.y, d.n, b))))
        # log C(3,3) + log C(2,2) = 0 and the Bernoulli rows add nothing.
        self.assertAlmostEqual(d.log_choose, 0.0)

    def test_response_patterns(self) -> None:
        self.assertEqual(A.response_pattern(toy()).tolist(), ["none", "mixed", "all"])


class TestIntegrals(unittest.TestCase):
    def setUp(self) -> None:
        self.d = toy()
        self.theta = np.array([-0.4, 0.7, math.log(2.5)])
        self.exact = exact_by_quad(self.d, self.theta)

    def test_posterior_mode_and_curvature(self) -> None:
        beta, sigma = self.theta[:-1], math.exp(self.theta[-1])
        eta = self.d.X @ beta
        mode, curv = A.posterior_modes(eta, self.d.y, self.d.n, sigma)

        def h(b: np.ndarray) -> np.ndarray:
            return A.conditional_loglik(eta, self.d.y, self.d.n, b[:, None])[:, 0] - 0.5 * (b / sigma) ** 2

        step = 1e-4
        grad = (h(mode + step) - h(mode - step)) / (2 * step)
        second = (h(mode + step) - 2 * h(mode) + h(mode - step)) / step**2
        np.testing.assert_allclose(grad, 0.0, atol=1e-7)
        np.testing.assert_allclose(-second, curv, rtol=1e-5)

    def test_adaptive_quadrature_converges_to_the_integral(self) -> None:
        np.testing.assert_allclose(A.cluster_logliks(self.theta, self.d, "aghq", 40), self.exact, atol=1e-10)

    def test_reference_integrator_matches_independent_quadrature(self) -> None:
        np.testing.assert_allclose(A.cluster_logliks_exact(self.theta, self.d), self.exact, atol=1e-10)

    def test_laplace_is_adaptive_quadrature_with_one_node(self) -> None:
        np.testing.assert_allclose(
            A.cluster_logliks(self.theta, self.d, "laplace"), A.cluster_logliks(self.theta, self.d, "aghq", 1)
        )
        # and it is not exact on these clusters
        self.assertGreater(np.max(np.abs(A.cluster_logliks(self.theta, self.d, "laplace") - self.exact)), 1e-3)

    def test_non_adaptive_quadrature_converges_more_slowly(self) -> None:
        ghq = np.abs(A.cluster_logliks(self.theta, self.d, "ghq", 10) - self.exact).max()
        aghq = np.abs(A.cluster_logliks(self.theta, self.d, "aghq", 10) - self.exact).max()
        self.assertLess(aghq, ghq)
        np.testing.assert_allclose(A.cluster_logliks(self.theta, self.d, "ghq", 150), self.exact, atol=1e-8)

    def test_monte_carlo_with_many_draws(self) -> None:
        draws = np.random.default_rng(7).standard_normal((self.d.m, 200_000))
        np.testing.assert_allclose(A.cluster_logliks(self.theta, self.d, "mc", draws=draws), self.exact, atol=0.01)

    def test_tiny_sigma_gives_the_logistic_regression_likelihood(self) -> None:
        theta = np.array([-0.4, 0.7, math.log(1e-6)])
        keep = self.d.n > 0
        eta = (self.d.X @ theta[:-1])[keep]
        y, n = self.d.y[keep], self.d.n[keep]
        glm = float(np.sum(y * eta - n * np.logaddexp(0.0, eta))) + self.d.log_choose
        for method, q in (("laplace", 1), ("aghq", 5), ("ghq", 5)):
            self.assertAlmostEqual(A.loglik(theta, self.d, method, q), glm, places=6)

    def test_unknown_method(self) -> None:
        with self.assertRaises(ValueError):
            A.cluster_logliks(self.theta, self.d, "simpson")


class TestFit(unittest.TestCase):
    def test_recovers_simulation_parameters_on_a_large_data_set(self) -> None:
        rng = np.random.default_rng(11)
        d = A.simulate(rng, 1500, 8, 1.0)
        f = A.fit(d, "aghq", 7)
        np.testing.assert_allclose(f.theta[:-1], A.SIM_BETA, atol=4 * np.max(f.se[:-1]))
        self.assertLess(abs(f.sigma - 1.0), 4 * f.sigma_se)
        self.assertFalse(f.boundary)

    def test_fit_maximises_and_scaling_does_not_change_the_answer(self) -> None:
        rng = np.random.default_rng(3)
        d = A.simulate(rng, 150, 5, 2.0)
        f = A.fit(d, "aghq", 5)
        for k in range(f.theta.size):
            for step in (-1e-3, 1e-3):
                other = f.theta.copy()
                other[k] += step
                self.assertLessEqual(A.loglik(other, d, "aghq", 5), f.loglik + 1e-9)
        scaled = A.Clustered(d.name, d.coef, d.X * np.array([1.0, 10.0, 0.1]), d.y, d.n, d.log_choose)
        g = A.fit(scaled, "aghq", 5)
        np.testing.assert_allclose(g.theta[:-1] * np.array([1.0, 10.0, 0.1]), f.theta[:-1], atol=1e-4)
        self.assertAlmostEqual(g.loglik, f.loglik, places=6)

    def test_cbpp_laplace_matches_lme4(self) -> None:
        """glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, binomial), lme4's Laplace fit."""
        try:
            d = A.load_cbpp()
        except RuntimeError as exc:
            self.skipTest(f"cbpp data not available: {exc}")
        f = A.fit(d, "laplace")
        np.testing.assert_allclose(f.theta[:3], [-1.3983, -0.9919, -1.1282], atol=1e-3)
        self.assertAlmostEqual(f.sigma, 0.6421, delta=1e-3)


class TestCheckOutput(unittest.TestCase):
    def test_rounding_passes_and_real_changes_fail(self) -> None:
        base = ["sigma 4.007 (SE 0.380) in 199 data sets, error 7.5e-11 and <1e-12"]
        self.assertEqual(C.compare(base, ["sigma 4.019 (SE 0.381) in 198 data sets, error 7.6e-11 and <1e-12"]), [])
        self.assertTrue(C.compare(base, ["sigma 4.107 (SE 0.380) in 199 data sets, error 7.5e-11 and <1e-12"]))
        self.assertTrue(C.compare(base, ["sigma 4.007 (SE 0.380) in 190 data sets, error 7.5e-11 and <1e-12"]))
        self.assertTrue(C.compare(base, ["sigma 4.007 (SE 0.380) in 199 data sets, error 9.5e-11 and <1e-12"]))
        self.assertTrue(C.compare(base, ["sigma 4.007 (SE 0.380) in 199 data sets, error 7.5e-11 or <1e-12"]))
        self.assertTrue(C.compare(base, base + ["extra line"]))

    def test_errors_below_the_floor_print_alike(self) -> None:
        self.assertEqual(A.small(0.0), A.small(1.8e-15))
        self.assertEqual(A.small(3.3e-6), "3.3e-06")


class TestFetch(unittest.TestCase):
    def test_digest_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.csv"
            src.write_bytes(b"a,b\n1,2\n")
            good = hashlib.sha256(src.read_bytes()).hexdigest()
            saved = dict(A.SOURCES)
            try:
                A.SOURCES["x.csv"] = {"url": src.as_uri(), "sha256": good}
                self.assertEqual(A.fetch("x.csv", Path(tmp) / "cache"), b"a,b\n1,2\n")
                A.SOURCES["y.csv"] = {"url": src.as_uri(), "sha256": "0" * 64}
                with self.assertRaises(RuntimeError):
                    A.fetch("y.csv", Path(tmp) / "cache")
            finally:
                A.SOURCES.clear()
                A.SOURCES.update(saved)


if __name__ == "__main__":
    unittest.main()
