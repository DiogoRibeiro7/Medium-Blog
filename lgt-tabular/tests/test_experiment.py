"""Deterministic checks of the simulator, transport and evaluation definitions."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from experiment import (D, Lift, VAE, copula_sample, energy, invalid_rate, matrix_root,
                        membership_auc, nearest, rbf, regression_rmse, simulate)


class TestBenchmark(unittest.TestCase):
    def test_simulator_support_and_reproducibility(self) -> None:
        a = simulate('Nonlinear', np.random.default_rng(42), 400)
        b = simulate('Nonlinear', np.random.default_rng(42), 400)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (400, D))
        self.assertTrue(np.all((a[:, 3] > a[:, 4]) & (a[:, 4] > 0)))
        self.assertEqual(invalid_rate(a, np.zeros(D), np.ones(D), 'Nonlinear'), 0.)
        a[0, 4] = a[0, 3] + 1.
        self.assertAlmostEqual(invalid_rate(a, np.zeros(D), np.ones(D), 'Nonlinear'), 1/400)
        self.assertTrue(np.isnan(invalid_rate(a, np.zeros(D), np.ones(D), 'Gaussian')))

    def test_symmetric_matrix_roots_and_bures_map(self) -> None:
        s = np.array([[2., .4], [.4, .9]])
        t = np.array([[.8, -.2], [-.2, 1.4]])
        h = matrix_root(s)
        i = matrix_root(s, True)
        np.testing.assert_allclose(h@h, s, atol=1e-12)
        np.testing.assert_allclose(i@s@i, np.eye(2), atol=1e-12)
        a = i@matrix_root(h@t@h)@i
        np.testing.assert_allclose(a@s@a, t, atol=1e-12)
        with self.assertRaises(ValueError):
            matrix_root(np.diag([0., 1.]), True)

    def test_kernel_and_identical_lift(self) -> None:
        x = simulate('Gaussian', np.random.default_rng(5), 60)
        k = rbf(x, x, 1.2)
        np.testing.assert_allclose(np.diag(k), 1.)
        np.testing.assert_allclose(k, k.T)
        lift = Lift.build(x, x[:20], 1.2, 1e-4)
        for mean_only in (True, False):
            self.assertAlmostEqual(lift.objective(x, mean_only), 0., places=10)
            np.testing.assert_allclose(lift.step(x, mean_only).velocity(x), 0., atol=1e-8)

    def test_local_descent_and_mean_only_field(self) -> None:
        rng = np.random.default_rng(3)
        train = rng.normal(size=(100, D)) + .7
        x = rng.normal(size=(100, D))
        lift = Lift.build(train, train[:20], 2., 1e-4)
        for mean_only in (True, False):
            field = lift.step(x, mean_only)
            v = field.velocity(x)
            self.assertGreater(float(np.linalg.norm(v)), 0.)
            self.assertLess(lift.objective(x+.01*v, mean_only), lift.objective(x, mean_only))
            if mean_only:
                np.testing.assert_array_equal(field.c, np.zeros_like(field.c))

    def test_energy_nearest_and_membership_controls(self) -> None:
        a = np.zeros((3, D))
        b = np.ones((3, D))
        self.assertAlmostEqual(energy(a, a), 0.)
        self.assertAlmostEqual(energy(a, b), 2.)
        np.testing.assert_array_equal(nearest(a, a), np.zeros(len(a)))
        self.assertAlmostEqual(membership_auc(a, a, b), 1.)
        self.assertAlmostEqual(membership_auc(a, a, a), .5)

    def test_copula_empirical_marginal_support(self) -> None:
        x = simulate('Nonlinear', np.random.default_rng(7), 100)
        y = copula_sample(x, np.random.default_rng(8), 500)
        self.assertTrue(np.all(y >= x.min(axis=0)-1e-12))
        self.assertTrue(np.all(y <= x.max(axis=0)+1e-12))

    def test_regression_utility_and_vae_likelihood(self) -> None:
        rng = np.random.default_rng(22)
        x = rng.normal(size=(200, D-1))
        y = .4*x[:, 0] + .7*x[:, 1]*x[:, 2]
        a = np.column_stack((x, y))
        self.assertLess(regression_rmse(a[:150], a[150:]), .03)
        torch.manual_seed(4)
        net = VAE().double()
        t = torch.from_numpy(a[:12])
        loss = net.loss(t, 1.)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in net.parameters()))
        z = torch.zeros((12, 4), dtype=torch.float64)
        eps = torch.zeros_like(t)
        self.assertEqual(net.generate(z, eps).shape, (12, D))
        self.assertFalse(np.array_equal(net.generate(z, eps), net.generate(z, torch.ones_like(t))))


if __name__ == '__main__':
    unittest.main()
