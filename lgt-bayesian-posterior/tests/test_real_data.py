"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.special import log_expit

import real_data as rd


class TestRealData(unittest.TestCase):
    def setUp(self) -> None:
        cluster = np.array([1, 1, 1, 2, 2, 3])
        x = np.column_stack((np.ones(6), [0, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 0], [0, 0, 0, 1, 1, 1]))
        self.model = rd.GLMM.build(cluster, x, np.array([2., 0., 5., 1., 1., 0.]), np.array([10., 8., 9., 4., 5., 1.]))

    def test_aghq_matches_direct_integration(self) -> None:
        """25-node adaptive Gauss-Hermite against a dense trapezoid rule on [-60, 60]."""
        grid = np.linspace(-60., 60., 400_001)
        for theta, tol in ((np.array([-.5, .3, -.2, .4, np.log(.7)]), 1e-8), (np.array([.2, -1., .5, 0., np.log(3.)]), 1e-5)):
            beta, s = theta[:4], np.exp(theta[4])
            direct = 0.
            for g in range(3):
                z = (self.model.x[g]@beta)[:, None]+grid[None, :]
                ll = np.sum(self.model.y[g][:, None]*log_expit(z)+(self.model.n[g]-self.model.y[g])[:, None]*log_expit(-z), axis=0)
                ll -= grid**2/(2*s*s)
                top = ll.max()
                direct += top+np.log(np.trapezoid(np.exp(ll-top), grid))-.5*np.log(2*np.pi*s*s)
            prior = -np.sum(beta**2)/50-s**2/(2*2.5**2)+theta[4]
            self.assertAlmostEqual(float(self.model.log_posterior(theta)[0]), direct+prior, delta=tol)

    def test_modes_solve_the_score_equation(self) -> None:
        theta = np.array([[.1, .2, -.3, .4, np.log(5.)], [-2., 0., 0., 0., np.log(.1)]])
        eta = np.einsum('grk,bk->bgr', self.model.x, theta[:, :4])
        s2 = np.exp(theta[:, 4])[:, None]**2
        u = self.model.modes(eta, s2)
        p = 1/(1+np.exp(-(eta+u[..., None])))
        np.testing.assert_allclose(np.sum(self.model.y-self.model.n*p, axis=-1)-u/s2, 0., atol=1e-9)

    def test_split_rhat_and_evenly(self) -> None:
        draws = np.random.default_rng(6).normal(size=(4, 2000, 5))
        self.assertLess(float(rd.split_rhat(draws).max()), 1.01)
        shifted = draws.copy()
        shifted[0] += 3.
        self.assertGreater(float(rd.split_rhat(shifted).max()), 1.2)
        np.testing.assert_array_equal(rd.evenly(np.arange(10), 3), [0, 4, 9])

    def test_predictive_shapes_and_event(self) -> None:
        theta = np.tile([-1.4, -1., -1.1, -1.6, np.log(.7)], (50, 1))
        z, u = np.zeros(50), np.full((50, 2), .5)
        cbpp = rd.predictive('cbpp', theta, z, u)
        self.assertEqual(cbpp.shape, (50, 2))
        self.assertTrue(np.all((cbpp*20) % 1 == 0))
        toe = rd.predictive('toenail', theta, z, u)
        self.assertTrue(np.all((toe > 0) & (toe < 1)))
        self.assertAlmostEqual(rd.event('toenail', toe), float(toe[:, 1].mean()))


if __name__ == '__main__':
    unittest.main()
