"""Independent numerical identities and physical consistency checks."""
from __future__ import annotations

import unittest
import numpy as np
from experiment import (CELLS, DX, FORCE, RANK, POD, Scale, conductivity,
                        evaluate, flux, material, operator, qoi, solve)
from flow import Lift, root


class TestPDE(unittest.TestCase):
    """Check solver, POD and Galerkin against independent identities."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.theta = material('Mixture material', self.rng, 20)
        self.u = solve(self.theta)

    def test_material_positivity(self) -> None:
        for process in ('Gaussian material', 'Mixture material'):
            a = conductivity(material(process, self.rng, 100))
            self.assertEqual(a.shape, (100, CELLS))
            self.assertTrue(np.all(a > 0))
        with self.assertRaises(ValueError):
            conductivity(np.zeros((2, 3)))

    def test_full_solver_against_independent_matrix(self) -> None:
        for theta, u in zip(self.theta[:3], self.u[:3]):
            a = conductivity(theta[None, :])[0]
            # Independently assemble the tridiagonal stiffness matrix.
            matrix = (np.diag(a[:-1] + a[1:]) - np.diag(a[1:-1], 1)
                      - np.diag(a[1:-1], -1)) / DX**2
            np.testing.assert_allclose(u[1:-1], np.linalg.solve(matrix, FORCE),
                                       atol=1e-12, rtol=1e-11)

    def test_full_solver_conservation_and_boundary(self) -> None:
        np.testing.assert_array_equal(self.u[:, [0, -1]], 0.)
        np.testing.assert_allclose(operator(self.theta, self.u),
                                   np.broadcast_to(FORCE, (len(self.theta), CELLS-1)), atol=1e-10)
        q = flux(self.theta, self.u)
        np.testing.assert_allclose(q[:, -1]-q[:, 0], DX*FORCE.sum(), atol=1e-12)
        diss = DX*np.sum(conductivity(self.theta)*(np.diff(self.u, axis=1)/DX)**2, axis=1)
        work = DX*np.sum(self.u[:, 1:-1]*FORCE, axis=1)
        np.testing.assert_allclose(diss, work, atol=1e-12)

    def test_pod_orthogonality_and_projection(self) -> None:
        pod = POD.fit(self.u)
        np.testing.assert_allclose(pod.modes.T@pod.modes, np.eye(RANK), atol=1e-12)
        approx = pod.decode(pod.encode(self.u))
        np.testing.assert_allclose((self.u[:, 1:-1]-approx[:, 1:-1])@pod.modes, 0., atol=1e-12)
        np.testing.assert_array_equal(approx[:, [0, -1]], 0.)
        np.testing.assert_allclose(pod.encode(approx), pod.encode(self.u), atol=1e-12)

    def test_galerkin_orthogonality_and_energy_optimality(self) -> None:
        pod = POD.fit(self.u)
        new = material('Mixture material', self.rng, 10)
        gal = pod.galerkin(new)
        exact = solve(new)
        proj = pod.decode(pod.encode(exact))
        np.testing.assert_allclose((operator(new, gal)-FORCE)@pod.modes, 0., atol=1e-10)
        a = conductivity(new)
        gal_energy = np.sum(a*np.diff(gal-exact, axis=1)**2, axis=1)
        proj_energy = np.sum(a*np.diff(proj-exact, axis=1)**2, axis=1)
        self.assertTrue(np.all(gal_energy <= proj_energy + 1e-12))
        np.testing.assert_array_equal(gal[:, [0, -1]], 0.)

    def test_exact_metrics_and_perturbed_solution(self) -> None:
        ts = Scale.fit(self.theta)
        metrics = evaluate(self.theta, self.u, self.theta, self.u, ts, .1)
        for key in ('joint_energy','field_energy','qoi_w1','relative_l2','residual','flux_balance','work_balance','boundary'):
            self.assertAlmostEqual(metrics[key], 0., places=10, msg=key)
        wrong = evaluate(self.theta, self.u*.5, self.theta, self.u, ts, .1)
        self.assertAlmostEqual(wrong['relative_l2'], .5)
        self.assertAlmostEqual(wrong['residual'], .5)
        self.assertAlmostEqual(wrong['flux_balance'], .5)
        self.assertAlmostEqual(wrong['work_balance'], .5)
        self.assertEqual(wrong['boundary'], 0.)
        np.testing.assert_allclose(qoi(self.u*.5), .5*qoi(self.u))

    def test_scale_roundtrip(self) -> None:
        scale = Scale.fit(self.theta)
        np.testing.assert_allclose(scale.inverse(scale.transform(self.theta)), self.theta, atol=1e-12)
        with self.assertRaises(ValueError):
            Scale.fit(np.ones((10, 4)))

    def test_bures_map_and_descent(self) -> None:
        x = self.rng.normal(size=(80, 3)); y = self.rng.normal(loc=.5, scale=1.2, size=(80, 3))
        lift = Lift.build(y, y[:12], 1.)
        _, s = lift.source(x)
        sh, si = root(s), root(s, True)
        a = si@root(sh@lift.st@sh)@si
        np.testing.assert_allclose(a@s@a, lift.st, atol=1e-9)
        for mean_only in (True, False):
            step = lift.field(x, mean_only)
            before = lift.objective(x, mean_only)
            self.assertLess(lift.objective(x+1e-3*step.velocity(x), mean_only), before)


if __name__ == '__main__':
    unittest.main()
