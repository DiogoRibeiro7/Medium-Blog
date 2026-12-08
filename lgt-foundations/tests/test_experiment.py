"""Numerical checks of the independent LGT implementation."""
import unittest
import numpy as np
from experiment import root, rbf, field, objective, target


class TransportTests(unittest.TestCase):
    def test_root(self) -> None:
        a = np.array([[2., .4], [.4, 1.]])
        np.testing.assert_allclose(root(a) @ root(a), a, atol=1e-12)
        np.testing.assert_allclose(root(a, True) @ a @ root(a, True), np.eye(2), atol=1e-12)

    def test_kernel(self) -> None:
        x = np.array([[0., 0.], [1., 0.]])
        np.testing.assert_allclose(rbf(x, x, 1.), [[1., np.exp(-.5)], [np.exp(-.5), 1.]])

    def test_identical_distributions(self) -> None:
        x = target(np.random.default_rng(42), 60)
        s = field(x, x, x[:12], .8, 1e-4)
        np.testing.assert_allclose(s.velocity(x), 0, atol=1e-8)
        self.assertAlmostEqual(objective(x, x, x[:12], .8, 1e-4), 0., places=9)

    def test_descent(self) -> None:
        rng = np.random.default_rng(9)
        x, y = rng.normal(size=(80, 2)), target(rng, 80)
        s = field(x, y, y[:12], 1., 1e-4)
        before = objective(x, y, y[:12], 1., 1e-4)
        after = objective(x + .01 * s.velocity(x), y, y[:12], 1., 1e-4)
        self.assertLess(after, before)


if __name__ == '__main__':
    unittest.main()
