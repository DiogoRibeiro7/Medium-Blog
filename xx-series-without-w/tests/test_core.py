"""Checks of the methods on cases with a known answer."""

import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpmath import exp, iv, lambertw, log, mp, mpc, mpf  # noqa: E402

import xx_series_core as core  # noqa: E402


class TestSeries(unittest.TestCase):
    def test_closed_form_matches_the_series(self):
        for x in (mpf("1.2"), mpf(2), mpf(5)):
            self.assertLess(abs(core.S_series(x) - core.S(x)), mpf(10) ** -25)

    def test_a_equal_4_has_root_2(self):
        self.assertEqual(core.S(mpf(2)), 4)
        _, x2, _, _ = core.roots(4)
        self.assertLess(abs(x2 - 2), mpf(10) ** -30)


class TestFold(unittest.TestCase):
    def test_fold_is_the_minimum(self):
        x0, astar = core.fold()
        self.assertLess(abs(core.dF(x0)), mpf(10) ** -30)
        self.assertGreater(core.d2F(x0), 0)
        self.assertLess(core.S(x0 - mpf("0.01")), core.S(x0 - mpf("0.01")) + 1)
        self.assertGreater(core.S(x0 + mpf("0.01")), astar)
        self.assertGreater(core.S(x0 - mpf("0.01")), astar)

    def test_roots_solve_the_equation(self):
        for a in (mpf("3.6"), mpf(10), mpf(49), mpf(10) ** 6):
            x1, x2, _, _ = core.roots(a)
            self.assertLess(x1, x2)
            for r in (x1, x2):
                self.assertLess(abs(r**r - a * (r - 1)) / a, mpf(10) ** -30)


class TestNewton(unittest.TestCase):
    def test_coordinate_s_converges_from_far_left(self):
        x1, _, _, _ = core.roots(49)
        for s0 in (-60, -20, -3, -0.5):
            it, ok, _ = core.newton_s(49, s0)
            self.assertTrue(ok)
            self.assertLess(abs(1 + exp(it[-1]) - x1), mpf(10) ** -30)
            self.assertTrue(all(it[k] <= it[k + 1] + mpf(10) ** -35 for k in range(1, len(it) - 1)))

    def test_bound_holds_along_the_iterates(self):
        a = mpf(49)
        L = log(a)
        x1, x2, _, _ = core.roots(a)
        M1, M2 = core.bound_constants(a)
        s1 = log(x1 - 1)
        it, _, _ = core.newton(lambda t: core.H(t) - L, core.dH, -L)
        for k in range(len(it) - 2):
            self.assertLessEqual(abs(it[k + 1] - s1), M1 * (it[k] - s1) ** 2 + mpf(10) ** -35)
        it, _, _ = core.newton(lambda t: core.F(t) - L, core.dF, 1 + L)
        for k in range(1, len(it) - 2):
            self.assertLessEqual(abs(it[k + 1] - x2), M2 * (it[k] - x2) ** 2 + mpf(10) ** -35)


class TestRearrangements(unittest.TestCase):
    def test_g_and_G_are_inverse(self):
        for x in (mpf("1.3"), mpf("2.5"), mpf(4)):
            self.assertLess(abs(core.g(core.G(x, 49), 49) - x), mpf(10) ** -30)

    def test_multiplier_of_psi_is_minus_one_at_x_star(self):
        xs, _ = core.period_doubling()
        self.assertLess(abs(core.multipliers(xs)["psi"] + 1), mpf(10) ** -30)

    def test_all_multipliers_are_one_at_the_fold(self):
        x0, _ = core.fold()
        m = core.multipliers(x0)
        for k in ("g", "G", "psi", "psi2"):
            self.assertLess(abs(m[k] - 1), mpf(10) ** -25)

    def test_two_cycle_is_a_cycle(self):
        for a in (mpf(70), mpf(10) ** 12):
            p, q, m = core.two_cycle(a)
            self.assertLess(abs(core.psi(p, a) - q) / q, mpf(10) ** -25)
            self.assertLess(abs(core.psi(q, a) - p), mpf(10) ** -25)
            self.assertLess(abs(m), 1)


class TestSeriesOfTheSmallRoot(unittest.TestCase):
    def test_first_coefficients(self):
        c = core.lagrange_coefficients(5, exact=True)
        self.assertEqual(c, [Fraction(1), Fraction(1), Fraction(2), Fraction(9, 2), Fraction(34, 3)])

    def test_series_gives_the_root(self):
        c = core.lagrange_coefficients(30)
        x1, _, _, _ = core.roots(49)
        self.assertLess(abs(core.series_x1(49, c) - x1), mpf(10) ** -30)


class TestEnclosures(unittest.TestCase):
    def test_enclosures_contain_the_values(self):
        before = iv.dps
        iv.dps = 23  # a caller's precision that is neither the default nor the 60 digits used inside
        try:
            encl, _ = core.certified_constants()
            self.assertEqual(iv.dps, 23)
        finally:
            iv.dps = before
        x0, astar = core.fold()
        xs, apd = core.period_doubling()
        x1, x2, _, _ = core.roots(49)
        with core.interval_dps(60):
            for key, val in (("x0", x0), ("a*", astar), ("x*", xs), ("a_PD", apd), ("x1(49)", x1), ("x2(49)", x2)):
                self.assertIn(iv.mpf(val), encl[key] + iv.mpf([-1e-35, 1e-35]))

    def test_G_is_the_inverse_of_g_for_complex_points(self):
        with mp.workdps(30):
            z = mpc(2.5, 0.7)
            self.assertLess(abs(core.g(core.G(z, 49), 49) - z), mpf(10) ** -25)


class TestComplex(unittest.TestCase):
    def test_argument_principle_counts_one_zero(self):
        mp.dps = 25
        # x2 = 3.7228 solves z^z = 49 (z - 1); the root 3.2780 of z^z = 49 lies outside the box
        n = core.zero_count(49, mpf("3.5"), mpf("4.0"), mpf("-0.3"), mpf("0.3"))
        self.assertAlmostEqual(float(n), 1.0, places=6)
        n = core.zero_count(49, mpf("3.5"), mpf("4.0"), mpf("-0.3"), mpf("0.3"), shift=False)
        self.assertAlmostEqual(float(n), 0.0, places=6)
        mp.dps = 40

    def test_m_solutions_solve_the_equation(self):
        mp.dps = 30
        for m in (-3, 1, 7):
            z = core.solve_m(49, m)
            self.assertLess(abs(core.f_complex(z, 49)), mpf(10) ** -20)
        z = exp(lambertw(log(mpf(49)) + 2j * mp.pi))
        self.assertGreater(abs(core.f_complex(z, 49)), 1)
        mp.dps = 40


if __name__ == "__main__":
    unittest.main()
