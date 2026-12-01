import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import Club, best_response, majority_buffer, recapitalise, share_by, simulate, tullock_symmetric  # noqa: E402


class Recapitalisation(unittest.TestCase):
    def test_full_subscription_keeps_share(self):
        m, a = recapitalise(0.67, 50.0, 65.0, c=1e9)
        self.assertAlmostEqual(m, 0.67)
        self.assertAlmostEqual(a, 0.67 * 65.0)

    def test_no_subscription_scales_share_down(self):
        m, _ = recapitalise(0.67, 50.0, 50.0, c=0.0)
        self.assertAlmostEqual(m, 0.335)

    def test_buffer_rule(self):
        # The majority survives exactly when the members pay at least R/2 minus the buffer.
        m0, s, R = 0.6, 100.0, 60.0
        need = R / 2 - majority_buffer(m0, s)
        self.assertAlmostEqual(recapitalise(m0, s, R, need)[0], 0.5)
        self.assertLess(recapitalise(m0, s, R, need - 0.01)[0], 0.5)


class Simulation(unittest.TestCase):
    def test_reproducible(self):
        a = simulate(Club(), 500, 10, 3)
        b = simulate(Club(), 500, 10, 3)
        np.testing.assert_array_equal(a["m"], b["m"])

    def test_share_never_rises(self):
        m = simulate(Club(mu=-10.0), 2000, 20, 4)["m"]
        self.assertTrue(np.all(np.diff(m, axis=1) <= 1e-12))

    def test_full_payment_never_loses_majority(self):
        res = simulate(Club(mu=-30.0, c=1e9), 2000, 20, 5)
        self.assertEqual(share_by(res["lost"], 20), 0.0)

    def test_no_risk_no_recap(self):
        res = simulate(Club(mu=10.0, sigma=0.0, q=0.0), 100, 20, 6)
        self.assertTrue(np.all(res["first_recap"] < 0))
        self.assertTrue(np.allclose(res["E"][:, -1], Club().E0 + 200.0))

    def test_refuse_never_dilutes(self):
        res = simulate(Club(mu=-30.0, q=0.3), 1000, 20, 7, policy="refuse")
        self.assertTrue(np.all(res["m"] == Club().m0))
        self.assertGreater(share_by(res["insolvent"], 20), 0.5)


class Contest(unittest.TestCase):
    def test_closed_form(self):
        t = tullock_symmetric(3, 1.0, 50.0)
        self.assertAlmostEqual(t["each"], 50.0 * 2 / 9)
        self.assertAlmostEqual(t["dissipated"], 2 / 3)

    def test_symmetric_equilibrium_is_a_best_reply(self):
        grid = np.linspace(0.001, 1.0, 200_001)
        for n, r in ((2, 1.0), (3, 1.0), (3, 1.4), (4, 0.8)):
            s = tullock_symmetric(n, r, 1.0)["each"]
            self.assertAlmostEqual(best_response(s, n, r, 1.0, grid), s, places=3)

    def test_full_dissipation_beyond_bound(self):
        self.assertFalse(tullock_symmetric(3, 2.0)["pure"])
        self.assertEqual(tullock_symmetric(3, 2.0)["dissipated"], 1.0)


if __name__ == "__main__":
    unittest.main()
