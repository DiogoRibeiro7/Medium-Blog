"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import datetime as dt
import unittest

import numpy as np

import experiment as ex
import real_data as rd


class TestRealData(unittest.TestCase):
    def setUp(self) -> None:
        a = rd.hour(dt.datetime(2019, 1, 1))
        hours = [h for h in range(a, a+30) if h != a+12]  # one missing hour splits the run
        self.loads = [{h: float(h-a) for h in hours}, {h: 2.*(h-a) for h in hours}]
        self.a = a

    def test_segments_break_at_missing_hours(self) -> None:
        runs = rd.segments(self.loads, 'validation')
        self.assertEqual([(first-self.a, len(r)) for first, r in runs], [(0, 12), (13, 17)])

    def test_origins_never_cross_a_gap(self) -> None:
        runs = rd.segments(self.loads, 'validation')
        ctx, target, when = rd.origins(runs, np.zeros(2), np.ones(2))
        self.assertEqual(len(ctx), 2+4)  # runs of 12 and 17 hours give origins 0, 4 and 0, 4, 8, 12
        for c, y, h in zip(ctx, target, when):
            np.testing.assert_allclose(c, [h-self.a, 2*(h-self.a)])
            np.testing.assert_allclose(y.reshape(ex.H, ex.C)[:, 0], h-self.a+np.arange(1, ex.H+1))

    def test_var_fit_recovers_a_noiseless_recurrence(self) -> None:
        x = np.zeros((40, 2))
        x[0] = [1., -1.]
        for t in range(1, 40):
            x[t] = .3+x[t-1]@np.array([[.5, .1], [-.2, .4]])
        beta, residual = rd.var_fit([(0, x[:20]), (0, x[20:])], np.zeros(2), np.ones(2))
        np.testing.assert_allclose(beta, [[.3, .3], [.5, .1], [-.2, .4]], atol=1e-8)
        np.testing.assert_allclose(residual, 0., atol=1e-8)


if __name__ == '__main__':
    unittest.main()
