"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import unittest

import numpy as np

import real_data as rd


class TestRealData(unittest.TestCase):
    def test_ewma_uses_only_past_losses(self) -> None:
        x = np.array([[1.], [2.], [3.], [-1.]]*4)
        extra = np.array([[5.], [0.]])
        sig, ahead = rd.ewma(x, extra)
        var = x[:12].var(axis=0)
        expected = []
        for v in np.r_[x[:, 0], extra[:, 0]]:
            expected.append(np.sqrt(var))
            var = rd.LAMBDA*var+(1-rd.LAMBDA)*v*v
        np.testing.assert_allclose(np.r_[sig[:, 0], ahead[:, 0]], np.ravel(expected))
        sig2, _ = rd.ewma(np.r_[x[:-1], [[99.]]], extra)
        np.testing.assert_allclose(sig2, sig)  # the last loss does not enter its own volatility

    def test_kupiec_and_christoffersen(self) -> None:
        hits = np.zeros(100, dtype=bool)
        hits[::20] = True
        self.assertAlmostEqual(rd.kupiec(hits, .05), 1.)
        self.assertLess(rd.kupiec(np.ones(100, dtype=bool), .05), 1e-10)
        self.assertGreater(rd.christoffersen(hits), .05)
        clustered = np.zeros(100, dtype=bool)
        clustered[40:45] = True
        self.assertLess(rd.christoffersen(clustered), .01)
        self.assertTrue(np.isnan(rd.christoffersen(np.zeros(50, dtype=bool))))

    def test_risk_orders_var_and_es(self) -> None:
        loss = np.random.default_rng(5).standard_t(4, size=20000)
        q95, e95, q99, e99 = rd.risk(loss)
        self.assertTrue(q95 < e95 and q95 < q99 < e99)


if __name__ == '__main__':
    unittest.main()
