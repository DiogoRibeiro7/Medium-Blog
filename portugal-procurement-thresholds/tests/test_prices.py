"""The fixed-effects price model recovers a planted bidder effect despite buyer and market effects."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prices  # noqa: E402


class Demean(unittest.TestCase):
    def test_one_way_equals_group_demeaning(self):
        rng = np.random.default_rng(0)
        g = rng.integers(0, 20, 500)
        y = rng.normal(size=500) + g
        out = prices.demean(y, [g])[:, 0]
        expected = y - pd.Series(y).groupby(g).transform("mean").to_numpy()
        np.testing.assert_allclose(out, expected, atol=1e-9)


class Fit(unittest.TestCase):
    def test_recovers_bidder_effects_with_confounded_buyers(self):
        rng = np.random.default_rng(1)
        n = 40_000
        buyer = rng.integers(0, 400, n)
        market = rng.integers(0, 60, n)
        buyer_effect = rng.normal(0, 0.1, 400)
        # Buyers with a high base-price habit also attract fewer bidders: a naive comparison is biased.
        lam = np.exp(1.0 - 3 * buyer_effect[buyer])
        bidders = 1 + rng.poisson(lam)
        true = {1: 0.0, 2: -0.04, 3: -0.07, 4: -0.09, 5: -0.11}
        effect = np.array([true[min(b, 5)] for b in bidders])
        y = effect + buyer_effect[buyer] + rng.normal(0, 0.05, 60)[market] + rng.normal(0, 0.05, n)
        df = pd.DataFrame({"y": y, "buyer": buyer, "market": market, "bidders": bidders})
        df = df.join(prices.bidder_dummies(df["bidders"]))
        res = prices.fit(df, "y", ["b2", "b3", "b4", "b5plus"], ["buyer", "market"], "buyer")
        np.testing.assert_allclose(res.coef, [-0.04, -0.07, -0.09, -0.11], atol=0.006)
        self.assertTrue(np.all(res.se > 0) and np.all(res.se < 0.01))
        gaps = prices.gap_vs_single(res)
        self.assertAlmostEqual(gaps["b5plus"][0], 100 * np.expm1(-0.11), delta=0.7)


if __name__ == "__main__":
    unittest.main()
