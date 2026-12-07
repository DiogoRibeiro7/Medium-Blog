"""Known-answer and timing tests for the lagged descriptive models."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dynamics  # noqa: E402


class DynamicsTests(unittest.TestCase):
    def test_fixed_effects_known_coefficient(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        for i, country in enumerate(("A", "B", "C")):
            for year in range(2000, 2010):
                x, own, prod = rng.normal(size=3)
                y = 2.5 * x - 0.7 * own + 0.3 * prod + i + 0.2 * (year - 2000)
                rows.append(dynamics.Observation(country, year, x, own, prod, y))
        beta, n = dynamics.fit(rows)
        self.assertAlmostEqual(beta, 2.5, places=10)
        self.assertEqual(n, 30)

    def test_horizon_and_timing(self) -> None:
        levels = {
            ("PRT", t): {"pay": 0.03 * (t - 1995), "productivity": 0.02 * (t - 1995)}
            for t in range(1995, 2025)
        }
        rows = dynamics.sample(levels, "pay", "productivity", 3, ("PRT",))
        self.assertEqual(len(rows), 26)
        self.assertEqual(rows[0].year, 1996)
        self.assertEqual(rows[-1].year, 2021)
        self.assertAlmostEqual(rows[0].x, 3.0)
        self.assertAlmostEqual(rows[0].y, 2.0)
        clean = dynamics.sample(levels, "pay", "productivity", 3, ("PRT",), True)
        self.assertTrue(all(not ({2020, 2021} & set(range(r.year - 1, r.year + 4))) for r in clean))

    def test_missing_not_imputed(self) -> None:
        levels = {("PRT", t): {"pay": float(t), "capital": float(t), "productivity": float(t)}
                  for t in range(1995, 2025)}
        del levels["PRT", 2000]["pay"]
        years = {r.year for r in dynamics.sample(levels, "pay", "capital", 1, ("PRT",))}
        self.assertNotIn(2000, years)
        self.assertNotIn(2001, years)

    def test_rank_deficiency(self) -> None:
        rows = [dynamics.Observation(c, t, 1.0, 1.0, None, math.log(t))
                for c in ("A", "B") for t in range(2000, 2006)]
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            dynamics.fit(rows)


if __name__ == "__main__":
    unittest.main()
