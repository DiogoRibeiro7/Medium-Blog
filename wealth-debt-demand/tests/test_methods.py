"""Splicing, aggregation, group shares, propensities and the panel regression on hand-built cases."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import measures  # noqa: E402
import panel  # noqa: E402
import panelreg  # noqa: E402


class Measures(unittest.TestCase):
    def test_splice_rescales_the_early_part(self):
        early = pd.Series([10.0, 20.0, 30.0], index=[1989, 1990, 1991])
        late = pd.Series([60.0, 70.0], index=[1991, 1992])
        s = measures.splice(early, late, 1991)
        self.assertEqual(s.loc[1991], 60.0)
        self.assertAlmostEqual(s.loc[1990], 40.0)
        self.assertAlmostEqual(s.loc[1989], 20.0)

    def test_weighted_ratio_skips_missing_countries(self):
        pct = pd.DataFrame({"A": [50.0, 50.0], "B": [100.0, np.nan]}, index=[2000, 2001])
        base = pd.DataFrame({"A": [100.0, 100.0], "B": [300.0, 300.0]}, index=[2000, 2001])
        gdp = pd.DataFrame({"A": [200.0, 200.0], "B": [400.0, 400.0]}, index=[2000, 2001])
        r = measures.weighted_ratio(pct, base, gdp)
        self.assertAlmostEqual(r.loc[2000, "value"], 100 * (50 + 300) / 600)
        self.assertAlmostEqual(r.loc[2001, "value"], 100 * 50 / 200)
        self.assertAlmostEqual(r.loc[2001, "coverage"], 200 / 600)

    def test_group_shares_add_to_100(self):
        row = pd.Series({"B50": 5.0, "D6": 5.0, "D7": 10.0, "D8": 10.0, "D9": 10.0, "D10": 60.0})
        g = measures.group_shares(row)
        self.assertAlmostEqual(g.sum(), 100.0)
        self.assertAlmostEqual(g["MID40"], 35.0)

    def test_propensities(self):
        q = pd.DataFrame(
            {
                "B6G_B": [100.0] * 5,
                "B8G_B": [-20.0, 0.0, 10.0, 20.0, 40.0],
                "D1_C": [10.0, 20.0, 20.0, 20.0, 30.0],
                "D4_C": [0.0, 0.0, 0.0, 0.0, 10.0],
            },
            index=["QG1", "QG2", "QG3", "QG4", "QG5"],
        )
        p = measures.propensities(q)
        self.assertAlmostEqual(p["apc_QG1"], 1.2)
        self.assertAlmostEqual(p["apc_property"], 0.6)
        self.assertAlmostEqual(p["apc_wages"], 0.1 * 1.2 + 0.2 * 1.0 + 0.2 * 0.9 + 0.2 * 0.8 + 0.3 * 0.6)
        self.assertAlmostEqual(p["top_share_saving"], 40 / 50)

    def test_changes_and_growth(self):
        s = pd.Series([100.0, 110.0, 121.0, 133.1], index=[2000, 2001, 2002, 2003])
        self.assertAlmostEqual(measures.change_over(s, 2).loc[2002], 21.0)
        self.assertAlmostEqual(measures.log_growth(s, 3).loc[2000], 300 * np.log(1.1))
        self.assertTrue(np.isnan(measures.log_growth(s, 3).loc[2001]))


class PanelRegression(unittest.TestCase):
    def make(self, beta, n_countries=20, years=30, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for c in range(n_countries):
            alpha = rng.normal(0, 5)
            for t in range(years):
                x = rng.normal(0, 5)
                z = rng.normal(0, 5)
                rows.append({"country": f"C{c}", "year": t, "x": x, "z": z, "y": alpha + beta * x + 0.1 * z + rng.normal(0, 1)})
        return pd.DataFrame(rows)

    def test_fixed_effects_recover_the_slope(self):
        d = self.make(-0.3)
        m = panelreg.fit(d, "y", ["x", "z"])
        self.assertAlmostEqual(m.loc["x", "coef"], -0.3, delta=0.02)
        self.assertAlmostEqual(m.loc["z", "coef"], 0.1, delta=0.02)
        self.assertGreater(m.loc["x", "se"], 0)
        self.assertEqual(m.attrs["clusters"], 20)

    def test_two_way_matches_one_way_without_year_shocks(self):
        d = self.make(-0.3, seed=1)
        a = panelreg.fit(d, "y", ["x"]).loc["x", "coef"]
        b = panelreg.fit(d, "y", ["x"], fe=("country", "year")).loc["x", "coef"]
        self.assertAlmostEqual(a, b, delta=0.02)

    def test_wild_bootstrap_rejects_a_real_effect_and_not_a_null(self):
        strong = panelreg.wild_cluster_p(self.make(-0.3, seed=2), "y", ["x", "z"], "x", draws=199)
        null = panelreg.wild_cluster_p(self.make(0.0, seed=3), "y", ["x", "z"], "x", draws=199)
        self.assertLess(strong, 0.05)
        self.assertGreater(null, 0.05)


class Readers(unittest.TestCase):
    def test_jsonstat_flatten(self):
        cube = {
            "id": ["geo", "time"],
            "size": [2, 2],
            "dimension": {"geo": {"category": {"index": {"EA": 0, "DE": 1}}}, "time": {"category": {"index": {"2015": 0, "2020": 1}}}},
            "value": {"1": 2.0, "2": 3.0},
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            path.write_text(json.dumps(cube), encoding="utf-8")
            t = panel.read_jsonstat(path).set_index(["geo", "time"])
        self.assertEqual(t.loc[("EA", "2020"), "value"], 2.0)
        self.assertEqual(t.loc[("DE", "2015"), "value"], 3.0)
        self.assertEqual(len(t), 2)


if __name__ == "__main__":
    unittest.main()
