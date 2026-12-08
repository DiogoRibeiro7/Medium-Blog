"""Checks of the estimators and readers on synthetic data (no download needed)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data as D  # noqa: E402
import methods as M  # noqa: E402

YEARS = list(range(1990, 2011))
PRE, POST = YEARS[:15], YEARS[15:]


def panel(effect: float = -0.3, seed: int = 0, units: int = 12) -> tuple[pd.Series, pd.DataFrame]:
    """Treated unit built as an exact convex combination of three donors plus a level shift, then an effect."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(len(YEARS), 2)).cumsum(axis=0) * 0.05
    loads = rng.normal(size=(units, 2))
    donors = pd.DataFrame(factors @ loads.T + rng.normal(size=units), index=YEARS, columns=[f"u{i}" for i in range(units)])
    w = np.zeros(units)
    w[[1, 4, 7]] = [0.5, 0.3, 0.2]
    y1 = donors @ w + 0.7
    y1[POST] += effect
    return y1, donors


class SimplexTest(unittest.TestCase):
    def test_recovers_convex_weights(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(30, 6))
        w = np.array([0.0, 0.6, 0.0, 0.4, 0.0, 0.0])
        got, _ = M.simplex_ls(a, a @ w)
        np.testing.assert_allclose(got, w, atol=1e-6)

    def test_intercept_is_profiled_out(self):
        rng = np.random.default_rng(2)
        a = rng.normal(size=(25, 5))
        w = np.array([0.2, 0.0, 0.8, 0.0, 0.0])
        got, c = M.simplex_ls(a, a @ w + 3.0, intercept=True)
        np.testing.assert_allclose(got, w, atol=1e-6)
        self.assertAlmostEqual(c, 3.0, places=6)

    def test_weights_on_simplex(self):
        rng = np.random.default_rng(3)
        got, _ = M.simplex_ls(rng.normal(size=(10, 8)), rng.normal(size=10), ridge=0.5)
        self.assertTrue((got >= 0).all())
        self.assertAlmostEqual(got.sum(), 1.0, places=12)


class EstimatorTest(unittest.TestCase):
    def test_synthetic_control_recovers_effect(self):
        y1, donors = panel(-0.3)
        f = M.synth(y1, donors, PRE, POST)
        self.assertAlmostEqual(f.effect, -0.3, places=5)
        self.assertLess(f.rmspe(PRE), 1e-5)

    def test_did_recovers_effect_under_parallel_trends(self):
        rng = np.random.default_rng(4)
        trend = rng.normal(size=len(YEARS)).cumsum()
        donors = pd.DataFrame({f"u{i}": trend + i for i in range(6)}, index=YEARS)
        y1 = pd.Series(trend + 10.0, index=YEARS)
        y1[POST] -= 0.25
        self.assertAlmostEqual(M.did(y1, donors, PRE, POST).effect, -0.25, places=10)

    def test_sdid_recovers_effect_with_unit_and_year_effects(self):
        rng = np.random.default_rng(5)
        trend = rng.normal(size=len(YEARS)).cumsum()
        donors = pd.DataFrame({f"u{i}": trend + rng.normal() for i in range(8)}, index=YEARS)
        y1 = pd.Series(trend + 2.0, index=YEARS)
        y1[POST] += 0.4
        f = M.sdid(y1, donors, PRE, POST)
        self.assertAlmostEqual(f.effect, 0.4, places=6)
        self.assertAlmostEqual(f.time_weights.sum(), 1.0, places=10)

    def test_treated_unit_with_large_effect_ranks_first(self):
        y1, donors = panel(-1.0, seed=6)
        p = pd.concat([y1.rename("T"), donors], axis=1)
        t = M.placebos(p, "T", PRE, POST, "SC")
        self.assertEqual(M.placebo_p(t, "T", "effect", absolute=True), 1 / len(t))


class RegressionTest(unittest.TestCase):
    def test_twfe_recovers_coefficient(self):
        rng = np.random.default_rng(7)
        rows = []
        for u in range(20):
            a = rng.normal()
            for y in YEARS:
                d = float(u < 5 and y >= 2005)
                rows.append({"unit": u, "year": y, "d": d, "y": a + 0.1 * (y - 1990) - 0.5 * d + rng.normal(scale=0.01)})
        r = M.twfe(pd.DataFrame(rows), "y", ["d"])
        self.assertAlmostEqual(r.coef["d"], -0.5, places=2)
        self.assertEqual(r.clusters, 20)

    def test_event_dummies_bin_the_ends(self):
        df = pd.DataFrame(
            {"unit": ["a"] * 5 + ["b"] * 5, "year": list(range(2000, 2005)) * 2, "treated": [True] * 5 + [False] * 5}
        )
        d, names = M.event_dummies(df, 2002, "treated", -1, 1)
        self.assertEqual(names, ["e+0", "e+1"])
        self.assertEqual(d.loc[d["unit"].eq("a"), "e+1"].tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(d.loc[d["unit"].eq("b"), "e+0"].sum(), 0)


class ReaderTest(unittest.TestCase):
    def test_jsonstat_flattens_row_major(self):
        doc = {
            "id": ["geo", "time"],
            "size": [2, 3],
            "dimension": {
                "geo": {"category": {"index": {"AT": 0, "BE": 1}}},
                "time": {"category": {"index": {"2000": 0, "2001": 1, "2002": 2}}},
            },
            "value": {"0": 1.0, "2": 3.0, "4": 5.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text(json.dumps(doc))
            df = D.jsonstat(path)
        self.assertEqual(df.values.tolist(), [["AT", "2000", 1.0], ["AT", "2002", 3.0], ["BE", "2001", 5.0]])

    def test_total_sales_column_follows_merged_headers(self):
        sector = pd.Series([None, None, "RESIDENTIAL", None, "TOTAL", None])
        measure = pd.Series([None, None, "Revenues", "Sales", "Revenues", "Sales"])
        self.assertEqual(D.total_sales_column(sector, measure), 5)


class FormatTest(unittest.TestCase):
    def test_sig_and_pct(self):
        self.assertEqual(M.sig(-0.123456), "-0.123")
        self.assertEqual(M.sig(1234.5), "1230")
        self.assertAlmostEqual(M.pct(np.log(0.7)), -30.0)


if __name__ == "__main__":
    unittest.main()
