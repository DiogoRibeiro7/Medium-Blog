"""Unit tests for methods.py and panel.py on constructed data (no downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import methods as M  # noqa: E402
import panel  # noqa: E402


def toy_entries() -> pd.DataFrame:
    """Two categories. In A the pioneer loses the lead to a follower; in B the pioneer still leads."""
    rows = [
        # entry_id, category_id, role, entry, leader, lost, exit, observed, money, assets
        ("a0", "A", "pioneer", 1990, 1990, 1995, 1998, 1998, None, 0),
        ("a1", "A", "follower", 1992, 1995, None, None, 2020, 1, 1),
        ("a2", "A", "follower", 1996, None, None, 2001, 2001, 0, 0),
        ("b0", "B", "pioneer", 2000, 2000, None, None, 2020, None, 1),
        ("b1", "B", "follower", 2005, None, None, None, 2020, 1, 1),
    ]
    df = pd.DataFrame(
        rows,
        columns=["entry_id", "category_id", "role", "entry_year", "leader_year", "lost_lead_year", "exit_year", "observed_until", "money", "assets"],
    )
    for c in ("entry_year", "leader_year", "lost_lead_year", "exit_year", "observed_until", "money", "assets"):
        df[c] = df[c].astype("Int64")
    df["category"] = df["category_id"]
    df["domain"] = "tech"
    df["firm"] = df["entry_id"]
    df["entrant"] = df["entry_id"]
    df["money_basis"] = "cited"
    df["incumbent_firm"] = ""
    df["contested"] = pd.array([0] * len(df), dtype="Int64")
    return df


class TestKaplanMeier(unittest.TestCase):
    def test_no_censoring_is_the_empirical_survival(self):
        km = M.kaplan_meier(np.array([1, 2, 3, 4]), np.array([True] * 4))
        self.assertEqual(list(km["survival"]), [0.75, 0.5, 0.25, 0.0])
        self.assertEqual(M.km_median(km), 2.0)

    def test_censoring_by_hand(self):
        # times 1, 2+, 3, 4+, 5: S(1) = 4/5, S(3) = 4/5 * 2/3, S(5) = 0.
        km = M.kaplan_meier(np.array([1, 2, 3, 4, 5]), np.array([True, False, True, False, True]))
        self.assertAlmostEqual(M.km_survival_at(km, 3), 0.8 * 2 / 3)
        self.assertEqual(M.km_survival_at(km, 0.5), 1.0)
        self.assertEqual(M.km_median(km), 5.0)

    def test_greenwood_variance(self):
        km = M.kaplan_meier(np.array([1, 2, 3, 4]), np.array([True] * 4))
        # After two events in four: var = S^2 * (1/(4*3) + 1/(3*2)) = 0.25 * 0.25.
        self.assertAlmostEqual(km["se"].iloc[1], 0.5 * np.sqrt(1 / 12 + 1 / 6))


class TestLogrank(unittest.TestCase):
    def test_hand_worked_case(self):
        r = M.logrank(np.array([1, 2, 3, 4]), np.array([True] * 4), np.array([True, True, False, False]))
        self.assertAlmostEqual(r["observed_1"], 2.0)
        self.assertAlmostEqual(r["expected_1"], 0.5 + 1 / 3)
        var = 0.25 + (1 / 3) * (2 / 3)
        self.assertAlmostEqual(r["chi2"], (2 - 5 / 6) ** 2 / var)
        self.assertAlmostEqual(r["p"], M.chi2_1_sf(r["chi2"]))

    def test_chi2_tail(self):
        self.assertAlmostEqual(M.chi2_1_sf(3.841458820694124), 0.05, places=9)


class TestAalenJohansen(unittest.TestCase):
    def test_without_censoring_equals_shares(self):
        t = np.array([1, 2, 2, 3, 5])
        c = np.array([1, 2, 1, 1, 2])
        aj = M.aalen_johansen(t, c)
        self.assertAlmostEqual(M.cif_at(aj, 2), 2 / 5)
        self.assertAlmostEqual(M.cif_at(aj, 2, "cif_2"), 1 / 5)
        self.assertAlmostEqual(M.cif_at(aj, 10), 3 / 5)
        self.assertAlmostEqual(M.cif_at(aj, 10, "cif_2"), 2 / 5)
        self.assertEqual(M.cif_at(aj, 0.5), 0.0)

    def test_parts_add_to_one(self):
        t = np.array([0, 1, 2, 3, 4, 6, 7])
        c = np.array([1, 0, 2, 1, 0, 1, 0])
        aj = M.aalen_johansen(t, c)
        total = aj["cif_1"] + aj["cif_2"] + aj["event_free"]
        np.testing.assert_allclose(total.to_numpy(), 1.0)
        km = M.kaplan_meier(t, c > 0)
        np.testing.assert_allclose(aj["event_free"].to_numpy(), km["survival"].to_numpy())

    def test_censoring_by_hand(self):
        # times 1 (cause 1), 2 (censored), 3 (cause 2), 4 (cause 1): CIF1(4) = 1/4 + (3/4)(1/2)(1/1).
        aj = M.aalen_johansen(np.array([1, 2, 3, 4]), np.array([1, 0, 2, 1]))
        self.assertAlmostEqual(M.cif_at(aj, 4), 0.25 + 0.75 * 0.5)
        self.assertAlmostEqual(M.cif_at(aj, 4, "cif_2"), 0.75 * 0.5)

    def test_rejects_bad_causes(self):
        with self.assertRaises(ValueError):
            M.aalen_johansen(np.array([1, 2]), np.array([1, 3]))


class TestTables(unittest.TestCase):
    def test_fisher_known_values(self):
        self.assertAlmostEqual(M.fisher_exact(3, 1, 1, 3), 0.4857142857142857)
        self.assertAlmostEqual(M.fisher_exact(1, 9, 11, 3), 0.0027594561852200836)
        self.assertAlmostEqual(M.fisher_exact(5, 5, 5, 5), 1.0)

    def test_mantel_haenszel(self):
        self.assertAlmostEqual(M.mantel_haenszel_or([(2, 1, 1, 2)]), 4.0)
        # Two identical strata give the same common odds ratio.
        self.assertAlmostEqual(M.mantel_haenszel_or([(2, 1, 1, 2), (2, 1, 1, 2)]), 4.0)

    def test_percentile_interval_ignores_nan(self):
        lo, hi, n = M.percentile_interval(np.array([np.nan, 1.0, 2.0, 3.0]), level=0.5)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(lo, 1.5)
        self.assertAlmostEqual(hi, 2.5)

    def test_cluster_bootstrap_draws_whole_clusters(self):
        df = pd.DataFrame({"g": ["a", "a", "b"], "x": [1.0, 1.0, 5.0]})
        vals = M.bootstrap_clusters(df, "g", lambda s: float(len(s)), 200, np.random.default_rng(1))
        self.assertTrue(set(np.unique(vals)) <= {2.0, 3.0, 4.0})


class TestPanel(unittest.TestCase):
    def test_follower_outcomes(self):
        f = panel.follower_outcomes(toy_entries()).set_index("entry_id")
        self.assertEqual((f.loc["a1", "cause"], f.loc["a1", "time"]), (1, 3.0))
        self.assertEqual((f.loc["a2", "cause"], f.loc["a2", "time"]), (2, 5.0))
        self.assertEqual((f.loc["b1", "cause"], f.loc["b1", "time"]), (0, 15.0))
        self.assertTrue(f.loc["a1", "against_pioneer"])
        self.assertFalse(f.loc["a2", "against_pioneer"])
        self.assertTrue(f.loc["b1", "against_pioneer"])
        self.assertEqual(f.loc["a2", "years_after_pioneer"], 6)

    def test_pioneer_tenures(self):
        p = panel.pioneer_tenures(toy_entries()).set_index("entry_id")
        self.assertEqual((bool(p.loc["a0", "lost"]), p.loc["a0", "tenure"]), (True, 5.0))
        self.assertEqual((bool(p.loc["b0", "lost"]), p.loc["b0", "tenure"]), (False, 20.0))

    def test_displacements(self):
        d = panel.displacements(toy_entries())
        self.assertEqual(list(d["displacer"]), ["a1"])
        self.assertEqual(int(d["leader_year"].iloc[0]), 1995)

    def test_list_year(self):
        self.assertEqual(panel.list_year_for(1975), 1976)
        self.assertEqual(panel.list_year_for(2019), 2019)
        self.assertEqual(panel.list_year_for(1940), 1955)


if __name__ == "__main__":
    unittest.main()
