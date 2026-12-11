"""Unit tests for methods.py on constructed data (no downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import methods as M  # noqa: E402
import panel  # noqa: E402


def toy_panel() -> pd.DataFrame:
    """Lab A sets two records; lab B follows the first at a quarter of the price; lab A halves its own price."""
    rows = [
        ("A1", "A", "2023-01-01", 40.0, 60.0),
        ("B1", "B", "2023-04-01", 10.0, 55.0),  # below the record: no follower
        ("A2", "A", "2023-07-01", 20.0, 75.0),  # second record
        ("B2", "B", "2023-10-01", 10.0, 61.0),  # matches record 1 at a quarter of its price
        ("A3", "A", "2024-01-01", 10.0, 76.0),  # matches record 2 at half price; new record 3
    ]
    p = pd.DataFrame(rows, columns=["model", "organization", "date", "price", "BENCH"])
    p["date"] = pd.to_datetime(p["date"])
    return p


class TestRecords(unittest.TestCase):
    def test_records_are_the_running_maximum(self):
        r = M.records(toy_panel(), "BENCH")
        self.assertEqual(list(r["model"]), ["A1", "A2", "A3"])
        self.assertEqual(list(r["score"]), [60.0, 75.0, 76.0])

    def test_follower_times_and_censoring(self):
        p = toy_panel()
        end = pd.Timestamp("2024-07-01")
        ft = M.follower_table(p, "BENCH", end).set_index("model")
        # Record 1 (A1): B2 matches it nine months later, at a quarter of the price.
        self.assertTrue(ft.loc["A1", "rival_parity_observed"])
        self.assertEqual(ft.loc["A1", "rival_parity_model"], "B2")
        self.assertAlmostEqual(ft.loc["A1", "rival_parity_months"], M.months_between(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-10-01")))
        self.assertEqual(ft.loc["A1", "half_price_model"], "A2")  # A2 at 20 is half of 40, and it is earlier
        self.assertEqual(ft.loc["A1", "half_price_other_org_model"], "B2")
        # Record 2 (A2): no rival ever reaches 75, so it is censored at the end of the panel.
        self.assertFalse(ft.loc["A2", "rival_parity_observed"])
        self.assertAlmostEqual(ft.loc["A2", "rival_parity_months"], M.months_between(pd.Timestamp("2023-07-01"), end))
        self.assertEqual(ft.loc["A2", "half_price_same_org_model"], "A3")

    def test_tolerance_admits_near_misses(self):
        ft = M.follower_table(toy_panel(), "BENCH", pd.Timestamp("2024-07-01"), delta=6.0).set_index("model")
        self.assertEqual(ft.loc["A1", "rival_parity_model"], "B1")  # 55 >= 60 - 6


class TestCalendarTime(unittest.TestCase):
    def test_followup_and_fixed_horizon(self):
        end = pd.Timestamp("2024-07-01")
        ft = M.follower_table(toy_panel(), "BENCH", end).set_index("model")
        self.assertAlmostEqual(ft.loc["A1", "followup_months"], M.months_between(pd.Timestamp("2023-01-01"), end))
        # Twelve months of potential follow-up: A1 (18 months) and A2 (12 months) qualify, A3 (182 days) does not.
        # A1 is matched by a rival after 9 months; A2 never is.
        self.assertEqual(M.followed_within(ft.reset_index(), "rival_parity", 12), (2, 1))
        # Five months: all three qualify; A1's rival arrives after nine months, so none is matched within five.
        self.assertEqual(M.followed_within(ft.reset_index(), "rival_parity", 5), (3, 0))

    def test_at_risk_counts_events_and_censorings(self):
        t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(M.at_risk(t, 0), 5)
        self.assertEqual(M.at_risk(t, 3), 3)
        self.assertEqual(M.at_risk(t, 5.5), 0)

    def test_records_start_at_the_benchmark_release(self):
        p = toy_panel()
        q = M.from_benchmark_release(p, "BENCH", pd.Timestamp("2023-08-01"))
        # A1, B1 and A2 move to the release date; the best of them (A2, 75) is the first observable record.
        r = M.records(q, "BENCH")
        self.assertEqual(list(r["model"]), ["A2", "A3"])
        self.assertEqual(r["date"].iloc[0], pd.Timestamp("2023-08-01"))
        self.assertEqual(len(q), len(p))

    def test_release_keeps_the_price_in_effect(self):
        p = pd.concat([toy_panel(), toy_panel().iloc[[0]].assign(price=30.0, date=pd.Timestamp("2023-02-01"))], ignore_index=True)
        q = M.from_benchmark_release(p, "BENCH", pd.Timestamp("2023-03-01"))
        a1 = q[q["model"] == "A1"]
        self.assertEqual(len(a1), 1)
        self.assertEqual(a1["price"].iloc[0], 30.0)


class TestKaplanMeier(unittest.TestCase):
    def test_no_censoring_is_the_empirical_survival(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        km = M.kaplan_meier(t, np.ones(4, dtype=bool))
        np.testing.assert_allclose(km["survival"], [0.75, 0.5, 0.25, 0.0])
        self.assertEqual(M.km_median(km), 2.0)

    def test_censoring_textbook_case(self):
        # Times 1, 2+, 3, 4+, 5: S(1) = 4/5, S(3) = 4/5 * 2/3, S(5) = 0.
        t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        e = np.array([True, False, True, False, True])
        km = M.kaplan_meier(t, e)
        np.testing.assert_allclose(km["survival"], [0.8, 0.8 * 2 / 3, 0.0])
        self.assertAlmostEqual(M.km_survival_at(km, 2.5), 0.8)
        self.assertAlmostEqual(M.km_survival_at(km, 0.5), 1.0)
        self.assertEqual(M.km_median(km), 5.0)  # S(3) = 0.533 is still above one half

    def test_greenwood_variance(self):
        t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        e = np.array([True, False, True, False, True])
        km = M.kaplan_meier(t, e)
        # At t = 3: sum d/(n(n-d)) = 1/(5*4) + 1/(3*2).
        s = 0.8 * 2 / 3
        self.assertAlmostEqual(km["se"].iloc[1], s * np.sqrt(1 / 20 + 1 / 6))


class TestPrices(unittest.TestCase):
    def test_annual_decline_recovers_a_known_rate(self):
        dates = pd.to_datetime(["2023-01-01", "2023-07-02", "2024-01-01", "2024-07-01", "2025-01-01"])
        years = (dates - dates[0]).days / 365.25
        pts = pd.DataFrame({"date": dates, "price": 100 * 10.0 ** (-years)})
        self.assertAlmostEqual(M.annual_decline(pts), 10.0, places=6)

    def test_new_lows_and_price_ratio(self):
        p = toy_panel()
        lows = M.new_lows(p, "BENCH", 60)
        self.assertEqual(list(lows["model"]), ["A1", "A2", "B2"])
        rec = M.records(p, "BENCH").iloc[0]
        end = pd.Timestamp("2024-07-01")
        self.assertAlmostEqual(M.price_ratio_after(p, "BENCH", rec, 6, end), 0.5)
        self.assertAlmostEqual(M.price_ratio_after(p, "BENCH", rec, 9.5, end), 0.25)
        self.assertTrue(np.isnan(M.price_ratio_after(p, "BENCH", rec, 30, end)))

    def test_trend_and_compute_arithmetic(self):
        self.assertAlmostEqual(M.trend_discount(13.0, 365.25), 12 / 13)
        g = M.compute_gap(1.0, 5.0, 3.0)
        self.assertAlmostEqual(g["ratio"], 15.0)
        self.assertAlmostEqual(g["follower"], 1 / 3)

    def test_bootstrap_keeps_every_row_of_a_drawn_model(self):
        p = pd.concat([toy_panel(), toy_panel().iloc[[0]].assign(price=30.0, date=pd.Timestamp("2023-02-01"))], ignore_index=True)
        q = M.resample_models(p, np.random.default_rng(0))
        for m, g in q.groupby("model"):
            k = (p["model"] == m).sum()
            self.assertEqual(len(g) % k, 0)


class TestPanel(unittest.TestCase):
    def test_organizations(self):
        self.assertEqual(panel.organization("Gemini-1.5-Flash-2024-05"), "Google")
        self.assertEqual(panel.organization("o3-mini"), "OpenAI")
        self.assertEqual(panel.organization("Command R+"), "Cohere")
        with self.assertRaises(ValueError):
            panel.organization("Unknown model")

    def test_open_weight(self):
        self.assertTrue(panel.open_weight("DeepSeek-R1"))
        self.assertTrue(panel.open_weight("Mistral Small 3"))
        self.assertFalse(panel.open_weight("Mistral-Large-2024-02"))
        self.assertFalse(panel.open_weight("Claude-3-Opus"))


if __name__ == "__main__":
    unittest.main()
