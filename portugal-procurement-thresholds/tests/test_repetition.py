"""The article 113(2) cap check and the market benchmark for repetition, on hand-built cases."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repetition  # noqa: E402

LIMITS = {"goods_services": 20_000.0, "works": 30_000.0}


def frame(rows):
    df = pd.DataFrame(rows, columns=["buyer", "supplier", "family", "cpv", "signed", "price", "value_direct"])
    df["signed"] = pd.to_datetime(df["signed"])
    return df


class Cap(unittest.TestCase):
    def test_cumulative_window_is_current_and_two_previous_years(self):
        df = frame(
            [
                ("B", "S", "goods_services", "30200000", "2019-03-01", 12_000, True),
                ("B", "S", "goods_services", "30210000", "2021-05-01", 9_000, True),
                ("B", "S", "goods_services", "30230000", "2021-09-01", 5_000, True),  # prior 21,000: over
                ("B", "S", "goods_services", "30230000", "2022-02-01", 5_000, True),  # 2019 drops out: prior 14,000
            ]
        )
        out = repetition.cap_flags(df, limit_of=LIMITS)
        np.testing.assert_allclose(out["prior"], [0, 12_000, 21_000, 14_000])
        self.assertEqual(out["over_cap"].tolist(), [False, False, True, False])

    def test_other_types_buyers_and_non_value_awards_do_not_count(self):
        df = frame(
            [
                ("B", "S", "goods_services", "30200000", "2021-01-10", 19_000, True),
                ("B", "S", "goods_services", "45200000", "2021-02-10", 19_000, True),  # other CPV group
                ("C", "S", "goods_services", "30200000", "2021-03-10", 19_000, True),  # other buyer
                ("B", "S", "goods_services", "30200000", "2021-04-10", 19_000, False),  # not value-based
                ("B", "S", "goods_services", "30200000", "2021-05-10", 1_000, True),
            ]
        )
        out = repetition.cap_flags(df, limit_of=LIMITS).set_index("signed")
        self.assertEqual(out.loc["2021-05-10", "prior"], 19_000)
        self.assertFalse(out.loc["2021-05-10", "over_cap"])

    def test_same_day_contracts_are_not_previous(self):
        df = frame(
            [
                ("B", "S", "works", "45000000", "2022-06-01", 25_000, True),
                ("B", "S", "works", "45000000", "2022-06-01", 25_000, True),
            ]
        )
        out = repetition.cap_flags(df, limit_of=LIMITS)
        self.assertEqual(out["over_cap"].sum(), 0)
        splits = repetition.same_day_splits(df, limit_of=LIMITS)
        self.assertEqual(len(splits), 1)
        self.assertEqual(splits.iloc[0]["total"], 50_000)


class Market(unittest.TestCase):
    def test_expected_uses_other_buyers_shares(self):
        rows = [
            # Buyer A uses S1 twice. Other buyers in the market: S1 has 1 of 4 contracts.
            ("A", "S1", "m", "2023-01-01"),
            ("A", "S1", "m", "2023-02-01"),
            ("X", "S1", "m", "2023-01-05"),
            ("X", "S2", "m", "2023-01-06"),
            ("Y", "S3", "m", "2023-01-07"),
            ("Y", "S2", "m", "2023-01-08"),
        ]
        df = pd.DataFrame(rows, columns=["buyer", "supplier", "market", "signed"])
        df["signed"] = pd.to_datetime(df["signed"])
        out = repetition.repetition_vs_market(df)
        a = out[out["buyer"] == "A"].sort_values("signed")
        self.assertFalse(a.iloc[0]["has_history"])
        self.assertEqual(a.iloc[1]["repeat"], 1.0)
        self.assertAlmostEqual(a.iloc[1]["expected"], 0.25)

    def test_lookback_drops_old_contracts(self):
        rows = [("A", "S1", "m", "2021-01-01"), ("A", "S2", "m", "2022-06-01"), ("X", "S1", "m", "2022-01-01")]
        df = pd.DataFrame(rows, columns=["buyer", "supplier", "market", "signed"])
        df["signed"] = pd.to_datetime(df["signed"])
        out = repetition.repetition_vs_market(df, lookback_days=365)
        self.assertFalse(out["has_history"].any())


if __name__ == "__main__":
    unittest.main()
