"""Checks on the pinned tables (run python fetch.py first)."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


class TestTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.forbes = pd.read_csv(DATA / "forbes_top10_djs_2012_2019.csv")
        cls.djmag = pd.read_csv(DATA / "djmag_number_one_1997_2026.csv")
        cls.founders = pd.read_csv(DATA / "founding_figures.csv")
        cls.cities = pd.read_csv(DATA / "city_population.csv")

    def test_ten_places_per_forbes_year(self) -> None:
        counts = self.forbes.groupby("list_year").size()
        self.assertEqual(list(counts.index), list(range(2012, 2020)))
        self.assertTrue((counts == 10).all())

    def test_forbes_totals_match_published(self) -> None:
        tot = self.forbes.groupby("list_year").earnings_usd_million.sum()
        self.assertAlmostEqual(tot[2016], 270.5, places=6)
        self.assertLessEqual(abs(tot[2014] - 268.0), 0.5)

    def test_forbes_rows_are_ordered(self) -> None:
        for _, g in self.forbes.groupby("list_year"):
            self.assertTrue(g.earnings_usd_million.is_monotonic_decreasing)

    def test_one_number_one_per_poll(self) -> None:
        self.assertEqual(list(self.djmag.poll_year), list(range(1997, 2027)))

    def test_founders_absent_from_both_lists(self) -> None:
        names = set(self.founders.name)
        self.assertFalse(names & set(self.forbes.act))
        self.assertFalse(names & set(self.djmag.number_one))

    def test_population_peaks_in_1950(self) -> None:
        for _, g in self.cities.groupby("city"):
            self.assertEqual(int(g.loc[g.population.idxmax(), "census_year"]), 1950)


if __name__ == "__main__":
    unittest.main()
