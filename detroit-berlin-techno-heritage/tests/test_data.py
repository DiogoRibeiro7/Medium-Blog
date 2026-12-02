"""Checks on the pinned tables (run fetch.py first): shapes, units and the study's own arithmetic.

python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


class TestTourism(unittest.TestCase):
    def setUp(self) -> None:
        self.t = read("berlin_tourism_1996_2025")

    def test_years(self) -> None:
        self.assertEqual(list(self.t.year), [1996, 2006, *range(2016, 2026)])

    def test_units(self) -> None:
        self.assertTrue((self.t.overnight_stays > self.t.guests).all())
        self.assertTrue(self.t.foreign_guest_share_pct.between(0, 100).all())


class TestClubStudies(unittest.TestCase):
    def setUp(self) -> None:
        c = read("berlin_club_culture_studies")
        self.s19 = c.loc[c.study == "Club Culture Berlin 2019"].set_index("metric")["value"]
        self.s26 = c.loc[c.study == "Clubkultur Berlin 2026"]
        self.tourism = read("berlin_tourism_1996_2025").set_index("year")

    def test_spending_is_tourists_times_days_times_daily_spend(self) -> None:
        implied = self.s19["club_tourists"] * self.s19["average_stay"] * self.s19["spending_per_day"] / 1000
        self.assertAlmostEqual(implied, self.s19["club_tourist_spending"], delta=0.01)

    def test_share_matches_the_base_and_the_senate_series(self) -> None:
        share = 100 * self.s19["club_tourists"] / self.s19["berlin_tourists_base"]
        self.assertAlmostEqual(share, self.s19["club_tourist_share"], delta=0.5)
        self.assertAlmostEqual(self.s19["berlin_tourists_base"], self.tourism.loc[2017, "guests"] / 1e6, delta=0.01)

    def test_2026_shares_are_percentages_with_their_comparison_year(self) -> None:
        self.assertTrue(self.s26.value.between(0, 100).all())
        self.assertEqual(set(self.s26.reference_year), {2017, 2026})


class TestLoveParade(unittest.TestCase):
    def setUp(self) -> None:
        self.lp = read("love_parade_attendance")

    def test_every_year_once(self) -> None:
        self.assertEqual(list(self.lp.year), list(range(1989, 2011)))

    def test_cancelled_years_have_no_figure(self) -> None:
        cancelled = self.lp.loc[self.lp.attendance_as_listed.isna(), "year"].tolist()
        self.assertEqual(cancelled, [2004, 2005, 2009])

    def test_record_in_berlin(self) -> None:
        berlin = self.lp.loc[self.lp.city == "Berlin"].set_index("year")["attendance_as_listed"]
        self.assertEqual(int(berlin.idxmax()), 1999)
        self.assertEqual(int(berlin[1989]), 150)


class TestMovement(unittest.TestCase):
    def test_ranges(self) -> None:
        m = read("movement_detroit_figures")
        both = m.dropna(subset=["value_high"])
        self.assertTrue((both.value_high >= both.value_low).all())
        self.assertEqual(float(m.loc[m.metric == "economic_activity", "value_low"].iloc[0]), 20.0)


class TestRecognition(unittest.TestCase):
    def setUp(self) -> None:
        self.r = read("recognition_timeline")

    def test_coding(self) -> None:
        self.assertEqual(set(self.r.binding_or_monetary), {"yes", "no"})
        self.assertTrue(set(self.r.place) <= {"Germany", "Berlin", "Detroit"})
        self.assertTrue(self.r.source_url.str.startswith("https://").all())

    def test_year_matches_date(self) -> None:
        self.assertTrue((self.r.date.astype(str).str[:4].astype(int) == self.r.year).all())

    def test_money_rows_carry_an_amount(self) -> None:
        money = self.r.loc[self.r.category == "money"]
        self.assertTrue(money.amount.notna().all())
        self.assertTrue((money.currency == "EUR").all())
        self.assertTrue((money.binding_or_monetary == "yes").all())

    def test_counts_used_in_the_article(self) -> None:
        germany = self.r.loc[self.r.place != "Detroit"]
        detroit = self.r.loc[self.r.place == "Detroit"]
        self.assertEqual((len(germany), int((germany.binding_or_monetary == "yes").sum())), (9, 5))
        self.assertEqual((len(detroit), int((detroit.binding_or_monetary == "yes").sum())), (8, 0))


class TestDetroitPopulation(unittest.TestCase):
    def test_census_years(self) -> None:
        p = read("city_population")
        d = p.loc[p.city == "Detroit"]
        self.assertEqual(list(d.census_year), list(range(1950, 2021, 10)))
        self.assertTrue(d.population.is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
