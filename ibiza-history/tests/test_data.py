"""Checks on the pinned tables (run fetch.py first): shapes, units and the sources' own arithmetic.

python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))

from analysis import TYPES, spain_hicp  # noqa: E402


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


class TestPopulation(unittest.TestCase):
    def setUp(self) -> None:
        self.share = read("ibiza_town_share_1900_1978").set_index("year")
        self.pop = read("island_population")

    def test_implied_1978_matches_the_guide_estimate(self) -> None:
        implied = self.share.ibiza_town_population[1978] / (self.share.share_of_island_pct[1978] / 100)
        estimate = self.pop.loc[self.pop.series_type == "estimate", "population"].iloc[0]
        self.assertLess(abs(implied - estimate) / estimate, 0.002)

    def test_shares_are_percentages(self) -> None:
        self.assertTrue(self.share.share_of_island_pct.between(0, 100).all())

    def test_every_point_has_a_known_series_type(self) -> None:
        self.assertEqual(set(self.pop.series_type), {"estimate", "census_de_derecho", "padron", "ine_annual_census"})

    def test_ine_series_rises_every_year(self) -> None:
        ine = self.pop.loc[self.pop.series_type == "ine_annual_census"].sort_values("year").population
        self.assertTrue(ine.is_monotonic_increasing)


class TestLodgings(unittest.TestCase):
    def setUp(self) -> None:
        self.lt = read("lodging_structure_1960_2000")

    def test_types_add_up_to_the_printed_total(self) -> None:
        lodg = self.lt.pivot(index="year", columns="lodging_type", values="lodgings").fillna(0)
        self.assertTrue((lodg[TYPES].sum(axis=1) == lodg["total"]).all())

    def test_implied_beds_reproduce_the_printed_average(self) -> None:
        lt = self.lt.assign(beds=self.lt.lodgings * self.lt.average_beds)
        parts = lt.loc[lt.lodging_type != "total"].groupby("year")[["beds", "lodgings"]].sum()
        printed = lt.loc[lt.lodging_type == "total"].set_index("year").average_beds
        diff = (parts.beds / parts.lodgings - printed).abs()
        self.assertTrue((diff < 1.0).all(), diff.to_dict())

    def test_no_apartments_before_1970(self) -> None:
        apt = self.lt.loc[self.lt.lodging_type == "apartments", "year"]
        self.assertEqual(int(apt.min()), 1970)


class TestConcentration(unittest.TestCase):
    def setUp(self) -> None:
        self.top = read("hotel_top5_companies_1970_2000")
        self.ix = read("hotel_concentration_indices_1970_2000").set_index("year")

    def test_fiesta_is_first_every_year(self) -> None:
        first = self.top.loc[self.top["rank"] == 1, "company"]
        self.assertTrue((first == "Fiesta").all())

    def test_c5_matches_the_sum_within_rounding(self) -> None:
        s = self.top.groupby("year").share_pct.sum()
        self.assertTrue(((s - self.ix.c5_printed_pct).abs() <= 1).all())

    def test_shares_are_of_hotel_beds_not_all_lodgings(self) -> None:
        ssq = self.top.assign(q=(self.top.share_pct / 100) ** 2).groupby("year").q.sum()
        self.assertTrue((ssq > self.ix.hhi_all_lodgings).all())
        self.assertTrue((ssq <= self.ix.hhi_hotels).all())

    def test_equivalent_firms_are_the_inverse_of_the_index(self) -> None:
        self.assertTrue(((1 / self.ix.hhi_hotels).round() == self.ix.equivalent_firms_hotels).all())
        self.assertTrue(((1 / self.ix.hhi_all_lodgings).round() - self.ix.equivalent_firms_all).abs().le(1).all())


class TestAirport(unittest.TestCase):
    def test_years_and_units(self) -> None:
        a = read("airport_passengers_2000_2025")
        self.assertEqual(list(a.year), list(range(2000, 2026)))
        self.assertTrue((a.passengers > 50 * a.aircraft_movements).all())
        self.assertEqual(int(a.loc[a.passengers.idxmin(), "year"]), 2020)


class TestAirportMonthly(unittest.TestCase):
    def test_months_add_up_to_the_printed_cumulative_totals(self) -> None:
        m = read("airport_monthly_2025")
        self.assertEqual(int(m.months.sum()), 12)
        self.assertEqual(int(m.passengers.iloc[:5].sum()), 7_809_112)
        self.assertEqual(int(m.passengers.iloc[:7].sum()), 8_902_282)
        annual = read("airport_passengers_2000_2025").set_index("year").passengers[2025]
        self.assertEqual(int(m.passengers.sum()), int(annual))


class TestTickets(unittest.TestCase):
    def setUp(self) -> None:
        self.c = read("club_ticketing_ims").set_index("year")

    def test_years(self) -> None:
        self.assertEqual(list(self.c.index), [2019, 2022, 2023, 2024, 2025])

    def test_reported_growth_rates(self) -> None:
        rev = self.c.ticket_revenue_eur_m
        self.assertAlmostEqual(100 * (rev[2023] / rev[2022] - 1), 14, delta=0.5)
        self.assertAlmostEqual(100 * (rev[2023] / rev[2019] - 1), 76, delta=0.5)
        self.assertAlmostEqual(100 * (rev[2024] / rev[2023] - 1), 6, delta=0.5)

    def test_hicp_covers_the_ticket_years(self) -> None:
        h = spain_hicp()
        self.assertEqual(h[2015], 100.0)
        self.assertTrue(set(self.c.index) <= set(h.index))


class TestTourismAndTimeline(unittest.TestCase):
    def test_spending_per_tourist_matches_the_source(self) -> None:
        tp = read("tourism_pressure_indicators").set_index(["year", "indicator"])["value"]
        self.assertAlmostEqual(tp[(2024, "tourist_spending")] * 1e6 / tp[(2024, "tourists")], 1204.3, delta=0.5)
        self.assertAlmostEqual(tp[(2024, "overnight_stays")] / tp[(2024, "tourists")], tp[(2024, "average_stay")], delta=0.05)

    def test_timeline_is_dated_and_sourced(self) -> None:
        tl = read("timeline")
        self.assertTrue(tl.year.between(1960, 2026).all())
        self.assertTrue(tl.source_url.str.startswith("https://").all())
        self.assertTrue(tl.year.is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
