"""Checks on the pinned files (run fetch.py first): the AIDS table's own arithmetic, the eviction notices, the
venue codes and sources, the Burning Man series and the price indexes.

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

from analysis import CAUSES, annual  # noqa: E402


class TestAids(unittest.TestCase):
    def setUp(self) -> None:
        self.a = pd.read_csv(DATA / "sf_aids_by_year_1980_2025.csv")

    def test_years(self) -> None:
        self.assertEqual(list(self.a.year), list(range(1980, 2026)))

    def test_printed_totals(self) -> None:
        self.assertEqual(self.a.aids_diagnoses.sum(), 30645)
        self.assertEqual(self.a.aids_deaths.sum(), 22419)

    def test_stock_and_flow(self) -> None:
        living = self.a.aids_diagnoses.cumsum() - self.a.aids_deaths.cumsum()
        self.assertTrue((living == self.a.persons_living_with_aids).all())

    def test_peak(self) -> None:
        s = self.a.set_index("year").aids_deaths
        self.assertEqual(int(s.idxmax()), 1992)
        self.assertEqual(int(s.max()), 1639)


class TestEllis(unittest.TestCase):
    def setUp(self) -> None:
        self.e = pd.read_csv(DATA / "sf_eviction_notices_1997_2026.csv")

    def test_years_are_consecutive(self) -> None:
        self.assertEqual(list(self.e.end_year), list(range(1998, 2027)))
        self.assertTrue((self.e.end_year - self.e.start_year == 1).all())

    def test_missing_years(self) -> None:
        missing = self.e[self.e.ellis_notices.isna()]
        self.assertEqual(list(missing.rent_board_year), ["2017-18", "2018-19"])
        self.assertTrue((missing.source_kind == "missing").all())

    def test_bla_exhibit_totals(self) -> None:
        bla = self.e.dropna(subset=["total_notices"])
        self.assertEqual(len(bla), 16)
        self.assertEqual(int(bla.ellis_notices.sum()), 2893)
        self.assertEqual(int(bla.owner_move_in_notices.sum()), 7926)
        self.assertEqual(int(bla.no_fault_notices.sum()), 13027)
        self.assertEqual(int(bla.total_notices.sum()), 28571)
        self.assertTrue((bla.ellis_notices <= bla.no_fault_notices).all())
        self.assertTrue((bla.no_fault_notices <= bla.total_notices).all())

    def test_every_row_has_a_source(self) -> None:
        self.assertTrue(self.e.source_url.str.startswith("https://").all())


class TestVenuesAndEvents(unittest.TestCase):
    def setUp(self) -> None:
        self.v = pd.read_csv(DATA / "venues.csv", dtype={"closed": "Int64", "last_documented": "Int64"})
        self.ev = pd.read_csv(DATA / "events.csv")

    def test_codes(self) -> None:
        self.assertEqual(len(self.v), 12)
        kinds = ["bar_club", "after_hours", "dj_club", "concert_hall", "party", "outdoor_party"]
        self.assertTrue(self.v.kind.isin(kinds).all())
        self.assertTrue(self.v.cause_primary.isin([*CAUSES, "running"]).all())
        self.assertTrue(self.v.cause_secondary.fillna("").isin(["", *CAUSES]).all())
        running = self.v.status == "running"
        self.assertTrue((self.v.cause_primary[running] == "running").all())
        self.assertTrue(self.v.closed[running].isna().all())

    def test_years_are_ordered(self) -> None:
        closed = self.v.dropna(subset=["closed"])
        self.assertTrue((closed.closed >= closed.opened).all())

    def test_sources(self) -> None:
        self.assertTrue(self.v.source_url.str.startswith("https://").all())
        self.assertTrue(self.ev.source_url.str.startswith("https://").all())

    def test_events_are_in_order(self) -> None:
        self.assertTrue(self.ev.year.is_monotonic_increasing)
        dated = self.ev.dropna(subset=["date"])
        self.assertTrue((dated.date.str[:4].astype(int) == dated.year).all())


class TestBurningManAndRents(unittest.TestCase):
    def test_burning_man(self) -> None:
        b = pd.read_csv(DATA / "burning_man_population.csv")
        self.assertEqual(list(b.year), list(range(1986, 2026)))
        self.assertTrue((b.population > 0).all())
        self.assertTrue((b[b.year < 1990].location == "Baker Beach").all())
        self.assertEqual(int(b.set_index("year").population[2019]), 78850)

    def test_rent_series(self) -> None:
        sf, us, cpi = annual("CUUSA422SEHA"), annual("CUUR0000SEHA"), annual("CPIAUCNS")
        self.assertEqual((int(sf.index.min()), int(sf.index.max())), (1984, 2025))
        for s in (sf, us, cpi):
            self.assertTrue((s.loc[1984:2025] > 0).all())
        self.assertGreater(sf[2025] / sf[1984], 4)


if __name__ == "__main__":
    unittest.main()
