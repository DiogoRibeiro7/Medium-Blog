"""Checks on the pinned files (run fetch.py first): shapes, codes, dates, the murder table's own arithmetic and the indexes.

python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))

from analysis import CAUSES, annual, venues  # noqa: E402


class TestVenues(unittest.TestCase):
    def setUp(self) -> None:
        self.v = venues()

    def test_shape_and_codes(self) -> None:
        self.assertEqual(len(self.v), 16)
        self.assertTrue(self.v.kind.isin(["megaclub", "dj_club", "party"]).all())
        self.assertTrue(self.v.cause_primary.isin([*CAUSES, "running"]).all())
        self.assertTrue(self.v.cause_secondary.isin(["", *CAUSES]).all())

    def test_every_row_has_a_source(self) -> None:
        self.assertTrue(self.v.source_url.str.startswith("https://").all())

    def test_years_are_ordered(self) -> None:
        closed = self.v.dropna(subset=["closed"])
        self.assertTrue((closed.closed >= closed.opened).all())
        self.assertTrue(self.v.opened.between(1977, 2003).all())

    def test_only_parties_lack_a_closing_year(self) -> None:
        open_rows = self.v[self.v.closed.isna()]
        self.assertTrue((open_rows.kind == "party").all())
        self.assertTrue(open_rows.last_documented.notna().all())

    def test_closed_dates_match_years(self) -> None:
        d = self.v.dropna(subset=["closed_date"])
        self.assertTrue((d.closed_date.str[:4].astype(int) == d.closed).all())


class TestOtherTables(unittest.TestCase):
    def test_events(self) -> None:
        e = pd.read_csv(DATA / "events.csv")
        self.assertEqual(e.shape, (22, 8))
        self.assertTrue(e.year.is_monotonic_increasing)
        d = e.dropna(subset=["date"])
        self.assertTrue((d.date.str[:4].astype(int) == d.year).all())
        self.assertTrue(e.source_url.str.startswith("https://").all())

    def test_figures(self) -> None:
        f = pd.read_csv(DATA / "reported_figures.csv")
        self.assertEqual(f.shape, (17, 8))
        self.assertFalse(f.basis.isna().any())


class TestMurders(unittest.TestCase):
    def setUp(self) -> None:
        self.m = pd.read_csv(DATA / "nypd_murders_1939_2017.csv")

    def test_every_year(self) -> None:
        self.assertEqual(list(self.m.year), list(range(1939, 2018)))

    def test_printed_rates_follow_from_counts(self) -> None:
        # The release truncates the rate to one decimal. 1959 and 1960 are documented exceptions.
        for r in self.m.itertuples():
            if r.year in (1959, 1960):
                continue
            x = r.murders / r.population_basis * 1e5
            self.assertTrue(math.floor(x * 10 + 1e-9) / 10 == r.rate_per_100k or round(x, 1) == r.rate_per_100k, r)

    def test_known_values(self) -> None:
        s = self.m.set_index("year").murders
        self.assertEqual(s[1990], 2245)
        self.assertEqual(int(s.idxmax()), 1990)
        self.assertEqual(s[2001], 649)


class TestRents(unittest.TestCase):
    def test_coverage(self) -> None:
        ny, us, cpi = annual("CUUSA101SEHA"), annual("CUUR0000SEHA"), annual("CPIAUCNS")
        self.assertEqual(list(ny.index), list(range(1984, 2026)))
        self.assertTrue(set(ny.index) <= set(us.index) <= set(cpi.index))

    def test_semiannual_new_york(self) -> None:
        d = pd.read_csv(DATA / "CUUSA101SEHA.csv")
        self.assertEqual(set(d.observation_date.str[5:7]), {"01", "07"})
        # Nominal rent fell in a few half-years (the 2020-2021 pandemic) but more than quadrupled overall.
        self.assertTrue((d.CUUSA101SEHA > 0).all())
        self.assertGreater(d.CUUSA101SEHA.iloc[-1], 4 * d.CUUSA101SEHA.iloc[0])


if __name__ == "__main__":
    unittest.main()
