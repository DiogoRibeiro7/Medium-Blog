"""Checks on the pinned files (run fetch.py first): shapes, flags, the age groups' own arithmetic and the music tables.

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

from analysis import BANDS, BREAK_YEAR, PERIODS, RAVE_DECADE, REVIVAL_DECADE, age_groups, births, twenties_cohort  # noqa: E402


class TestBirths(unittest.TestCase):
    def setUp(self) -> None:
        self.b = births()

    def test_every_year_from_1960_to_2025(self) -> None:
        self.assertEqual(list(self.b.index), list(range(1960, 2026)))

    def test_peak_is_in_the_early_1960s(self) -> None:
        self.assertEqual(int(self.b.idxmax()), 1962)

    def test_births_are_plausible_for_portugal(self) -> None:
        self.assertTrue(self.b.between(70_000, 230_000).all())

    def test_cohorts_are_the_birth_years_of_people_in_their_twenties(self) -> None:
        self.assertEqual(twenties_cohort(RAVE_DECADE), (1964, 1981))
        self.assertEqual(twenties_cohort(REVIVAL_DECADE), (1987, 2005))


class TestAgeGroups(unittest.TestCase):
    def setUp(self) -> None:
        self.p, self.flags = age_groups()

    def test_shape(self) -> None:
        self.assertEqual(list(self.p.index), list(range(1960, 2026)))
        self.assertEqual(set(self.p.columns), set(BANDS) | {"TOTAL"})
        self.assertFalse(self.p.isna().any().any())

    def test_break_in_series_is_only_2022(self) -> None:
        self.assertEqual({y for (_, y), f in self.flags.items() if f == "b"}, {BREAK_YEAR})
        self.assertEqual({c for (c, _), f in self.flags.items() if f == "b"}, set(BANDS) | {"TOTAL"})

    def test_bands_15_64_are_below_the_total(self) -> None:
        self.assertTrue((self.p[BANDS].sum(axis=1) < self.p["TOTAL"]).all())

    def test_working_age_share_is_plausible(self) -> None:
        share = self.p[BANDS].sum(axis=1) / self.p["TOTAL"]
        self.assertTrue(share.between(0.55, 0.75).all(), share.describe().to_dict())

    def test_cohort_shift_lines_up_five_years_per_band(self) -> None:
        # From 1990 to 2016 (after the emigration of the 1960s and the returns of 1974-1976, before the 2022 break)
        # a five-year band followed five years later keeps within a few percent of its own size.
        for y in range(1990, 2012):
            for a, b in zip(BANDS[:-1], BANDS[1:], strict=True):
                r = self.p.loc[y + 5, b] / self.p.loc[y, a]
                self.assertTrue(0.93 < r < 1.05, (y, a, b, r))


class TestMusicTables(unittest.TestCase):
    def setUp(self) -> None:
        self.tl = pd.read_csv(DATA / "timeline.csv")
        self.rf = pd.read_csv(DATA / "reported_figures.csv")
        self.kc = pd.read_csv(DATA / "kaos_catalogue_milestones.csv")

    def test_shapes(self) -> None:
        self.assertEqual(self.tl.shape, (28, 8))
        self.assertEqual(self.rf.shape, (14, 8))
        self.assertEqual(self.kc.shape, (7, 7))

    def test_every_row_has_a_source(self) -> None:
        for t in (self.tl, self.rf, self.kc):
            self.assertTrue(t.source_url.str.startswith("https://").all())

    def test_dates_match_years(self) -> None:
        d = self.tl.dropna(subset=["date"])
        self.assertTrue((d.date.str[:4].astype(int) == d.year).all())

    def test_timeline_is_sorted_and_inside_the_periods(self) -> None:
        self.assertTrue(self.tl.year.is_monotonic_increasing)
        covered = sum(self.tl.year.between(a, z).sum() for _, a, z in PERIODS)
        self.assertEqual(covered, len(self.tl))

    def test_every_figure_says_who_reported_it(self) -> None:
        self.assertFalse(self.rf.basis.isna().any())
        self.assertTrue((self.rf.value > 0).all())

    def test_k_sequence_rises_with_the_years(self) -> None:
        seq = self.kc.loc[self.kc.catalogue_number.str.fullmatch(r"K\d+(CD)?")].sort_values("year")
        n = seq.catalogue_number.str.extract(r"K(\d+)")[0].astype(int)
        self.assertTrue(n.is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
