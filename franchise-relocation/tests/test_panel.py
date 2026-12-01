"""Tests for the franchise-season accounting, the relocation counts and the stylized erosion model."""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import panel as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


class FranchiseSeasonsTest(unittest.TestCase):
    def test_segments_sum_and_clip_to_the_window(self):
        # NHL: six teams 1950-1966 is 17 seasons x 6 = 102 of the total.
        total = P.franchise_seasons("NHL")
        self.assertGreater(total, 1000)
        # A one-season window picks out exactly that season's team count.
        self.assertEqual(P.franchise_seasons("NHL", (1950, 1950)), 6)
        self.assertEqual(P.franchise_seasons("NHL", (2021, 2025)), 32 * 5)

    def test_mls_starts_at_its_founding_not_1950(self):
        # MLS has no seasons before 1996, so a pre-1996 window is empty.
        self.assertEqual(P.franchise_seasons("MLS", (1950, 1995)), 0)
        self.assertGreater(P.franchise_seasons("MLS"), 0)


class RelocationCountTest(unittest.TestCase):
    def test_counts_match_the_csv(self):
        with open(DATA / "relocations.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        us = sum(1 for r in rows if r["league"] in P.US_LEAGUES)
        self.assertEqual(sum(P.relocation_count(lg) for lg in P.US_LEAGUES), us)
        self.assertEqual(us, 55)

    def test_the_only_european_row_is_second_tier_so_top_flight_is_zero(self):
        self.assertEqual(P.top_flight_eu_relocations(), 0)
        eu_rows = sum(P.relocation_count(lg) for lg in P.EU_LEAGUES)
        self.assertEqual(eu_rows, 1)  # Wimbledon is in the panel, flagged second-tier


class GuardrailTest(unittest.TestCase):
    def test_us_leagues_have_no_guardrails(self):
        for lg in P.US_LEAGUES:
            self.assertEqual(P.guardrail_index(lg), 0)

    def test_european_countries_have_five_or_six(self):
        for c in ["England", "Spain", "Italy", "Germany", "France", "Portugal"]:
            self.assertGreaterEqual(P.guardrail_index(c), 5)
        self.assertEqual(P.guardrail_index("Germany"), 6)  # 50+1
        self.assertEqual(P.guardrail_index("England"), 5)  # no member ownership rule


class ErosionModelTest(unittest.TestCase):
    def test_closed_league_no_veto_pays(self):
        self.assertAlmostEqual(P.erosion_surplus(1.0, False, fan_equity=0.40), 0.60)

    def test_member_veto_blocks_regardless_of_arithmetic(self):
        self.assertEqual(P.erosion_surplus(1.0, True), float("-inf"))

    def test_open_pyramid_alone_does_not_pay(self):
        # Removing only the veto, with the pyramid intact (low guaranteed-tier share), still loses.
        self.assertLess(P.erosion_surplus(0.30, False, fan_equity=0.40), 0)

    def test_threshold_is_the_fan_equity_share(self):
        fe = 0.40
        self.assertAlmostEqual(P.erosion_surplus(fe, False, fan_equity=fe), 0.0)
        self.assertGreater(P.erosion_surplus(fe + 0.01, False, fan_equity=fe), 0)


if __name__ == "__main__":
    unittest.main()
