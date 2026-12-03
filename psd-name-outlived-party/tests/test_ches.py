"""Offline tests on synthetic CHES-shaped records; no network or real data."""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ches  # noqa: E402
import psd_positions as pp  # noqa: E402
import timeline  # noqa: E402

HEADER = "year,country,party_id,party,family,vote,lrgen,lrecon,galtan,immigrate_policy\n"


def csv(*rows: str) -> bytes:
    """Build a small CSV with the documented trend-file columns."""
    return (HEADER + "".join(row + "\n" for row in rows)).encode("utf-8")


class ParseTests(unittest.TestCase):
    def test_parses_scores_and_missing_values(self) -> None:
        rows = ches.parse(csv("2024,12,1206,PPD/PSD,3,28.8,6.9,6.72,6.72,6", "2024,12,1253,Chega,1,18.1,9.27,8.09,,"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].immigration, 6.0)
        self.assertIsNone(rows[1].galtan)
        self.assertEqual(rows[1].family, 1)

    def test_rejects_out_of_range_scores(self) -> None:
        (row,) = ches.parse(csv("2024,12,1206,PSD,3,28.8,6.9,11.5,6.7,-1"))
        self.assertIsNone(row.lrecon)
        self.assertIsNone(row.immigration)

    def test_rejects_unknown_wave(self) -> None:
        with self.assertRaises(ValueError):
            ches.parse(csv("2023,12,1206,PSD,3,28.8,6.9,6.7,6.7,6"))

    def test_rejects_duplicate_party_wave(self) -> None:
        with self.assertRaises(ValueError):
            ches.parse(csv("2024,12,1206,PSD,3,28.8,6.9,6.7,6.7,6", "2024,12,1206,PSD,3,28.8,6.9,6.7,6.7,6"))

    def test_rejects_missing_columns(self) -> None:
        with self.assertRaises(ValueError):
            ches.parse(b"year,country,party_id\n2024,12,1206\n")

    def test_verify_rejects_other_bytes(self) -> None:
        body = b"not the pinned file"
        with self.assertRaises(ValueError):
            ches.verify(body)
        self.assertEqual(ches.verify(body, hashlib.sha256(body).hexdigest()), hashlib.sha256(body).hexdigest())


class AnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = ches.parse(
            csv(
                "2024,16,1605,M,2,19.1,7.6,7.9,6.5,8.5",
                "2024,16,1610,SD,1,20.5,8.5,6.3,9.0,9.9",
                "2024,16,1699,SMALL,1,2.0,9.0,8.0,9.5,10",
                "2024,16,1698,NOVOTE,1,,9.0,8.0,9.5,10",
                "2019,16,1605,M,2,19.8,7.7,7.7,5.9,8",
            )
        )

    def test_largest_radical_right_uses_vote(self) -> None:
        party = pp.largest_radical_right(self.rows, 16, 2024)
        assert party is not None
        self.assertEqual(party.party, "SD")
        self.assertIsNone(pp.largest_radical_right(self.rows, 16, 2019))

    def test_pairs_and_gap(self) -> None:
        pairs = pp.pairs(self.rows, [16], [2019, 2024])
        self.assertIsNone(pairs[0].gap)
        self.assertAlmostEqual(pairs[1].gap or 0.0, 1.4)

    def test_missing_centre_right_fails(self) -> None:
        with self.assertRaises(ValueError):
            pp.pairs(self.rows, [16], [2014])

    def test_rank_counts_strictly_lower_values(self) -> None:
        self.assertEqual(pp.rank({"a": 1.0, "b": 2.0, "c": 2.0, "d": 3.0}, "c"), 2)


class SensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = ches.parse(
            csv(
                "2024,6,609,LR,2,9.0,7.5,7.8,7.2,8.4",
                "2024,6,626,RE,3,15.4,6.0,6.2,4.1,5.7",
                "2024,6,601,PS,5,13.8,3.0,3.0,2.0,3.0",
                "2024,6,650,LEFTLIB,3,20.0,4.0,4.5,2.0,2.0",
                "2024,6,660,NOSCORE,2,30.0,7.0,7.0,7.0,",
                "2024,6,670,SMALL,4,3.0,6.5,6.5,6.0,6.0",
            )
        )

    def test_rule_picks_largest_scored_mainstream_right_party(self) -> None:
        chosen = pp.rule_based_centre_right(self.rows, [6], 2024)
        # LEFTLIB is liberal but left of the midpoint; NOSCORE lacks immigration.
        self.assertEqual(chosen[6].party, "RE")

    def test_rule_fails_without_a_candidate(self) -> None:
        with self.assertRaises(ValueError):
            pp.rule_based_centre_right(self.rows, [99], 2024)

    def test_pool_applies_vote_floor_and_families(self) -> None:
        pool = pp.mainstream_right_pool(self.rows, [6], 2024)
        self.assertEqual(sorted(r.party for r in pool), ["LR", "RE"])
        self.assertEqual(len(pp.mainstream_right_pool(self.rows, [6], 2024, min_vote=2.0)), 3)

    def test_position_line_reports_rank_and_median(self) -> None:
        pool = pp.mainstream_right_pool(self.rows, [6], 2024)
        line = pp.position_line("C", pool, (6, 626))
        self.assertIn("immigration 1 of 2 (median 7.05)", line)
        self.assertIn("galtan 1 of 2", line)


class TimelineTests(unittest.TestCase):
    def test_timeline_is_consistent_and_sourced(self) -> None:
        timeline.validate()

    def test_month_bounds(self) -> None:
        with self.assertRaises(ValueError):
            timeline.ym(2026, 13)


if __name__ == "__main__":
    unittest.main()
