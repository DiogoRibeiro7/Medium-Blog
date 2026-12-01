"""Test the historical centre estimators on small invented party tables."""

from __future__ import annotations

import unittest

from historical_reference import (
    WAVES, Party, centre, ches_results, csv_rows, focus_changes,
    number, parse_ches, parse_manifesto, weighted_median,
)


class HistoricalReferenceTests(unittest.TestCase):
    def test_numeric_missing_and_bounds(self) -> None:
        self.assertEqual(number("0", 0, 10), 0.0)
        self.assertIsNone(number(".", 0, 10))
        self.assertIsNone(number("NaN", 0, 10))
        self.assertIsNone(number("11", 0, 10))

    def test_csv_schema(self) -> None:
        self.assertEqual(csv_rows(b"A,B\n1,2\n", {"a"}), [{"a": "1", "b": "2"}])
        with self.assertRaises(ValueError):
            csv_rows(b"A,A\n1,2\n", {"a"})
        with self.assertRaises(ValueError):
            csv_rows(b"A,B\n1\n", {"a"})

    def test_weighted_median_and_means(self) -> None:
        self.assertEqual(weighted_median([(2.0, 50.0), (8.0, 50.0)]), 2.0)
        parties = [
            Party("12", "1999", "a", 2.0, 3.0, 20.0),
            Party("12", "1999", "b", 8.0, 9.0, 80.0),
        ]
        result = centre(parties, "general", 5.0)
        self.assertEqual(result["party_equal_mean"], 5.0)
        self.assertAlmostEqual(result["vote_weighted_mean"], 6.8)
        self.assertEqual(result["vote_weighted_median"], 8.0)

    def test_coverage_not_imputed(self) -> None:
        parties = [
            Party("12", "1999", "a", 2.0, 3.0, 20.0),
            Party("12", "1999", "b", None, 9.0, 60.0),
            Party("12", "1999", "c", 8.0, 8.0, None),
        ]
        result = centre(parties, "general", 5.0)
        self.assertEqual(result["n_scored"], 2)
        self.assertEqual(result["sum_reported_vote_percentages"], 80.0)
        self.assertEqual(result["sum_scored_vote_percentages"], 20.0)
        self.assertEqual(result["share_of_known_vote_weight_scored"], 0.25)
        self.assertEqual(result["vote_weighted_mean"], 2.0)

    def test_excessive_or_zero_weights(self) -> None:
        parties = [
            Party("12", "1999", "a", 2.0, 3.0, 80.0),
            Party("12", "1999", "b", 8.0, 9.0, 40.0),
        ]
        result = centre(parties, "general", 5.0)
        self.assertTrue(result["excessive_vote_total"])
        self.assertIsNone(result["vote_weighted_mean"])
        self.assertEqual(result["party_equal_mean"], 5.0)
        self.assertIsNone(centre([Party("12", "1999", "a", 2.0, 3.0, 0.0)],
                                 "general", 5.0)["vote_weighted_median"])

    def test_ches_seven_waves_and_changes(self) -> None:
        header = "country,year,party_id,lrgen,lrecon,vote\n"
        rows = [
            f"12,{wave},1201,4,{2 if wave == 1999 else 6},50"
            for wave in sorted(WAVES)
        ]
        body = (header + "\n".join(rows)).encode()
        self.assertEqual(len(parse_ches(body)), 7)
        result = ches_results(body, None)
        self.assertFalse(result["independently_pinned"])
        self.assertEqual(result["n_countries"], 1)
        changes = focus_changes(result["country_wave_centres"])
        economic = next(row for row in changes if row["axis"] == "economic")
        self.assertEqual(economic["vote_weighted_mean_change"], 4.0)
        self.assertEqual(economic["start_vote_weight_coverage_percent"], 50.0)

    def test_ches_duplicate_and_wave_validation(self) -> None:
        header = b"country,year,party_id,lrgen,lrecon,vote\n"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_ches(header + b"12,1999,1201,2,3,20\n12,1999,1201,2,3,20")
        with self.assertRaisesRegex(ValueError, "seven waves"):
            parse_ches(header + b"12,1999,1201,2,3,20")

    def test_manifesto_keeps_separate_scale_and_election(self) -> None:
        body = (
            b"countryname,date,party,rile,pervote\n"
            b"Portugal,197604,1,-35,60\nPortugal,202505,1,-5,20\n"
            b"United States,202411,2,40,50\nAustralia,202505,3,10,40\n"
        )
        result = parse_manifesto(body)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0].period, "197604")
        self.assertEqual(result[0].general, -35.0)
        self.assertIsNone(result[0].economic)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_manifesto(body + b"Portugal,197604,1,-35,60\n")


if __name__ == "__main__":
    unittest.main()
