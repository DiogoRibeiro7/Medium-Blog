"""Test descriptive statistics on small invented data, not model outputs."""

from __future__ import annotations

import unittest

from analysis import Score, analyse, average_ranks, load_scores, quantile, spearman, summarise

HEADER = b"model name,test,score type,mean,std\n"


class AnalysisTests(unittest.TestCase):
    def test_parser(self) -> None:
        rows = load_scores(HEADER + b"a,one,x,-2,0.5\nb,one,x,nan,-1\n")
        self.assertEqual(rows[0], Score("a", "one", "x", -2.0, 0.5))
        self.assertIsNone(rows[1].mean)
        self.assertIsNone(rows[1].std)

    def test_duplicate_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_scores(HEADER + b"a,one,x,1,1\na,one,x,2,1\n")

    def test_invalid_layout_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "header"):
            load_scores(b"model,test\na,b\n")
        with self.assertRaisesRegex(ValueError, "width"):
            load_scores(HEADER + b"a,one,x,1\n")

    def test_quantiles(self) -> None:
        self.assertEqual(quantile([4.0, 1.0, 3.0, 2.0], 0.25), 1.75)
        self.assertEqual(quantile([4.0], 0.75), 4.0)

    def test_tied_ranks(self) -> None:
        self.assertEqual(average_ranks([3.0, 1.0, 1.0]), [3.0, 1.5, 1.5])

    def test_spearman(self) -> None:
        self.assertAlmostEqual(spearman([1, 2, 3], [9, 6, 2]), -1.0)
        self.assertAlmostEqual(spearman([1, 1, 2], [4, 4, 7]), 1.0)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(spearman([1, 2], [2, 3]))

    def test_missing_denominators_and_ratio(self) -> None:
        rows = [
            Score("a", "t", "x", 1.0, 2.0),
            Score("b", "t", "x", 3.0, 2.0),
            Score("c", "t", "x", 8.0, None),
            Score("d", "t", "x", None, 1.0),
        ]
        result = summarise(rows)
        self.assertEqual(result["n_entities"], 4)
        self.assertEqual(result["n_finite_means"], 3)
        self.assertEqual(result["n_finite_mean_and_std"], 2)
        self.assertEqual(result["median"], 3.0)
        self.assertAlmostEqual(result["between_to_retake_sd_ratio"], 2**-0.5)

    def test_zero_sd_not_divided(self) -> None:
        result = summarise([
            Score("a", "t", "x", 1.0, 0.0),
            Score("b", "t", "x", 2.0, 0.0),
        ])
        self.assertIsNone(result["between_to_retake_sd_ratio"])

    def test_pairing_and_coverage(self) -> None:
        rows = [
            Score("a", "one", "x", 1.0, 1.0),
            Score("b", "one", "x", 2.0, 1.0),
            Score("c", "one", "x", 3.0, 1.0),
            Score("d", "one", "x", 4.0, 1.0),
            Score("a", "two", "x", 10.0, 1.0),
            Score("b", "two", "x", 20.0, 1.0),
            Score("c", "two", "x", 30.0, 1.0),
            Score("e", "two", "x", -999.0, 1.0),
        ]
        result = analyse(rows)
        self.assertEqual(result["n_entity_labels"], 5)
        self.assertEqual(result["n_metrics"], 2)
        comparison = result["raw_orientation_rank_correlations"][0]
        self.assertEqual(comparison["n_common_entities"], 3)
        self.assertAlmostEqual(comparison["spearman_raw_orientation"], 1.0)


if __name__ == "__main__":
    unittest.main()
