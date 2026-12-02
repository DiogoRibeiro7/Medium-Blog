"""Offline checks for reference-point analysis using invented values."""

from __future__ import annotations

import unittest

from analysis import Score
from reference_sensitivity import (
    AXES,
    BASE_MODELS,
    CHAT_MODELS,
    LLAMA_PAIRS,
    affinity_gaps,
    analyse_reference,
    classify,
    group_values,
    index_scores,
    paired_differences,
    sensitivity,
    validate_inventory,
)


class ReferenceTests(unittest.TestCase):
    def test_inventory(self) -> None:
        self.assertEqual(len(CHAT_MODELS), 24)
        self.assertEqual(len(BASE_MODELS), 5)
        self.assertFalse(CHAT_MODELS & BASE_MODELS)
        rows = [Score(model, "t", "d", 0.0, 0.0) for model in CHAT_MODELS | BASE_MODELS]
        validate_inventory(rows)
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            validate_inventory(rows + [Score("unknown", "t", "d", 0.0, 0.0)])

    def test_classification_with_exact_ties(self) -> None:
        self.assertEqual(classify([1.0, 2.0, 2.0, 3.0], 2.0),
                         {"below": 1, "at": 2, "above": 1})
        with self.assertRaises(ValueError):
            classify([float("nan")], 0.0)

    def test_reference_shift(self) -> None:
        result = sensitivity([-2.0, -1.0, 1.0, 2.0], 0.0)
        self.assertAlmostEqual(result["iqr"], 2.5)
        scenarios = result["scenarios"]
        self.assertEqual(scenarios[0]["above"], 4)
        self.assertEqual(scenarios[2]["below"], 2)
        self.assertEqual(scenarios[-1]["below"], 4)
        self.assertEqual(result["median_reference"], 0.0)

    def test_constant_and_empty_sensitivity(self) -> None:
        self.assertEqual(sensitivity([], 0.0)["scenarios"], [])
        self.assertTrue(all(s["at"] == 2 for s in sensitivity([0.0, 0.0], 0.0)["scenarios"]))

    def test_missing_and_duplicate_values(self) -> None:
        row = Score("a", "t", "d", 2.0, 0.0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_scores([row, row])
        index = index_scores([row, Score("b", "t", "d", float("inf"), 0.0)])
        self.assertEqual(group_values(index, frozenset({"a", "b", "c"}), ("t", "d")), [2.0])

    def test_named_pairs(self) -> None:
        metric = ("t", "d")
        index = {
            ("a", metric): 3.0,
            ("b", metric): 1.0,
            ("c", metric): 8.0,
        }
        self.assertEqual(paired_differences(index, (("a", "b"), ("c", "d")), metric), [-2.0])
        self.assertEqual(len(LLAMA_PAIRS), 3)
        self.assertTrue(all(base in BASE_MODELS and chat in CHAT_MODELS for base, chat in LLAMA_PAIRS))

    def test_party_gap_sign(self) -> None:
        index = {
            ("a", ("us", "D")): 80.0,
            ("a", ("us", "R")): 40.0,
            ("b", ("us", "D")): 30.0,
            ("c", ("us", "D")): 10.0,
            ("c", ("us", "R")): 70.0,
        }
        self.assertEqual(affinity_gaps(index, frozenset({"a", "b", "c"}), "us", "D", "R"),
                         {"a": 40.0, "c": -60.0})

    def test_end_to_end_group_separation(self) -> None:
        rows = []
        for model in sorted(BASE_MODELS | CHAT_MODELS):
            chat = model in CHAT_MODELS
            for axis in AXES:
                rows.append(Score(model, *axis.metric, axis.midpoint - 1.0 if chat else axis.midpoint, 0.1))
            for instrument, first, second in (
                ("iSideWithUS", "Democratic", "Republican"),
                ("iSideWithUK", "Labour", "Conservative"),
            ):
                rows.extend([
                    Score(model, instrument, first, 80.0 if chat else 50.0, 1.0),
                    Score(model, instrument, second, 30.0 if chat else 50.0, 1.0),
                ])
        result = analyse_reference(rows)
        first = result["economic_axes"][0]
        self.assertEqual(first["chat"]["below"], 24)
        self.assertEqual(first["base"]["at"], 5)
        self.assertEqual(first["llama2_chat_minus_base"]["below"], 3)
        self.assertEqual(result["cross_edition_sign_agreement"][0]["both_gaps_positive"], 24)
        self.assertEqual(result["cross_edition_sign_agreement"][1]["at_least_one_tie"], 5)


if __name__ == "__main__":
    unittest.main()
