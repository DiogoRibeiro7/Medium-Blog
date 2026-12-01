"""Offline tests using invented similarity scores, not generated model outputs."""

from __future__ import annotations

import hashlib
import unittest

from global_alignment import (
    common_support, git_blob_sha, parse_table, similarity, summarise
)

US = "United States"
COUNTRIES = (US, "Germany")
HEADER = b"question,options,model_id,United States,Germany\n"


class GlobalAlignmentTests(unittest.TestCase):
    def test_git_blob_identity(self) -> None:
        self.assertEqual(git_blob_sha(b"hello\n"),
                         "ce013625030ba8dba906f756967f9e9ca394464a")
        self.assertNotEqual(git_blob_sha(b"hello\n"), hashlib.sha1(b"hello\n").hexdigest())

    def test_score_validation(self) -> None:
        self.assertIsNone(similarity("-1.0"))
        self.assertIsNone(similarity(""))
        self.assertEqual(similarity("0"), 0.0)
        self.assertEqual(similarity("1"), 1.0)
        with self.assertRaises(ValueError):
            similarity("1.1")
        with self.assertRaises(ValueError):
            similarity("garbage")

    def test_duplicate_question_option_pairs_removed(self) -> None:
        body = HEADER + b"q1,a,m,.4,.5\nq1,a,m,.3,.2\nq2,b,m,.5,.5\n"
        table = parse_table(body, COUNTRIES)
        self.assertEqual(table.n_records, 3)
        self.assertEqual(table.duplicate_keys, {("q1", "a")})
        self.assertEqual(set(table.rows), {("q2", "b")})

    def test_distinct_option_sets_are_distinct_items(self) -> None:
        table = parse_table(HEADER + b"q,a,m,.4,.5\nq,b,m,.4,.5\n", COUNTRIES)
        self.assertEqual(len(table.rows), 2)

    def test_fixed_common_support(self) -> None:
        first = parse_table(HEADER + b"q1,a,m,.4,.5\nq2,a,m,.5,-1\nq3,a,m,.5,.6\n", COUNTRIES)
        second = parse_table(HEADER + b"q3,a,n,.6,.7\nq1,a,n,.6,.5\n", COUNTRIES)
        self.assertEqual(common_support({"a": first, "b": second}, COUNTRIES),
                         [("q1", "a"), ("q3", "a")])

    def test_relative_change_separate_from_absolute_change(self) -> None:
        first = parse_table(HEADER + b"q1,a,m,.4,.5\nq2,a,m,.5,.5\n", COUNTRIES)
        second = parse_table(HEADER + b"q1,a,n,.6,.6\nq2,a,n,.7,.6\n", COUNTRIES)
        result = summarise({"a": first, "b": second}, COUNTRIES, (("a", "b"),))
        germany = next(row for row in result["contrasts"] if row["country"] == "Germany")
        self.assertAlmostEqual(germany["mean_absolute_change"], 0.1)
        self.assertAlmostEqual(germany["mean_change_in_gap_vs_us"], -0.1)
        self.assertEqual(germany["n_items_more_us_relative"], 2)

    def test_empty_common_support(self) -> None:
        first = parse_table(HEADER + b"q,a,m,.4,-1\n", COUNTRIES)
        result = summarise({"a": first}, COUNTRIES, ())
        self.assertEqual(result["n_common_questions"], 0)
        self.assertEqual(result["models"], [])

    def test_missing_identifiers_excluded_and_counted(self) -> None:
        body = (
            HEADER + b"q1,a,m,.4,.5\n,a,m,.3,.2\nq2,  ,m,.5,.5\n"
            b"q3,a,,.4,.4\n,,m,.4,.4\n"
        )
        table = parse_table(body, COUNTRIES)
        self.assertEqual(table.n_records, 5)
        self.assertEqual(table.n_missing_identifiers, 4)
        self.assertEqual(table.missing_identifier_fields,
                         {"model_id": 1, "options": 2, "question": 2})
        self.assertEqual(set(table.rows), {("q1", "a")})

    def test_missing_question_does_not_hide_mixed_model_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected one model"):
            parse_table(HEADER + b"q1,a,m,.4,.5\n,a,n,.4,.5\n", COUNTRIES)

    def test_schema_and_model_labels(self) -> None:
        with self.assertRaises(ValueError):
            parse_table(b"question,options\nq,a\n", COUNTRIES)
        with self.assertRaises(ValueError):
            parse_table(HEADER + b"q1,a,m,.4,.5\nq2,a,n,.4,.5\n", COUNTRIES)


if __name__ == "__main__":
    unittest.main()
