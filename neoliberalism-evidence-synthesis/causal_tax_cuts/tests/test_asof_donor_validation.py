"""Temporal non-leakage tests for as-of donor selection."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from causal_tax_cuts.asof_donor_validation import asof_donors


@dataclass(frozen=True)
class Row:
    """Only fields needed by as-of donor screening."""

    treated: int
    outcome: float


class AsOfSelectionTests(unittest.TestCase):
    """Check that selection cannot depend on later donor records."""

    def setUp(self) -> None:
        self.panel = {
            ("FIN", 1981): Row(0, 1.0),
            ("FIN", 1982): Row(0, 1.1),
            ("A", 1981): Row(0, 2.0),
            ("A", 1982): Row(0, 2.1),
            ("B", 1981): Row(0, 3.0),
            ("B", 1982): Row(1, 3.1),
            ("C", 1981): Row(0, 4.0),
        }

    def test_future_reform_and_outcomes_do_not_change_selection(self) -> None:
        before = asof_donors(self.panel, "FIN", 1981, 1982)
        self.panel[("A", 1983)] = Row(1, 1000.0)
        self.panel[("A", 1984)] = Row(1, float("nan"))
        self.panel[("C", 1983)] = Row(0, 2.0)
        self.assertEqual(before, ["A"])
        self.assertEqual(asof_donors(self.panel, "FIN", 1981, 1982), before)

    def test_training_treatment_history_and_completeness(self) -> None:
        self.assertEqual(asof_donors(self.panel, "FIN", 1981, 1982), ["A"])
        self.panel[("A", 1982)] = Row(0, float("nan"))
        self.assertEqual(asof_donors(self.panel, "FIN", 1981, 1982), [])

    def test_reject_insufficient_or_missing_treated_training(self) -> None:
        with self.assertRaises(ValueError):
            asof_donors(self.panel, "FIN", 1982, 1982)
        with self.assertRaises(ValueError):
            asof_donors(self.panel, "UNKNOWN", 1981, 1982)


if __name__ == "__main__":
    unittest.main()
