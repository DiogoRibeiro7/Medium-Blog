"""Validate fail-closed consolidation of diagnostic evidence."""

import unittest

from causal_tax_cuts.final_feasibility import (
    consolidate,
    index_rows,
    nonnegative,
)


class FinalFeasibilityTests(unittest.TestCase):
    """Reject invalid or incompatible diagnostic input."""

    def test_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            index_rows([{"id": 1}, {"id": 1}], ("id",))

    def test_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            nonnegative(float("nan"))

    def test_negative(self) -> None:
        with self.assertRaises(ValueError):
            nonnegative(-1)

    def test_vintage(self) -> None:
        with self.assertRaises(ValueError):
            consolidate(
                {"panel_sha256": "a"},
                {"panel_sha256": "b"},
                {"panel_sha256": "a"},
                {"joined_panel_sha256": "a"},
            )

    def test_incomplete(self) -> None:
        with self.assertRaises(ValueError):
            consolidate(
                {"panel_sha256": "a", "rows": []},
                {"panel_sha256": "a", "rows": []},
                {"panel_sha256": "a", "summary": []},
                {"joined_panel_sha256": "a"},
            )
