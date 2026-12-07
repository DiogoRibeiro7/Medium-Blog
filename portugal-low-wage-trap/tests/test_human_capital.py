"""Known-answer tests for missingness and statistical status propagation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import human_capital as h  # noqa: E402


class HumanCapitalTests(unittest.TestCase):
    def test_complete_disjoint_count(self) -> None:
        self.assertEqual(h.sum_cells([(10., "b"), (20., ""), (0., "e")]), (30., "b|e"))
        self.assertEqual(h.sum_cells([(10., "b"), (None, "u")]), (None, "b|u"))
        self.assertEqual(h.sum_cells([]), (None, ""))

    def test_ratio_missing_and_zero(self) -> None:
        self.assertEqual(h.ratio((20., "e"), (100., "b")), (20., "b|e"))
        self.assertEqual(h.ratio((0., ""), (100., "")), (0., ""))
        self.assertEqual(h.ratio((20., "b"), (0., "")), (None, "b"))
        self.assertEqual(h.ratio((None, ""), (100., "")), (None, ""))

    def test_percentage_point_difference(self) -> None:
        self.assertEqual(h.difference((4., "b"), (10., "")), (-6., "b"))
        self.assertEqual(h.difference((None, "u"), (10., "")), (None, "u"))

    def test_put_retains_flags(self) -> None:
        row = {}
        h.put(row, "x", (None, "u"))
        self.assertEqual(row, {"x": None, "x_status": "u"})


if __name__ == "__main__":
    unittest.main()
