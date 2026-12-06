"""Known-answer and input-validation checks for descriptive summaries."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis  # noqa: E402


class DescriptiveTests(unittest.TestCase):
    def test_growth(self) -> None:
        self.assertAlmostEqual(analysis.growth(80.0, 100.0), 25.0)
        self.assertAlmostEqual(analysis.growth(100.0, 80.0), -20.0)
        self.assertIsNone(analysis.growth(0.0, 100.0))
        self.assertIsNone(analysis.growth(100.0, None))
        self.assertEqual(analysis.fmt(None), "NA")

    def test_ratio(self) -> None:
        self.assertEqual(analysis.percent(20.0, 80.0), 25.0)
        self.assertIsNone(analysis.percent(20.0, -1.0))
        self.assertIsNone(analysis.percent(None, 80.0))

    def test_missing_and_nonfinite(self) -> None:
        self.assertIsNone(analysis.value({"v": ""}, "v"))
        self.assertEqual(analysis.value({"v": "0"}, "v"), 0.0)
        with self.assertRaises(ValueError):
            analysis.value({"v": "nan"}, "v")

    def test_duplicate_rows_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "sample.csv").write_text(
                "geo,year,v\nPT,2024,1\nPT,2024,2\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analysis.load_panel("sample", ("geo", "year"), directory)

    def test_missing_series_preserved(self) -> None:
        panel = {("PT", "2023"): {"v": ""}, ("PT", "2024"): {"v": "2.5"}}
        self.assertEqual(analysis.series(panel, "PT", "v", (2023, 2024)), [None, 2.5])


if __name__ == "__main__":
    unittest.main()
