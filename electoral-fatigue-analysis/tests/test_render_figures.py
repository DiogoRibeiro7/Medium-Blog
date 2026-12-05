"""Verify the frozen publication projection and both rendering layouts."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_figures as figures


class FigureTests(unittest.TestCase):
    def test_numeric_tolerance_and_membership(self) -> None:
        figures.compare({"n": 189, "effect": -0.120885184},
                        {"n": 189, "effect": -0.120885180})
        with self.assertRaisesRegex(ValueError, "Evidence changed"):
            figures.compare({"n": 189}, {"n": 190})
        with self.assertRaisesRegex(ValueError, "Numerical evidence changed"):
            figures.compare({"effect": 0.001}, {"effect": 0.01})
        with self.assertRaisesRegex(ValueError, "Evidence length changed"):
            figures.compare([1, 2], [1])

    def test_reject_invalid_interval(self) -> None:
        fig, ax = plt.subplots()
        try:
            with self.assertRaisesRegex(ValueError, "Invalid plotted interval"):
                figures.interval(ax, 0.3, 0, 0.4, 0.7, figures.BLUE)
        finally:
            plt.close(fig)

    def test_offline_render_both_media_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "figures"
            manifest = figures.render(figures.EVIDENCE, output, "both")
            self.assertEqual(len(manifest["files"]), 24)
            self.assertIsNone(manifest["fresh_pipeline_summary_hashes"])
            self.assertEqual(manifest["evidence_sha256"], figures.digest(figures.EVIDENCE))
            self.assertEqual(manifest, json.loads((output / "figure-manifest.json").read_text()))
            for item in manifest["files"]:
                path = output / item["path"]
                self.assertEqual(figures.digest(path), item["sha256"])
                expected_width = 117 / 25.4 if item["media"] == "print" else 10.5
                self.assertAlmostEqual(item["width_inches"], expected_width)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        dpi = 300 if item["media"] == "print" else 180
                        self.assertLessEqual(abs(image.width - expected_width * dpi), 1)
                else:
                    self.assertIn("<svg", path.read_text())
            with self.assertRaises(FileExistsError):
                figures.render(figures.EVIDENCE, output, "medium")


if __name__ == "__main__":
    unittest.main()
