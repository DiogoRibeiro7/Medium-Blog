"""Regimes, the balance decomposition and the scenario arithmetic on hand-built cases."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import decompose  # noqa: E402
import panel  # noqa: E402
import regimes  # noqa: E402
import scenario  # noqa: E402


class Regimes(unittest.TestCase):
    def test_four_cases_and_missing(self):
        self.assertEqual(regimes.classify(0.7, 2.3), "surplus_from_ss")
        self.assertEqual(regimes.classify(3.6, 3.5), "surplus_without_ss")
        self.assertEqual(regimes.classify(0.0, 0.0), "surplus_without_ss")
        self.assertEqual(regimes.classify(-1.8, 1.2), "deficit_cushioned")
        self.assertEqual(regimes.classify(-4.0, -0.1), "deficit_both")
        self.assertEqual(regimes.classify(-4.0, 0.0), "deficit_both")
        self.assertIsNone(regimes.classify(1.0, float("nan")))

    def test_frame(self):
        b = pd.DataFrame({"S13": [0.7, -1.0], "S1314": [2.3, 0.5]})
        self.assertEqual(regimes.classify_frame(b).tolist(), ["surplus_from_ss", "deficit_cushioned"])
        np.testing.assert_allclose(regimes.rest_of_government(b), [-1.6, -1.5])


class Decompose(unittest.TestCase):
    def accounts(self):
        return pd.DataFrame(
            {"TR": [100.0, 130.0], "TE": [95.0, 115.0], "D61REC": [60.0, 85.0], "D73REC": [30.0, 33.0], "D4REC": [2.0, 4.0],
             "D62PAY": [80.0, 96.0], "D632PAY": [1.0, 1.0], "D73PAY": [4.0, 5.0], "B9": [5.0, 15.0]},
            index=[2015, 2025],
        )  # fmt: skip

    def test_identity_reproduces_balance(self):
        comp = decompose.components(self.accounts())
        np.testing.assert_allclose(comp["balance"], [5.0, 15.0])
        np.testing.assert_allclose(comp["other_revenue"], [8.0, 8.0])
        np.testing.assert_allclose(comp["other_expenditure"], [10.0, 13.0])

    def test_change_adds_up(self):
        comp = decompose.components(self.accounts())
        ch = decompose.change(comp, 2015, 2025)
        self.assertAlmostEqual(ch[decompose.COMPONENTS].sum(), ch["balance"])
        self.assertAlmostEqual(ch["contributions"], 25.0)
        self.assertAlmostEqual(ch["benefits"], -16.0)

    def test_own_balance(self):
        comp = decompose.components(self.accounts())
        np.testing.assert_allclose(decompose.own_balance(comp), [5 - 30 + 4, 15 - 33 + 5])


class Scenario(unittest.TestCase):
    def test_path_and_zero(self):
        p = scenario.path(100, 10, 105, 0, 0.0, 0.0, 0.0, 3)
        np.testing.assert_allclose(p, [5, 5, 5, 5])
        self.assertIsNone(scenario.years_to_zero(100, 10, 105, 0, 0.0, 0.0, 0.0))
        # Benefits grow 10%, contributions flat: 110 - 115.5 < 0 in the first year.
        self.assertEqual(scenario.years_to_zero(100, 10, 105, 0, 0.0, 0.0, 0.10), 1)
        # A threshold above the start is crossed at once; one that the flat path never reaches is never crossed.
        self.assertEqual(scenario.years_to_zero(100, 10, 105, 0, 0.0, 0.0, 0.0, threshold=6), 0)
        self.assertIsNone(scenario.years_to_zero(100, 10, 105, 0, 0.0, 0.0, 0.0, threshold=4))

    def test_cagr(self):
        self.assertAlmostEqual(scenario.cagr(100, 121, 2), 0.10)


class JsonStat(unittest.TestCase):
    def test_flatten_row_major_with_flags(self):
        import json
        import tempfile

        cube = {
            "id": ["geo", "sector", "time"],
            "size": [2, 2, 3],
            "dimension": {
                "geo": {"category": {"index": {"PT": 0, "ES": 1}}},
                "sector": {"category": {"index": {"S13": 0, "S1314": 1}}},
                "time": {"category": {"index": {"2023": 0, "2024": 1, "2025": 2}}},
            },
            "value": {"0": 1.0, "5": 6.0, "7": 8.0, "11": 12.0},
            "status": {"11": "p"},
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cube.json"
            path.write_text(json.dumps(cube), encoding="utf-8")
            t = panel.read_jsonstat(path).set_index(["geo", "sector", "time"])
        self.assertEqual(len(t), 4)
        self.assertEqual(t.loc[("PT", "S13", "2023"), "value"], 1.0)
        self.assertEqual(t.loc[("PT", "S1314", "2025"), "value"], 6.0)
        self.assertEqual(t.loc[("ES", "S13", "2024"), "value"], 8.0)
        self.assertEqual(t.loc[("ES", "S1314", "2025"), "flag"], "p")


if __name__ == "__main__":
    unittest.main()
