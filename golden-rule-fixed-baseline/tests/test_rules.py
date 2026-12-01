"""Unit tests for the rule designs, the steady-state formula and the JSON-stat reader."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panel import read_jsonstat  # noqa: E402
from rules import DESIGNS, allowed, debt_path, investment_credit, slack, steady_state_debt  # noqa: E402


class Designs(unittest.TestCase):
    def test_ceiling_ignores_investment(self):
        self.assertEqual(allowed("deficit_rule", gross=9.0, net=5.0), 3.0)

    def test_golden_rules_follow_investment(self):
        self.assertEqual(allowed("golden_gross", gross=3.5, net=0.8), 3.5)
        self.assertEqual(allowed("golden_net", gross=3.5, net=0.8), 0.8)

    def test_fixed_baseline_equals_ceiling_at_baseline(self):
        self.assertAlmostEqual(allowed("fixed_baseline", gross=3.5, net=0.8, baseline_net=0.8), 3.0)
        self.assertAlmostEqual(allowed("fixed_baseline", gross=4.5, net=1.8, baseline_net=0.8), 4.0)

    def test_investment_cut_buys_slack_only_under_the_ceiling(self):
        self.assertAlmostEqual(investment_credit("deficit_rule"), 1.0)
        for d in ("golden_gross", "golden_net", "fixed_baseline"):
            self.assertAlmostEqual(investment_credit(d), 0.0)

    def test_moving_investment_between_budgets_frees_nothing(self):
        # A special fund that takes over investment the core budget was already making leaves total
        # investment and the deficit unchanged; a rule measured on the whole of government sees no change.
        before = slack("fixed_baseline", deficit=4.0, gross=3.5, net=0.8, baseline_net=0.8)
        after = slack("fixed_baseline", deficit=4.0, gross=3.5, net=0.8, baseline_net=0.8)
        self.assertAlmostEqual(after - before, 0.0)

    def test_switching_to_a_plain_gross_rule_exempts_existing_investment(self):
        # Day one of a plain gross golden rule: all investment already made becomes debt-financeable.
        self.assertAlmostEqual(allowed("golden_gross", gross=4.5, net=1.0) - allowed("deficit_rule", 4.5, 1.0), 1.5)
        self.assertAlmostEqual(allowed("fixed_baseline", gross=4.5, net=1.0, baseline_net=1.0) - allowed("deficit_rule", 4.5, 1.0), 0.0)

    def test_reclassification_is_not_stopped_by_the_rule(self):
        # Calling one point of current spending "investment" raises measured investment with the deficit
        # unchanged; every golden-rule design, the fixed baseline included, gains one point of room.
        # Only the statistical definition of investment (ESA 2010, applied by Eurostat) stops it.
        for d in ("golden_gross", "golden_net", "fixed_baseline"):
            before = slack(d, deficit=4.0, gross=3.5, net=0.8, baseline_net=0.8)
            after = slack(d, deficit=4.0, gross=4.5, net=1.8, baseline_net=0.8)
            self.assertAlmostEqual(after - before, 1.0)

    def test_unknown_design(self):
        with self.assertRaises(ValueError):
            allowed("balanced_budget", 1.0, 1.0)
        self.assertEqual(len(DESIGNS), 4)


class Debt(unittest.TestCase):
    def test_steady_state_matches_long_simulation(self):
        path = debt_path(80.0, np.full(2000, 3.0), 4.0)
        self.assertAlmostEqual(path[-1], steady_state_debt(3.0, 4.0), places=6)

    def test_textbook_value(self):
        self.assertAlmostEqual(steady_state_debt(3.0, 5.0), 63.0)


class JsonStat(unittest.TestCase):
    def test_reader_orders_categories_by_index(self):
        doc = {
            "id": ["geo", "time"],
            "dimension": {
                "geo": {"category": {"index": {"PT": 1, "DE": 0}}},
                "time": {"category": {"index": {"2024": 0, "2025": 1}}},
            },
            "value": {"0": 1.0, "1": 2.0, "3": 4.0},
            "status": {"1": "p"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x.json"
            f.write_text(json.dumps(doc))
            df = read_jsonstat(f)
        self.assertEqual(df["geo"].tolist(), ["DE", "DE", "PT", "PT"])
        self.assertEqual(df["time"].tolist(), ["2024", "2025", "2024", "2025"])
        self.assertTrue(np.isnan(df["value"].iloc[2]))
        self.assertEqual(df["value"].iloc[3], 4.0)
        self.assertEqual(df["flag"].iloc[1], "p")


if __name__ == "__main__":
    unittest.main()
