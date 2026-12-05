"""Deterministic tests for country-cluster inference and forward prediction."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robustness as robust
from fit_baseline import linear_contrast


def fixture() -> pd.DataFrame:
    """Synthetic country histories with outcome variation in both eras."""
    rng = np.random.default_rng(42)
    rows = []
    for group, country in enumerate(("AAA", "BBB", "CCC", "DDD", "EEE")):
        for i, year in enumerate(range(1960, 2025)):
            tenure = i % 4
            era = int(year >= 1990)
            p = 0.45 + 0.04 * group - 0.05 * tenure * era
            when = f"{year}-01-01"
            rows.append({"country": country, "election_id": str(len(rows)),
                         "election_date": when, "formation_date": when,
                         "era": era, "tenure": tenure, "tenure_years": 2 * tenure + 1,
                         "retained": int(rng.random() < p), "gdp": rng.normal(2, 1),
                         "gdp_pc": rng.normal(1, 1)})
    return pd.DataFrame(rows)


class RobustnessTests(unittest.TestCase):
    def test_wild_bootstrap_matches_cr1_and_is_reproducible(self) -> None:
        data = fixture()
        formula = robust.HISTORICAL_FORMULA
        terms = robust.post_terms()
        fit = robust.clustered_ols(data, formula)
        contrast = linear_contrast(fit, terms, 4)
        one = robust.wild_cluster_test(data, formula, terms, draws=99)
        two = robust.wild_cluster_test(data, formula, terms, draws=99)
        self.assertEqual(one, two)
        self.assertAlmostEqual(one["observed_t"], contrast["estimate"] / contrast["std_error"])
        self.assertGreaterEqual(one["bootstrap_p"], 0.01)
        self.assertLessEqual(one["bootstrap_p"], 1.0)

    def test_country_and_nonlinear_sensitivity(self) -> None:
        data = fixture()
        samples = {"historical": data, "economic_common": data[data.era.eq(1)]}
        influence = robust.leave_country_out(samples)
        self.assertEqual(len(influence), 24)
        self.assertEqual({row["omitted_country"] for row in influence},
                         {"NONE", "AAA", "BBB", "CCC", "DDD", "EEE"})
        nonlinear = robust.nonlinear_checks(samples)
        self.assertEqual(len(nonlinear), 12)
        self.assertTrue(all(np.isfinite(row["estimate"]) for row in nonlinear))

    def test_temporal_folds_embargo_outcomes_and_do_not_overlap(self) -> None:
        data = fixture()
        late = data.country.eq("AAA") & data.election_date.eq("1989-01-01")
        data.loc[late, "formation_date"] = "1990-02-01"
        folds = robust.make_folds(data, (1990, 1995))
        info, train, test = folds[0]
        self.assertEqual(info["embargoed_labels"], 1)
        self.assertTrue(train.election_date.lt(info["start"]).all())
        self.assertTrue(train.formation_date.lt(info["start"]).all())
        self.assertTrue(test.election_date.ge(info["start"]).all())
        self.assertTrue(test.election_date.lt(info["end_exclusive"]).all())
        self.assertFalse(set(test.election_id) & set(folds[1][2].election_id))

    def test_unseen_country_prediction_and_test_outcome_invariance(self) -> None:
        data = fixture()
        train = data[data.era.eq(0)]
        test = data[data.era.eq(1)].head(3).copy()
        test["country"] = ["ZZZ", "YYY", "ZZZ"]
        test["tenure"] = 1
        first = robust.ridge_predict(train, test, ("tenure",), True)
        test["retained"] = 1 - test["retained"]
        second = robust.ridge_predict(train, test, ("tenure",), True)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first, np.repeat(first[0], len(first)))

    def test_metrics_and_paired_rows(self) -> None:
        self.assertAlmostEqual(robust.score(np.array([0, 1]), np.array([0.25, 0.75]))["brier"], 0.0625)
        self.assertEqual(robust.score(np.array([0, 1]), np.array([0.5, 0.5]))["auc"], 0.5)
        self.assertIsNone(robust.score(np.array([1]), np.array([0.7]))["auc"])
        data = fixture()
        samples = {"historical": data,
                   "economic_common": data[data.election_date.ge("1997-01-01")]}
        report = robust.forward_validation(samples)
        self.assertEqual(len(report["paired_differences"]), 8)
        prediction = pd.DataFrame(report["predictions"])
        for _, group in prediction.groupby("sample"):
            counts = group.groupby("model").size()
            self.assertEqual(counts.nunique(), 1)
        skipped = [r for r in report["folds"] if r["sample"] == "economic_common" and r["status"] == "skipped"]
        self.assertTrue(skipped)

    def test_formation_date_required_for_known_label(self) -> None:
        frame = pd.DataFrame([{"country": "AAA", "post_cabinet_id": 1.0,
                               "retained": 1, "election_date": "2000-01-01"}])
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "normalized.json"
            path.write_text(json.dumps({"histories": [{"country_iso3": "AAA", "cabinets": [
                {"cabinet_id": "1", "start": "2000-02-01"}]}]}))
            self.assertEqual(robust.outcome_dates(frame, path).formation_date.iloc[0],
                             "2000-02-01")
            frame["post_cabinet_id"] = 2.0
            with self.assertRaisesRegex(ValueError, "lacks formation date"):
                robust.outcome_dates(frame, path)


if __name__ == "__main__":
    unittest.main()
