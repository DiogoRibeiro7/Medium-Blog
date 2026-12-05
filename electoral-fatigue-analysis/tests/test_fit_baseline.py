"""Deterministic tests of model contrasts and common-sample selection."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_baseline as baseline


def fixture() -> pd.DataFrame:
    """Four synthetic countries with known within-era probability slopes."""
    rows = []
    for group, country in enumerate(("AAA", "BBB", "CCC", "DDD")):
        for era in (0, 1):
            for tenure in (0, 1):
                # Eight elections per cell. Before 1990 the retention
                # probability rises by 2/8, afterward it falls by 2/8.
                retained = ((2 + 2 * tenure + group % 2) if era == 0
                            else (6 - 2 * tenure - group % 2))
                for i in range(8):
                    rows.append({
                        "country": country, "era": era, "tenure": tenure,
                        "election_id": str(len(rows)),
                        "election_date": f"{1980 + 20 * era + i}-01-01",
                        "decade": 1980 + 20 * era, "retained": int(i < retained),
                        "gdp": 1.0 + i / 2 if era else np.nan,
                        "gdp_pc": 0.5 + i / 2 if era else np.nan,
                        "vote_change": float(2 * tenure - 1),
                        "prior_vote": float(20 + i),
                    })
    return pd.DataFrame(rows)


class BaselineTests(unittest.TestCase):
    def test_interaction_uses_full_covariance(self) -> None:
        spec = baseline.Specification("fixture", "historical", "lpm",
                                      "retained ~ tenure * era + C(country)")
        result, rows = baseline.fit(spec, fixture())
        contrasts = {x["contrast"]: x for x in result["contrasts"]}
        self.assertAlmostEqual(contrasts["tenure_pre1990"]["estimate"], 0.25)
        self.assertAlmostEqual(contrasts["tenure_post1990"]["estimate"], -0.25)
        self.assertAlmostEqual(contrasts["tenure_post_minus_pre1990"]["estimate"], -0.5)
        self.assertEqual(result["country_clusters"], 4)
        self.assertEqual(result["cluster_df"], 3)
        self.assertEqual(len(rows), len(fixture()))

    def test_logit_reports_probability_not_only_log_odds(self) -> None:
        spec = baseline.Specification("fixture", "historical", "logit",
                                      "retained ~ tenure * era + C(country)")
        result, rows = baseline.fit(spec, fixture())
        contrasts = {x["contrast"]: x for x in result["contrasts"]}
        self.assertEqual(contrasts["tenure_pre1990"]["unit"], "log_odds")
        before = contrasts["probability_tenure_plus_one_pre1990"]
        after = contrasts["probability_tenure_plus_one_post1990"]
        self.assertEqual(before["unit"], "probability")
        self.assertGreater(before["estimate"], 0)
        self.assertLess(after["estimate"], 0)
        self.assertTrue(all(0 <= row["fitted"] <= 1 for row in rows))

    def test_common_sample_and_constant_outcome_country(self) -> None:
        frame = fixture()
        frame.loc[(frame.country == "DDD") & frame.era.eq(1), "retained"] = 1
        frame.loc[frame.country.eq("CCC") & frame.era.eq(1), "gdp_pc"] = np.nan
        samples = baseline.select_samples(frame)
        self.assertEqual(len(samples["historical"]), len(frame))
        self.assertEqual(set(samples["economic_common"].country), {"AAA", "BBB", "DDD"})
        self.assertEqual(set(samples["economic_overlap"].country), {"AAA", "BBB"})
        self.assertTrue(samples["economic_common"].era.eq(1).all())

    def test_rank_deficiency_and_separation_fail_closed(self) -> None:
        frame = fixture()
        frame["duplicate"] = frame["tenure"]
        spec = baseline.Specification("bad", "historical", "lpm",
                                      "retained ~ tenure + duplicate")
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            baseline.fit(spec, frame)
        frame.loc[frame.country.eq("DDD"), "retained"] = 1
        spec = baseline.Specification("bad", "historical", "logit",
                                      "retained ~ tenure + C(country)")
        with self.assertRaisesRegex(ValueError, "separated outcome"):
            baseline.fit(spec, frame)

    def test_frozen_panel_rejects_changed_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            (directory / "panel.csv").write_text("not the reviewed panel")
            with self.assertRaisesRegex(ValueError, "Panel differs"):
                baseline.read_frozen_panel(directory)


if __name__ == "__main__":
    unittest.main()
