"""Tests for the JSON-stat reader, the sign alignment of indicators and the random-weight ranking."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import indicators as ind  # noqa: E402
from weights import equal_weight_ranking, simplex_ranks  # noqa: E402


class JsonStatTest(unittest.TestCase):
    def test_flat_index_maps_to_the_right_cells(self):
        js = {
            "id": ["geo", "time"],
            "size": [2, 3],
            "dimension": {
                "geo": {"category": {"index": {"PT": 0, "ES": 1}}},
                "time": {"category": {"index": {"2022": 0, "2023": 1, "2024": 2}}},
            },
            # Row-major: PT 2022, PT 2023, PT 2024, ES 2022, ... ; one cell missing.
            "value": {"0": 1.0, "2": 3.0, "3": 4.0, "4": 5.0, "5": 6.0},
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text(json.dumps(js))
            df = ind.read_jsonstat(p).set_index(["geo", "time"])["value"]
        self.assertEqual(df[("PT", 2024)], 3.0)
        self.assertEqual(df[("ES", 2022)], 4.0)
        self.assertNotIn(("PT", 2023), df.index)
        self.assertEqual(len(df), 5)


def toy_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    t = pd.DataFrame(index=ind.COUNTRIES + [ind.EU])
    t["life_exp"] = rng.normal(80, 2, len(t))
    t["homicide"] = rng.uniform(0.5, 2.5, len(t))
    t["pli"] = rng.uniform(60, 180, len(t))
    return t


class ScoresTest(unittest.TestCase):
    def test_less_is_better_indicators_are_flipped(self):
        t = toy_table()
        z = ind.scores(t, ["homicide"])
        safest = t.loc[ind.COUNTRIES, "homicide"].idxmin()
        self.assertEqual(z["homicide"].idxmax(), safest)

    def test_rank_of_counts_from_the_best(self):
        t = toy_table()
        t.loc["PT", "pli"] = 1.0  # cheapest by far
        self.assertEqual(ind.rank_of(t, "pli"), (1, 30))
        t.loc["PT", "life_exp"] = 50.0  # lowest by far
        self.assertEqual(ind.rank_of(t, "life_exp"), (30, 30))

    def test_scaling_methods_preserve_the_order(self):
        t = toy_table()
        orders = [ind.scores(t, ["life_exp"], m)["life_exp"].sort_values().index.tolist() for m in ("z", "minmax", "rank")]
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(orders[0], orders[2])


class WeightsTest(unittest.TestCase):
    def test_a_dominant_country_wins_every_weighting(self):
        z = pd.DataFrame({"a": [2.0, 0.0, -1.0], "b": [1.5, 1.0, 0.0]}, index=["X", "Y", "Z"])
        res = simplex_ranks(z, n_draws=5000, seed=1)
        self.assertEqual(res.first_share()["X"], 1.0)
        self.assertEqual(res.median_rank("Z"), 3.0)

    def test_shares_sum_to_one_and_ranks_are_a_permutation(self):
        rng = np.random.default_rng(3)
        z = pd.DataFrame(rng.normal(size=(8, 4)), index=list("ABCDEFGH"), columns=list("pqrs"))
        res = simplex_ranks(z, n_draws=2000, seed=2)
        self.assertAlmostEqual(res.first_share().sum(), 1.0)
        self.assertTrue((np.sort(res.ranks, axis=1) == np.arange(1, 9)).all())

    def test_a_specialist_wins_only_when_its_indicator_is_weighted(self):
        z = pd.DataFrame({"a": [3.0, 0.5], "b": [-1.0, 0.5]}, index=["S", "G"])
        res = simplex_ranks(z, n_draws=20000, seed=4)
        # S wins when 3 wa - (1 - wa) > 0.5, i.e. wa > 0.375; with two indicators wa is uniform on (0, 1).
        self.assertAlmostEqual(res.first_share()["S"], 0.625, delta=0.01)
        self.assertGreater(res.weights_when_first("S")["a"], 0.6)

    def test_equal_weights_is_the_row_mean(self):
        z = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 0.8]}, index=["P", "Q"])
        self.assertEqual(equal_weight_ranking(z).index.tolist(), ["P", "Q"])


if __name__ == "__main__":
    unittest.main()
