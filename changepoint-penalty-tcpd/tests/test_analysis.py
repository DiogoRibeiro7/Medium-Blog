"""Tests on small synthetic series: metrics against the benchmark's own examples, searches against brute force."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analysis as a  # noqa: E402
import check_output  # noqa: E402


def brute_force(cost: a.GaussianCost, beta: float) -> list[int]:
    """Every segmentation of a short series, the cheapest one."""
    n, ms = cost.n, cost.minseg
    best, best_cps = math.inf, []
    for k in range(0, n):
        for cps in itertools.combinations(range(1, n), k):
            b = [0, *cps, n]
            if any(j - i < ms for i, j in zip(b[:-1], b[1:], strict=True)):
                continue
            total = sum(float(cost(i, j)) for i, j in zip(b[:-1], b[1:], strict=True)) + beta * k
            if total < best - 1e-12:
                best, best_cps = total, list(cps)
    return best_cps


class TestMetrics(unittest.TestCase):
    """The examples in the docstrings of TCPDBench's metrics.py."""

    def test_f1(self):
        self.assertAlmostEqual(a.f1_score([[10, 20], [11, 20], [10], [0, 5]], [10, 20]), 1.0)
        self.assertAlmostEqual(a.f1_score([[], [10], [50]], [10]), 0.9090909090909091)
        self.assertAlmostEqual(a.f1_score([[], [10], [50]], []), 0.8)

    def test_covering(self):
        self.assertAlmostEqual(a.covering([[10, 20], [10], [0, 5]], [10, 20], 45), 0.7962962962962963)
        self.assertAlmostEqual(a.covering([[], [10], [40]], [10], 45), 0.7954144620811286)
        self.assertAlmostEqual(a.covering([[], [10], [40]], [], 45), 0.8189300411522634)

    def test_true_positives_no_double_counting(self):
        self.assertEqual(a.true_positives({1, 10, 20, 23}, {1, 3, 5, 8, 20}), {1, 10, 20})


class TestSearch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = np.r_[rng.normal(0, 1, 5), rng.normal(3, 1, 4), rng.normal(-1, 2, 4)][:, None]

    def test_exact_search_is_optimal(self):
        for kind, mbic in (("mean", False), ("mean", True), ("meanvar", False), ("meanvar", True)):
            cost = a.GaussianCost(self.x, kind, None, mbic)
            for beta in (0.5, 3.0, 8.0):
                with self.subTest(kind=kind, mbic=mbic, beta=beta):
                    self.assertEqual(a.exact_search(cost, beta), brute_force(cost, beta))

    def test_binary_segmentation_first_split_is_best_single_split(self):
        cost = a.GaussianCost(self.x, "mean")
        order, gains = a.binseg_path(cost)
        n = cost.n
        single = max(range(1, n), key=lambda t: float(cost(0, n) - cost(0, t) - cost(t, n)))
        self.assertEqual(order[0], single)
        self.assertAlmostEqual(gains[0], float(cost(0, n) - cost(0, single) - cost(single, n)))
        self.assertEqual(a.binseg_at((order, gains), gains[0] + 1e-9), [])
        self.assertEqual(a.binseg_at((order, gains), -math.inf), sorted(order))

    def test_cost_matches_the_definition(self):
        x = self.x[:, 0]
        cost = a.GaussianCost(self.x, "meanvar")
        seg = x[2:9]
        v = seg.var()
        self.assertAlmostEqual(float(cost(2, 9)), 7 * (math.log(2 * math.pi) + math.log(v) + 1))
        cost = a.GaussianCost(self.x, "mean", np.array([2.0]))
        self.assertAlmostEqual(float(cost(2, 9)), ((seg - seg.mean()) ** 2).sum() / 4)

    def test_penalties_follow_changepoint(self):
        n = 100
        self.assertAlmostEqual(a.rule_penalty("BIC", 1, n), 2 * math.log(n))
        self.assertAlmostEqual(a.rule_penalty("MBIC", 1, n), 3 * math.log(n))
        self.assertAlmostEqual(a.rule_penalty("AIC", 2, n), 6)
        self.assertAlmostEqual(a.rule_penalty("HQ", 2, n), 6 * math.log(math.log(n)))


class TestNoiseScales(unittest.TestCase):
    def test_robust_and_longrun_scales(self):
        rng = np.random.default_rng(3)
        iid = rng.standard_normal(20_000)[:, None]
        self.assertAlmostEqual(float(a.robust_scale(iid)[0]), 1.0, delta=0.03)
        self.assertAlmostEqual(float(a.longrun_scale(iid)[0]), 1.0, delta=0.06)
        phi = 0.5
        z = rng.standard_normal(20_000) * math.sqrt(1 - phi**2)
        e = np.empty_like(z)
        e[0] = 0.0
        for t in range(1, z.size):
            e[t] = phi * e[t - 1] + z[t]
        self.assertAlmostEqual(float(a.longrun_scale(e[:, None])[0]) ** 2, (1 + phi) / (1 - phi), delta=0.25)

    def test_simulation_has_the_stated_changes(self):
        x, cps = a.simulate(np.random.default_rng(0), "iid")
        self.assertEqual(len(cps), a.SIM_CHANGES)
        self.assertTrue(np.all(np.diff([0, *cps, a.SIM_N]) >= 40))
        self.assertEqual(x.shape, (a.SIM_N, 1))


class TestData(unittest.TestCase):
    def test_fetch_and_parse(self):
        series = {"name": "toy", "n_obs": 4, "series": [{"raw": [1.0, None, 3.0, 4.0]}]}
        files = {
            "annotations.json": json.dumps({"toy": {"6": [2], "8": []}}).encode(),
            "datasets/toy/toy.json": json.dumps(series).encode(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            specs = []
            for path, body in files.items():
                src = Path(tmp) / path.replace("/", "_")
                src.write_bytes(body)
                specs.append(
                    {"path": path, "url": src.as_uri(), "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                )
            contract = Path(tmp) / "contract.json"
            contract.write_text(json.dumps({"files": specs}))
            got = a.fetch(Path(tmp) / "cache", contract)
            s = a.load_all(got)[0]
            self.assertEqual((s.name, s.imputed, s.annotations), ("toy", 1, [[2], []]))
            self.assertAlmostEqual(float(s.x.std(ddof=1)), 1.0)
            specs[0]["sha256"] = "0" * 64
            contract.write_text(json.dumps({"files": specs}))
            with self.assertRaises(RuntimeError):
                a.fetch(Path(tmp) / "cache2", contract)


class TestCheckOutput(unittest.TestCase):
    def test_tolerances(self):
        self.assertEqual(check_output.compare(["F1 0.415, changes 38"], ["F1 0.420, changes 39"]), [])
        self.assertTrue(check_output.compare(["F1 0.415"], ["F1 0.465"]))
        self.assertTrue(check_output.compare(["exact"], ["binseg"]))


if __name__ == "__main__":
    unittest.main()
