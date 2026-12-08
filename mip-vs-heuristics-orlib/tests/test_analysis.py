"""Checks of the parsers, the heuristics and the solver wrapper on small synthetic instances solved by enumeration.

Run from the article folder: python -m unittest discover -s tests -v
No test needs the network or the cached data.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402
import check_output  # noqa: E402


def random_scp(rng: np.random.Generator, m: int = 8, n: int = 12) -> A.SetCover:
    dense = (rng.random((m, n)) < 0.35).astype(float)
    for i in range(m):  # every row coverable
        dense[i, rng.integers(n)] = 1.0
    cost = rng.integers(1, 20, n).astype(float)
    return A.SetCover("t", cost, sp.csc_matrix(dense), best=float("nan"))


def brute_scp(inst: A.SetCover) -> float:
    a = inst.a.toarray()
    best = np.inf
    for mask in itertools.product([0, 1], repeat=a.shape[1]):
        x = np.array(mask, bool)
        if np.all(a[:, x].sum(axis=1) >= 1):
            best = min(best, inst.cost[x].sum())
    return float(best)


def random_ufl(rng: np.random.Generator, m: int = 6, n: int = 10) -> A.Facility:
    return A.Facility("t", rng.integers(5, 40, m).astype(float), rng.integers(1, 30, (m, n)).astype(float), np.nan)


def brute_ufl(inst: A.Facility) -> float:
    m = len(inst.fixed)
    best = np.inf
    for mask in itertools.product([0, 1], repeat=m):
        y = np.array(mask, bool)
        if y.any():
            best = min(best, A.ufl_cost(inst, y))
    return float(best)


def random_gap(rng: np.random.Generator, m: int = 3, n: int = 7) -> A.Assignment:
    cost = rng.integers(5, 30, (m, n)).astype(float)
    weight = rng.integers(3, 15, (m, n)).astype(float)
    cap = np.full(m, np.ceil(0.9 * weight.sum() / m))
    return A.Assignment("t", cost, weight, cap, np.nan, np.nan)


def brute_gap(inst: A.Assignment) -> float:
    m, n = inst.cost.shape
    best = np.inf
    for assign in itertools.product(range(m), repeat=n):
        x = np.array(assign)
        if A.gap_feasible(inst, x):
            best = min(best, A.gap_value(inst, x))
    return float(best)


class TestParsers(unittest.TestCase):
    def test_set_covering_format(self) -> None:
        text = "3 4\n2 3 1 4\n2 1 2\n1 3\n2 2 4\n"
        cost, a = A.parse_scp(text)
        np.testing.assert_array_equal(cost, [2, 3, 1, 4])
        np.testing.assert_array_equal(a.toarray(), [[1, 1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]])

    def test_facility_format_ignores_capacities(self) -> None:
        text = "2 3\ncapacity 10.5\n7 20\n4\n1 2\n5\n3 4\n6\n5 6\n"
        fixed, cost = A.parse_ufl(text)
        np.testing.assert_array_equal(fixed, [10.5, 20])
        np.testing.assert_array_equal(cost, [[1, 3, 5], [2, 4, 6]])
        self.assertEqual(A.ufl_value(fixed, cost, np.array([0, 0, 1])), 10.5 + 20 + 1 + 3 + 6)

    def test_assignment_format_reads_every_problem(self) -> None:
        text = "2\n1 2\n3 4\n1 1\n5\n2 1\n1\n2\n1\n1\n9 9\n"
        problems = A.parse_gap(text)
        self.assertEqual(len(problems), 2)
        np.testing.assert_array_equal(problems[0][0], [[3, 4]])
        np.testing.assert_array_equal(problems[1][2], [9, 9])


class TestSetCovering(unittest.TestCase):
    def test_heuristics_give_covers_and_the_bound_is_below_the_optimum(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(5):
            inst = random_scp(rng)
            opt = brute_scp(inst)
            g = A.scp_greedy(inst)
            x, lb, trace = A.scp_lagrangian(inst, iterations=200)
            for sol in (g, x):
                self.assertTrue(np.all(inst.a[:, sol].sum(axis=1) >= 1))
            self.assertGreaterEqual(inst.cost[g].sum(), opt)
            self.assertLessEqual(inst.cost[x].sum(), inst.cost[g].sum())
            self.assertLessEqual(lb, opt + 1e-6)
            self.assertTrue(all(b >= c for b, c in zip(trace, trace[1:], strict=False)))

    def test_solver_matches_enumeration(self) -> None:
        rng = np.random.default_rng(2)
        inst = random_scp(rng)
        model = A.scp_model(inst)
        mip = A.solve_mip(model)
        self.assertEqual(mip["status"], "Optimal")
        self.assertAlmostEqual(mip["value"], brute_scp(inst))
        self.assertLessEqual(A.solve_lp(model)["lp_bound"], mip["value"] + 1e-6)

    def test_greedy_respects_chvatal_bound(self) -> None:
        self.assertAlmostEqual(A.harmonic(1), 1.0)
        self.assertAlmostEqual(A.harmonic(3), 11 / 6)
        rng = np.random.default_rng(3)
        for _ in range(5):
            inst = random_scp(rng)
            g = A.scp_greedy(inst)
            lp = A.solve_lp(A.scp_model(inst))["lp_bound"]
            d = int(np.diff(inst.a.indptr).max())
            self.assertLessEqual(inst.cost[g].sum(), A.harmonic(d) * lp + 1e-6)


class TestFacilityLocation(unittest.TestCase):
    def test_local_search_does_not_worsen_and_solver_is_exact(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(5):
            inst = random_ufl(rng)
            opt = brute_ufl(inst)
            g = A.ufl_add(inst)
            x, _ = A.ufl_local_search(inst, g)
            self.assertGreaterEqual(A.ufl_cost(inst, g), opt - 1e-9)
            self.assertLessEqual(A.ufl_cost(inst, x), A.ufl_cost(inst, g) + 1e-9)
            self.assertAlmostEqual(A.solve_mip(A.ufl_model(inst))["value"], opt)


class TestAssignment(unittest.TestCase):
    def test_heuristics_stay_feasible_and_solver_is_exact(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(4):
            inst = random_gap(rng)
            opt = brute_gap(inst)
            g = A.gap_greedy(inst)
            if g is None:
                continue
            x, _ = A.gap_local_search(inst, g)
            self.assertTrue(A.gap_feasible(inst, g) and A.gap_feasible(inst, x))
            self.assertLessEqual(A.gap_value(inst, x), A.gap_value(inst, g))
            self.assertGreaterEqual(A.gap_value(inst, x), opt)
            self.assertAlmostEqual(A.solve_mip(A.gap_model(inst))["value"], opt)


class TestReport(unittest.TestCase):
    def test_incumbent_and_nodes_to_reach(self) -> None:
        mip = {"improving": [{"nodes": 0, "value": 10.0}, {"nodes": 5, "value": 8.0}, {"nodes": 50, "value": 7.0}]}
        self.assertEqual(A.incumbent_at(mip, 1), 10.0)
        self.assertEqual(A.incumbent_at(mip, 60), 7.0)
        self.assertEqual(A.nodes_to_reach(mip, 8.0), 5)
        self.assertIsNone(A.nodes_to_reach(mip, 6.0))


class TestFetch(unittest.TestCase):
    def test_mirror_and_digest(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        good = b"1 2\n3 4\n"
        (tmp / "good").write_bytes(good)
        (tmp / "bad").write_bytes(b"1 2\n3 5\n")
        spec = {
            "files": [
                {
                    "path": "f.txt",
                    "url": (tmp / "bad").as_uri(),
                    "mirrors": [(tmp / "good").as_uri()],
                    "bytes": len(good),
                    "sha256": hashlib.sha256(good).hexdigest(),
                }
            ]
        }
        contract = tmp / "c.json"
        contract.write_text(json.dumps(spec))
        self.assertEqual(A.fetch("f.txt", tmp / "cache", contract), good)
        spec["files"][0]["mirrors"] = []
        contract.write_text(json.dumps(spec))
        with self.assertRaises(RuntimeError):
            A.fetch("f.txt", tmp / "cache2", contract)

    def test_tolerances(self) -> None:
        self.assertEqual(check_output.compare(["gap 1.23"], ["gap 1.24"]), [])
        self.assertTrue(check_output.compare(["gap 1.23"], ["gap 1.53"]))


if __name__ == "__main__":
    unittest.main()
