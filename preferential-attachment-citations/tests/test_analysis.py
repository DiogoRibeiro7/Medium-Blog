"""Deterministic tests for the preferential-attachment study. No network access is needed."""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402


class TestIdentifiers(unittest.TestCase):
    def test_month_from_old_style_arxiv_identifiers(self) -> None:
        self.assertEqual(A.month_from_id(9203201), 2)  # March 1992
        self.assertEqual(A.month_from_id(1001), 96)  # 0001001, January 2000
        self.assertEqual(A.month_from_id(210123), 129)  # 0210123, October 2002
        with self.assertRaises(ValueError):
            A.month_from_id(9213001)


class TestHistory(unittest.TestCase):
    def setUp(self) -> None:
        # Papers 0 and 1 appear in month 0, paper 2 in month 1. Paper 0 is cited in months 1 and 2, paper 2 in 2.
        birth = np.array([0, 0, 1])
        cited = np.array([0, 0, 2])
        when = np.array([1, 2, 2])
        self.h = A.build_history(birth, cited, when, n_months=3)

    def test_risk_set_degree_age_and_counts(self) -> None:
        rows = sorted(
            zip(
                self.h.paper.tolist(),
                self.h.month.tolist(),
                self.h.k.tolist(),
                self.h.age.tolist(),
                self.h.m.tolist(),
                strict=True,
            )
        )
        self.assertEqual(
            rows, [(0, 1, 0, 1, 1.0), (0, 2, 1, 2, 1.0), (1, 1, 0, 1, 0.0), (1, 2, 0, 2, 0.0), (2, 2, 0, 1, 1.0)]
        )

    def test_uniform_model_scores_one_over_the_number_of_candidates(self) -> None:
        fit = A.fit_model(self.h, False, False, None)
        events, exposure = A.training_exposure(fit, self.h, np.arange(3))
        total, n, _ = A.predict_loglik(fit, self.h, np.arange(3), events, exposure)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(total, -(math.log(2) + 2 * math.log(3)))


class TestFit(unittest.TestCase):
    def test_bins_are_half_open(self) -> None:
        idx = A.bin_index(np.array([0, 1, 9, 10, 11, 12, 499, 500, 10**6]), A.DEGREE_EDGES)
        edges = np.asarray(A.DEGREE_EDGES)
        for v, i in zip([0, 1, 9, 10, 11, 12, 499, 500, 10**6], idx, strict=True):
            self.assertTrue(edges[i] <= v < edges[i + 1])

    def test_fitness_draws_have_mean_one(self) -> None:
        rng = np.random.default_rng(5)
        for kind, param in (("gamma", 1.0), ("gamma", 2.0), ("lognormal", 1.0)):
            self.assertAlmostEqual(float(A.draw_fitness(kind, param, 200_000, rng).mean()), 1.0, delta=0.02)
        np.testing.assert_array_equal(A.draw_fitness("none", 0.0, 3, rng), np.ones(3))

    def test_linear_attachment_is_recovered_without_fitness_or_aging(self) -> None:
        rng = np.random.default_rng(7)
        h, _ = A.simulate(1.0, "none", 0.0, rng, tau=None, months=60, first=60, last=120)
        fit = A.fit_model(h, True, False, None)
        self.assertAlmostEqual(A.degree_slope(fit, h)["alpha"], 1.0, delta=0.1)

    def test_no_attachment_is_recovered_without_fitness_or_aging(self) -> None:
        rng = np.random.default_rng(8)
        h, _ = A.simulate(0.0, "none", 0.0, rng, tau=None, months=60, first=60, last=120)
        fit = A.fit_model(h, True, False, None)
        self.assertAlmostEqual(A.degree_slope(fit, h)["alpha"], 0.0, delta=0.1)

    def test_penalised_likelihood_never_decreases(self) -> None:
        rng = np.random.default_rng(9)
        h, _ = A.simulate(0.5, "gamma", 2.0, rng, months=40, first=30, last=60)
        fit = A.fit_model(h, True, True, 4.0, max_iter=200)
        steps = np.diff(fit.trace)
        self.assertTrue(np.all(steps >= -1e-7 * np.abs(np.array(fit.trace[1:]))))

    def test_fitness_prior_below_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            A.fit_model(A.build_history(np.array([0, 0]), np.array([0]), np.array([1]), 2), True, False, 0.5)


class TestTail(unittest.TestCase):
    def test_power_law_exponent_is_recovered_from_a_pareto_sample(self) -> None:
        rng = np.random.default_rng(10)
        # Discrete values from a continuous Pareto tail with exponent 2.5 above 10.
        x = np.floor(10 * (1 - rng.random(20_000)) ** (-1 / 1.5) + 0.5).astype(int)
        res = A.power_law_tail(x)
        self.assertAlmostEqual(res["gamma"], 2.5, delta=0.1)
        self.assertLess(res["x_min"], 60)


class TestFetch(unittest.TestCase):
    def test_fetch_accepts_only_a_pinned_digest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "source.bin"
            src.write_bytes(b"pinned bytes")
            good = hashlib.sha256(b"pinned bytes").hexdigest()
            cache = Path(d) / "cache"
            A.SOURCES["test.bin"] = {"mirrors": [{"url": src.as_uri(), "sha256": good}]}
            A.SOURCES["bad.bin"] = {"mirrors": [{"url": src.as_uri(), "sha256": "0" * 64}]}
            try:
                self.assertEqual(A.fetch("test.bin", cache), b"pinned bytes")
                with self.assertRaises(RuntimeError):
                    A.fetch("bad.bin", cache)
            finally:
                del A.SOURCES["test.bin"], A.SOURCES["bad.bin"]


if __name__ == "__main__":
    unittest.main()
