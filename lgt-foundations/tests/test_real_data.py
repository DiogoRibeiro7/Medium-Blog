"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import unittest

import numpy as np

import real_data as rd


class TestRealData(unittest.TestCase):
    def test_split_sizes_and_disjointness(self) -> None:
        x = np.arange(272*2, dtype=float).reshape(272, 2)
        parts = rd.split(x, 0, 11)
        self.assertEqual([len(p) for p in parts], [108, 54, 54, 56])
        rows = np.concatenate([p[:, 0] for p in parts])
        self.assertEqual(len(np.unique(rows)), 272)

    def test_zero_steps_eligible_when_source_matches(self) -> None:
        rng = np.random.default_rng(5)
        train, val = rng.normal(size=(200, 2)), rng.normal(size=(200, 2))
        source, probe, noise = (rng.normal(size=(150, 2)) for _ in range(3))
        out, steps, score = rd.fit_real(train, val, source, probe, noise, 1)
        self.assertEqual(out.shape, (150, 2))
        self.assertGreaterEqual(steps, 0)
        self.assertTrue(np.isfinite(score))

    def test_kde_sample_adds_noise_to_training_rows(self) -> None:
        train = np.zeros((10, 2))
        draws = rd.kde_sample(train, np.random.default_rng(1), 5000, .2)
        self.assertAlmostEqual(float(draws.std()), .2, delta=.01)


if __name__ == '__main__':
    unittest.main()
