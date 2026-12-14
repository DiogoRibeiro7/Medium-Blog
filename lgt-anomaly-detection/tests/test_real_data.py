"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import unittest

import numpy as np

import experiment as ex
import real_data as rd


class TestRealData(unittest.TestCase):
    def test_blocks_standardise_on_warmup_and_drop_mixed_blocks(self) -> None:
        n = rd.WARMUP+5*ex.LENGTH
        x = np.random.default_rng(3).normal(10., 2., size=(n, 3))
        label = np.zeros(n)
        label[rd.WARMUP+ex.LENGTH+8:rd.WARMUP+3*ex.LENGTH] = 1  # block 1 mixed, block 2 anomalous
        run = rd.blocks('valve1/0', 'valve1', x, label)
        self.assertEqual((len(run.normal), len(run.anomalous)), (3, 1))
        ref = x[:rd.WARMUP]
        np.testing.assert_allclose(run.anomalous[0], (x[rd.WARMUP+2*ex.LENGTH:rd.WARMUP+3*ex.LENGTH]-ref.mean(axis=0))/ref.std(axis=0))

    def test_detectors_fit_and_score_standardised_blocks(self) -> None:
        rng = np.random.default_rng(4)
        normal = rng.normal(size=(120, ex.LENGTH, 3))
        model = ex.Detector.fit(normal, 11)
        s = model.scores(rng.normal(size=(7, ex.LENGTH, 3)))
        self.assertEqual(s.shape, (7, len(ex.METHODS)))
        self.assertTrue(np.isfinite(s).all())


if __name__ == '__main__':
    unittest.main()
