"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import experiment as ex
import real_data as rd


class TestRealData(unittest.TestCase):
    def test_standardise_uses_the_reference_only(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.normal(3., 2., size=(2, rd.LENGTH, 2))
        w[:, ex.REF:] += 100.
        z = rd.standardise(w)
        np.testing.assert_allclose(z[:, :ex.REF].mean(axis=1), 0., atol=1e-12)
        np.testing.assert_allclose(z[:, :ex.REF].std(axis=1), 1., atol=1e-12)
        self.assertTrue(np.all(z[:, ex.REF:].mean(axis=1) > 10))

    def test_read_finds_first_change_point_and_day(self) -> None:
        header = 'datetime;Accelerometer1RMS;Accelerometer2RMS;Current;anomaly;changepoint'
        rows = [f'2020-03-09 10:{i:02d}:00;{i};{2*i};0;{int(i >= 3)};{int(i in (3, 5))}' for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'r.csv'
            path.write_text('\n'.join([header, *rows])+'\n')
            run = rd.read('valve1/0', path)
        self.assertEqual((run.change, run.day), (3, '2020-03-09'))
        np.testing.assert_array_equal(run.x[:, 1], 2*np.arange(6))

    def test_design_and_scores_on_a_null_recording(self) -> None:
        free = np.random.default_rng(2).normal(size=(rd.DESIGN_END+3*rd.LENGTH, 2))
        d = rd.design(free)
        self.assertEqual(d.landmarks.shape, (ex.RANK, 4))
        s = rd.score(rd.windows(free, [rd.DESIGN_END, rd.DESIGN_END+rd.LENGTH]), d)
        self.assertEqual(s.shape, (2, len(ex.TIMES), len(ex.METHODS)))
        self.assertTrue(np.isfinite(s).all())

    def test_summary_relabels_groups(self) -> None:
        t = np.array([[ex.H+1]*len(ex.METHODS), [ex.CP+4]*len(ex.METHODS)])
        rows = rd.summary(t, 'change', 'valve1', np.ones(len(ex.METHODS)))
        self.assertEqual({r['group'] for r in rows}, {'valve1'})
        self.assertTrue(all('rho' not in r and r['early'] == 0 and r['alarms'] == 1 for r in rows))


if __name__ == '__main__':
    unittest.main()
