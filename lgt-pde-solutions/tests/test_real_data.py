"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import experiment as ex
import real_data as rd


class TestRealData(unittest.TestCase):
    def test_projection_recovers_basis_coefficients(self) -> None:
        theta = np.array([[-.5, .2, -.1, .05], [1., 0., .3, -.2]])
        theta_hat, share = rd.project(theta@ex.BASIS.T)
        np.testing.assert_allclose(theta_hat, theta, atol=1e-12)
        np.testing.assert_allclose(share, 1., atol=1e-12)

    def test_windows_skip_gaps_missing_and_irregular_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'logs.csv'
            lines = ['WELL;DEPTH_MD;RDEP']
            depth = 1000.
            for i in range(200):
                rdep = '' if i == 70 else '2.0'
                lines.append(f'A;{depth:.3f};{rdep}')
                depth += .152 if i != 150 else .912
            path.write_text('\n'.join(lines)+'\n')
            ids, profiles = rd.windows([path])
        # samples 0-63 qualify; 70 is missing; 71-134 qualify; the gap after 150 breaks 135-198
        self.assertEqual([round(d, 3) for _, d in ids], [1000.0, round(1000+71*.152, 3)])
        np.testing.assert_allclose(profiles, np.log(.5))


if __name__ == '__main__':
    unittest.main()
