"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import unittest

import numpy as np

import experiment as ex
import real_data as rd


class TestRealData(unittest.TestCase):
    def test_group_slices_fit_in_the_pool(self) -> None:
        block = ex.BLOCKS*ex.BLOCK_N
        need = ex.N+ex.N_VAL+ex.N_TEST+ex.RELEASE+4*block+ex.N_PROBE
        self.assertEqual(need, 4864)
        self.assertLess(need, 20433)

    def test_region_error_is_symmetric(self) -> None:
        a = np.array([[1., 0.], [-1., 0.]])
        b = np.array([[1., 0.], [1., 0.], [-1., 0.], [2., 0.]])
        self.assertAlmostEqual(rd.region_error(a, b), rd.region_error(b, a))


if __name__ == '__main__':
    unittest.main()
