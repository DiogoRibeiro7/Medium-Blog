"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import real_data as rd

HEADER = 'longitude,latitude,housing_median_age,total_rooms,total_bedrooms,population,households,median_income,median_house_value,ocean_proximity'


class TestRealData(unittest.TestCase):
    def test_pool_features_and_removed_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'housing.csv'
            path.write_text('\n'.join((HEADER, '-122.2,37.9,41,880,129,322,126,8.3,452600,NEAR BAY',
                                       '-118.3,34.1,20,1000,,500,200,3.0,200000,INLAND',
                                       '-118.3,34.1,20,1000,200,0,200,3.0,200000,INLAND'))+'\n')
            x = rd.pool(path)
        self.assertEqual(x.shape, (1, 8))
        np.testing.assert_allclose(x[0], [-122.2, 37.9, np.log(8.3), 41, np.log(880/126), np.log(129/126),
                                          np.log(322), np.log(322/126)])

    def test_region_error(self) -> None:
        a = np.array([[1., 0.], [-1., 0.], [2., 0.], [3., 0.]])
        b = np.array([[1., 0.], [-1., 0.]])
        self.assertAlmostEqual(rd.region_error(a, b), .25)


if __name__ == '__main__':
    unittest.main()
