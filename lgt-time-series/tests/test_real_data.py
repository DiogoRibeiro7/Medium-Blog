"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import real_data as rd


class TestRealData(unittest.TestCase):
    def test_hourly_mean_and_error_floor(self) -> None:
        start = int(dt.datetime(2016, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        times = [start+900*i for i in range(16)]  # four hours at 15-minute steps
        values = [100., 110., 120., 130.]+[200.]*4+[10.]*4+[None, 300., 300., 300.]
        body = {'unix_seconds': times, 'production_types': [{'name': 'Load', 'data': values}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'x.json'
            path.write_text(json.dumps(body))
            old, rd.YEARS = rd.YEARS, range(2016, 2017)
            try:
                hourly = rd.hourly_load({'ec_power_xx_2016': path}, 'xx')
            finally:
                rd.YEARS = old
        h0 = start//3600
        self.assertEqual(hourly, {h0: 115., h0+1: 200., h0+3: 300.})  # 10 is below a quarter of the median (157.5)

    def test_weeks_stay_whole_and_split_is_reproducible(self) -> None:
        days = [dt.date(2016, 1, 4)+dt.timedelta(days=i) for i in range(7*60)]
        a, b = rd.assign_weeks(days, 11), rd.assign_weeks(days, 11)
        np.testing.assert_array_equal(a, b)
        for i in range(0, len(days), 7):
            self.assertEqual(len(set(a[i:i+7])), 1)
        self.assertEqual(set(a), {0, 1, 2, 3})
        self.assertFalse(np.array_equal(a, rd.assign_weeks(days, 23)))

    def test_weekend_share_uses_nearest_training_day(self) -> None:
        train = np.zeros((4, 24, 2))
        train[2:] += 5.
        weekend = np.array([False, False, True, True])
        x = np.concatenate((np.zeros((3, 24, 2)), np.full((1, 24, 2), 4.)))
        self.assertAlmostEqual(rd.weekend_share(x, train, weekend), .25)


if __name__ == '__main__':
    unittest.main()
