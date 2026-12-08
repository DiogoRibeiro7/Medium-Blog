"""Checks of the event split, the clock alignment, the reference days and the estimators on synthetic data."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dtou_numbers as dn  # noqa: E402
import prep  # noqa: E402


def schedule(blocks: list[tuple[str, str, int]]) -> pd.DataFrame:
    """A 2013 schedule, Normal except for (level, start, half hours) blocks."""
    ts = pd.date_range("2013-01-01", "2014-01-01", freq="30min", inclusive="left")
    t = pd.DataFrame({"ts": ts, "level": "Normal"})
    for level, start, n in blocks:
        i = int((pd.Timestamp(start) - ts[0]) / pd.Timedelta(minutes=30))
        t.loc[i : i + n - 1, "level"] = level
    return t


class TestEvents(unittest.TestCase):
    def test_sandwich_is_constraint_management(self) -> None:
        t = schedule(
            [
                ("Low", "2013-02-05 05:00", 24),
                ("High", "2013-02-05 17:00", 12),
                ("Low", "2013-02-05 23:00", 12),
                ("High", "2013-03-01 11:00", 6),
                ("High", "2013-04-02 02:00", 6),
                ("Low", "2013-04-02 05:00", 6),
            ]
        )
        e = prep.find_events(t)
        self.assertEqual(list(e.kind), ["CM", "CM", "CM", "SF", "SF", "SF"])
        self.assertEqual(list(e.hours), [12.0, 6.0, 6.0, 3.0, 3.0, 3.0])


class TestClock(unittest.TestCase):
    def test_local_half_hours_map_to_gmt_labels(self) -> None:
        ts = pd.DatetimeIndex(["2013-01-15 17:00", "2013-07-15 17:00", "2013-03-31 01:00", "2013-03-31 02:00"])
        cols = prep.reading_columns(ts)
        label = pd.Timestamp(prep.ORIGIN) + pd.to_timedelta(cols[[0, 1, 3]] * 30, "min")
        self.assertEqual(list(label.strftime("%m-%d %H:%M")), ["01-15 17:30", "07-15 16:30", "03-31 01:30"])
        self.assertEqual(cols[2], -1)


class TestReferenceDays(unittest.TestCase):
    def test_event_days_and_other_day_types_are_excluded(self) -> None:
        t = schedule([("High", "2013-05-08 11:00", 6), ("Low", "2013-05-15 12:00", 6)])
        events = prep.find_events(t)
        grid = prep.build_grid(events)
        e = events.iloc[0]
        shifts = prep.reference_days(grid, e, np.arange(-6, 12), int(grid.t.iloc[0]))
        days = {(e.start + pd.Timedelta(days=int(s))).date() for s in shifts}
        self.assertNotIn(pd.Timestamp("2013-05-15").date(), days)  # another event in the window
        self.assertNotIn(pd.Timestamp("2013-05-11").date(), days)  # a Saturday
        self.assertNotIn(pd.Timestamp("2013-05-06").date(), days)  # a bank holiday
        self.assertIn(pd.Timestamp("2013-05-09").date(), days)


class TestEstimators(unittest.TestCase):
    def test_difference_in_differences_recovers_a_known_cut(self) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for hh, group in enumerate(["Std"] * 300 + ["ToU"] * 100):
            for event in range(5):
                ref = rng.gamma(4, 0.05)
                shock = 1.1  # every household uses 10% more on event days
                cut = 0.9 if group == "ToU" else 1.0
                rows.append((event, hh, ref * shock * cut, ref))
        he = pd.DataFrame(rows, columns=["event", "hh", "during", "during_ref"])
        households = pd.DataFrame({"hh": range(400), "group": ["Std"] * 300 + ["ToU"] * 100})
        e = dn.EventPanel(he, households, "during").estimate(np.arange(5), np.random.default_rng(1))
        self.assertAlmostEqual(e["did"], np.log(0.9), places=10)
        self.assertAlmostEqual(e["std"], np.log(1.1), places=10)
        self.assertLess(e["lo"], e["did"] + 1e-12)

    def test_arc_elasticity(self) -> None:
        # quantity unchanged: zero, and a cut of a third for a doubled price: -(2/5)/(2/3) = -0.6
        self.assertEqual(dn.arc_elasticity(0.0, 2.0, 1.0), 0.0)
        self.assertAlmostEqual(dn.arc_elasticity(np.log(2 / 3), 2.0, 1.0), -0.6)


if __name__ == "__main__":
    unittest.main()
