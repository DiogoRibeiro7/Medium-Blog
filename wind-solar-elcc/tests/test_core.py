"""Tests on small fixed inputs: no downloads, no derived tables."""

from __future__ import annotations

import itertools
import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demand import design, fit, holidays  # noqa: E402
from reliability import (  # noqa: E402
    Fleet,
    elcc,
    firm_at,
    lole,
    lolp,
    sequential,
    size_fleet,
    solve_firm,
    unserved,
    year_curves,
)


def toy_net(years: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = np.arange(8760 * years)
    return 40 + 8 * np.sin(2 * np.pi * h / 8760) + 5 * np.sin(2 * np.pi * h / 24) + rng.normal(0, 2, len(h))


class ProbabilityTest(unittest.TestCase):
    def test_one_unit_by_hand(self) -> None:
        f = Fleet(1, 1.0, 0.9)
        p = lolp(np.array([0.0, 0.5, 1.0, 1.0001, 2.5]), f, 0.0)
        self.assertTrue(np.allclose(p, [0.0, 0.1, 0.1, 1.0, 1.0]))

    def test_unserved_energy_against_enumeration(self) -> None:
        f = Fleet(4, 0.7, 0.8)
        net = np.array([0.3, 1.2, 2.0, 2.9, 3.5])
        firm = 0.4
        brute = []
        for n in net:
            e = 0.0
            for up in itertools.product([0, 1], repeat=4):
                prob = np.prod([0.8 if u else 0.2 for u in up])
                e += prob * max(n - firm - 0.7 * sum(up), 0.0)
            brute.append(e)
        self.assertTrue(np.allclose(unserved(net, f, firm), brute))

    def test_more_firm_capacity_never_raises_risk(self) -> None:
        net, f = toy_net(), Fleet(110, 0.5, 0.92)
        values = [lole(net, f, x, 4) for x in np.linspace(-5, 5, 21)]
        self.assertTrue(all(a >= b for a, b in itertools.pairwise(values)))


class CapabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.net = toy_net()
        self.fleet, self.firm = size_fleet(self.net, 4, 3.0, 0.5, 0.92)

    def test_fleet_meets_the_target(self) -> None:
        self.assertAlmostEqual(lole(self.net, self.fleet, self.firm, 4), 3.0, delta=0.05)
        self.assertTrue(0 <= self.firm < self.fleet.size)

    def test_firm_resource_is_worth_its_size(self) -> None:
        self.assertAlmostEqual(elcc(self.net, np.full(len(self.net), 2.5), self.fleet, 4, 3.0), 2.5, places=3)

    def test_resource_that_never_runs_is_worth_nothing(self) -> None:
        self.assertAlmostEqual(elcc(self.net, np.zeros(len(self.net)), self.fleet, 4, 3.0), 0.0, places=3)

    def test_output_only_at_night_is_worth_little_when_risk_is_by_day(self) -> None:
        h = np.arange(len(self.net)) % 24
        night = np.where((h < 6) | (h > 21), 5.0, 0.0)
        day = np.where((h >= 4) & (h <= 8), 5.0, 0.0)  # the toy daily peak is at hour 6
        self.assertLess(elcc(self.net, night, self.fleet, 4, 3.0), elcc(self.net, day, self.fleet, 4, 3.0))

    def test_capacity_credit_per_gw_falls_as_a_variable_resource_grows(self) -> None:
        h = np.arange(len(self.net)) % 24
        shape = np.clip(np.sin(np.pi * (h - 2) / 12), 0, 1)  # output around the toy daily peak
        per_gw = [elcc(self.net, k * shape, self.fleet, 4, 3.0) / k for k in (1.0, 5.0, 10.0, 20.0)]
        self.assertTrue(all(a >= b - 1e-6 for a, b in itertools.pairwise(per_gw)))

    def test_year_curves_agree_with_direct_solution(self) -> None:
        year = np.repeat(np.arange(4), 8760)
        grid = np.linspace(-3, 3, 241)
        curve = year_curves(self.net, year, self.fleet, grid).sum(axis=0) / 4
        direct = solve_firm(self.net, self.fleet, 4, 3.0)
        self.assertAlmostEqual(firm_at(curve, grid, 3.0), direct, delta=0.03)


class SequentialTest(unittest.TestCase):
    def test_monte_carlo_matches_the_hourly_probabilities(self) -> None:
        net = toy_net(2, seed=3)
        fleet, firm = size_fleet(net, 2, 10.0, 0.5, 0.92)
        ev = sequential(net, fleet, firm, mttr=20.0, replicates=40, seed=1, years_per_pass=2)
        self.assertAlmostEqual(ev.lole, 10.0, delta=1.5)
        self.assertGreater(ev.lolf, 0)
        self.assertAlmostEqual(ev.durations.sum() / ev.years, ev.lole, places=6)


class DemandTest(unittest.TestCase):
    def test_holidays(self) -> None:
        h = holidays(range(2024, 2025))
        self.assertIn(date(2024, 11, 28), h)
        self.assertIn(date(2024, 11, 29), h)
        self.assertIn(date(2024, 5, 27), h)

    def test_fit_recovers_a_known_temperature_response(self) -> None:
        t = pd.date_range("2018-01-01", "2020-12-31 23:00", freq="h")
        rng = np.random.default_rng(7)
        doy = t.dayofyear.to_numpy()
        temp = 18 + 12 * np.sin(2 * np.pi * (doy - 110) / 365) + 6 * np.sin(2 * np.pi * (t.hour.to_numpy() - 9) / 24)
        temp = temp + rng.normal(0, 2, len(t))
        x, names, _ = design(t, temp)
        truth = np.zeros(x.shape[1])
        truth[[i for i, n in enumerate(names) if n.startswith("hour")]] = 40.0
        truth[names.index("cool24_block3")] = 1.2
        truth[names.index("heat5_block1")] = 0.8
        truth[names.index("heat0")] = 0.5
        load = x @ truth + np.where(t.year == 2020, 2.0, 0.0)
        m = fit(t, temp, load)
        self.assertAlmostEqual(m.year_effect[2020] - m.year_effect[2018], 2.0, delta=0.01)  # local vs UTC year ends
        pred = m.predict(t, temp, year=2018)
        self.assertTrue(np.allclose(pred[t.year == 2018], load[t.year == 2018], rtol=1e-3))

    def test_multiplicative_fit_recovers_a_percentage_level(self) -> None:
        t = pd.date_range("2018-01-01", "2020-12-31 23:00", freq="h")
        doy = t.dayofyear.to_numpy()
        temp = 18 + 12 * np.sin(2 * np.pi * (doy - 110) / 365) + 6 * np.sin(2 * np.pi * (t.hour.to_numpy() - 9) / 24)
        x, names, _ = design(t, temp)
        truth = np.zeros(x.shape[1])
        truth[[i for i, n in enumerate(names) if n.startswith("hour")]] = np.log(40.0)
        truth[names.index("cool24_block3")] = 0.03
        load = np.exp(x @ truth + np.where(t.year == 2020, 0.05, 0.0))
        m = fit(t, temp, load, log=True)
        self.assertAlmostEqual(m.year_effect[2020] - m.year_effect[2018], 0.05, delta=1e-3)
        self.assertTrue(np.allclose(m.predict(t, temp, year=2018)[t.year == 2018], load[t.year == 2018], rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
