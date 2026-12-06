"""Checks of the estimators against linearmodels and against simulated data with a known answer."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import iv_core as ic  # noqa: E402
from fetch import dst_dates, to_utc  # noqa: E402
from panels import easter, nth_weekday  # noqa: E402


def simulated(n: int = 4000, seed: int = 7, invalid: float = 0.0) -> dict[str, np.ndarray]:
    """Two endogenous regressors, three instruments, week and hour effects, a confounder shared by x1 and y."""
    rng = np.random.default_rng(seed)
    wk, hr = rng.integers(0, 80, n), rng.integers(0, 24, n)
    z = rng.normal(size=(n, 3))
    v, s = rng.normal(size=n), rng.normal(size=n)
    x1 = z @ [1.0, 0.5, 0.2] + v + 0.3 * (wk % 5)
    x2 = z @ [0.2, 0.1, 1.0] + s
    c = rng.normal(size=n)
    y = 2.0 * x1 - 1.0 * x2 + 0.5 * c + 0.8 * v + rng.normal(size=n) + 0.1 * hr + 0.5 * (wk % 7) + invalid * z[:, 1]
    return {"y": y, "x1": x1, "x2": x2, "z": z, "c": c, "wk": wk, "hr": hr}


class TestEstimators(unittest.TestCase):
    def test_absorb_matches_dummy_regression(self):
        d = simulated()
        a = ic.absorb(d["y"], [d["wk"], d["hr"]])[:, 0]
        dummies = pd.get_dummies(pd.DataFrame({"w": d["wk"], "h": d["hr"]}).astype(str), drop_first=True)
        x = np.column_stack([np.ones(len(d["y"])), dummies.to_numpy(float)])
        resid = d["y"] - x @ np.linalg.lstsq(x, d["y"], rcond=None)[0]
        np.testing.assert_allclose(a, resid, atol=1e-6)

    def test_tsls_matches_linearmodels(self):
        from linearmodels.iv import IV2SLS

        d = simulated()
        df = pd.DataFrame({"y": d["y"], "x1": d["x1"], "x2": d["x2"], "c": d["c"]})
        for j in range(3):
            df[f"z{j}"] = d["z"][:, j]
        exog = pd.concat(
            [
                pd.get_dummies(pd.Series(d["wk"]).astype(str), prefix="w").astype(float),
                pd.get_dummies(pd.Series(d["hr"]).astype(str), prefix="h", drop_first=True).astype(float),
                df[["c"]],
            ],
            axis=1,
        )
        ref = IV2SLS(df.y, exog, df[["x1", "x2"]], df[["z0", "z1", "z2"]]).fit(
            cov_type="clustered", clusters=pd.Series(d["wk"]), debiased=True
        )
        a = ic.absorb(np.column_stack([d["y"], d["x1"], d["x2"], d["z"], d["c"]]), [d["wk"], d["hr"]])
        f = ic.tsls(a[:, 0], a[:, 1:3], a[:, 3:6], w=a[:, 6:7], clusters=d["wk"], names=["x1", "x2"], k_absorbed=103)
        np.testing.assert_allclose(f.coef, ref.params[["x1", "x2"]].to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.se, ref.std_errors[["x1", "x2"]].to_numpy(), rtol=1e-6)
        diag = ref.first_stage.diagnostics
        for nm in ("x1", "x2"):
            self.assertAlmostEqual(f.first_stage_f[nm], diag.loc[nm, "f.stat"] / 3, delta=1e-6 * diag.loc[nm, "f.stat"])

    def test_hansen_j_matches_linearmodels_and_flags_an_invalid_instrument(self):
        from linearmodels.iv import IVGMM

        for invalid, reject in ((0.0, False), (0.4, True)):
            d = simulated(invalid=invalid)
            a = ic.absorb(np.column_stack([d["y"], d["x1"], d["x2"], d["z"]]), [d["wk"]])
            f = ic.tsls(a[:, 0], a[:, 1:3], a[:, 3:6], clusters=d["wk"])
            df = pd.DataFrame(a, columns=["y", "x1", "x2", "z0", "z1", "z2"])
            ref = IVGMM(df.y, None, df[["x1", "x2"]], df[["z0", "z1", "z2"]], weight_type="clustered", clusters=d["wk"])
            j = ref.fit(cov_type="clustered", clusters=d["wk"], iter_limit=2).j_stat.stat
            self.assertAlmostEqual(f.j_stat, j, delta=1e-6 * max(1.0, j))
            self.assertEqual(f.j_pvalue < 0.01, reject)

    def test_iv_recovers_the_effect_that_ols_misses(self):
        """Output held back when prices are low (curtailment) biases OLS towards zero; weather does not."""
        rng = np.random.default_rng(3)
        n = 20000
        weather = rng.gamma(2.0, 1.0, n)
        available = 3.0 * weather + rng.normal(size=n)
        shock = rng.normal(scale=6.0, size=n)
        cheap = 40.0 - 2.0 * available + shock < 30  # hours that would clear cheaply lose output
        wind = np.maximum(available - np.where(cheap, rng.uniform(0, 8, n), 0.0), 0.0)
        price = 40.0 - 2.0 * wind + shock
        o = ic.ols(price - price.mean(), wind - wind.mean())
        v = ic.tsls(price - price.mean(), wind - wind.mean(), weather - weather.mean())
        self.assertGreater(o.coef[0], -1.8)
        self.assertAlmostEqual(v.coef[0], -2.0, delta=4 * v.se[0])


class TestHelpers(unittest.TestCase):
    def test_power_curve(self):
        v = np.array([0.0, 2.9, 3.0, 7.5, 12.0, 20.0, 25.0, 30.0])
        p = ic.power_curve(v)
        np.testing.assert_allclose(p[[0, 1, 2, 6, 7]], 0.0)
        np.testing.assert_allclose(p[[4, 5]], 1.0)
        self.assertTrue(0 < p[3] < 1)
        grid = np.linspace(3, 12, 50)
        self.assertTrue(np.all(np.diff(ic.power_curve(grid)) > 0))

    def test_calendar_rules(self):
        self.assertEqual(easter(2019), date(2019, 4, 21))
        self.assertEqual(easter(2024), date(2024, 3, 31))
        self.assertEqual(easter(2025), date(2025, 4, 20))
        self.assertEqual(nth_weekday(2024, 11, 3, 4), date(2024, 11, 28))  # Thanksgiving
        self.assertEqual(nth_weekday(2024, 5, 0, -1), date(2024, 5, 27))  # Memorial Day
        self.assertEqual(dst_dates(range(2024, 2025)), {date(2024, 3, 10), date(2024, 11, 3)})

    def test_central_time_to_utc(self):
        got = to_utc(pd.Series(pd.to_datetime(["2020-01-01", "2020-07-01"])), pd.Series([1, 24]))
        self.assertEqual(list(got), [pd.Timestamp("2020-01-01 06:00"), pd.Timestamp("2020-07-02 04:00")])


if __name__ == "__main__":
    unittest.main()
