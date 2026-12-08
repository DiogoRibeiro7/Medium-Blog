"""Checks of engel_core on constructed data whose answers are known."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engel_core import (  # noqa: E402
    annual_minimum_wage,
    cash_shares,
    decompose,
    engel_fit,
    load_ameco_series,
    ols,
    purchasing_power_change,
    purchasing_power_path,
    real_spending,
    spearman,
)
from jsonstat import read_jsonstat  # noqa: E402


class TestOLS(unittest.TestCase):
    def test_recovers_coefficients_without_noise(self) -> None:
        rng = np.random.default_rng(1)
        X = np.column_stack([np.ones(40), rng.normal(size=40), rng.normal(size=40)])
        y = X @ np.array([0.5, -0.12, 0.03])
        fit = ols(X, y, ["const", "a", "b"], groups=np.repeat(np.arange(8), 5))
        np.testing.assert_allclose(fit.beta, [0.5, -0.12, 0.03], atol=1e-12)
        self.assertAlmostEqual(fit.r2, 1.0)

    def test_one_row_per_cluster_is_hc1(self) -> None:
        rng = np.random.default_rng(2)
        n = 30
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = 1.0 + 2.0 * X[:, 1] + rng.normal(size=n)
        fit = ols(X, y, ["const", "x"])
        e = fit.resid
        bread = np.linalg.inv(X.T @ X)
        hc1 = bread @ (X.T * e**2) @ X @ bread * n / (n - 2)
        np.testing.assert_allclose(fit.se, np.sqrt(np.diag(hc1)), rtol=1e-10)


def panel(slope: float, shifts: dict[int, float], levels: dict[str, float]) -> pd.DataFrame:
    """Cells that lie exactly on w = 0.6 + level(country) + shift(wave) + slope ln x."""
    rows = []
    for c, lev in levels.items():
        for t, a in shifts.items():
            for q, lnx in enumerate([8.5, 8.9, 9.2, 9.5, 9.9]):
                lnx = lnx + 0.01 * (ord(c[0]) % 7) + 0.03 * (t - 2005) / 5
                rows.append({"geo": c, "time": t, "fifth": f"QU{q + 1}", "lnx": lnx, "food": 0.6 + lev + a + slope * lnx})
    return pd.DataFrame(rows)


class TestEngelFit(unittest.TestCase):
    def test_recovers_slope_shifts_and_levels(self) -> None:
        shifts = {2005: 0.0, 2010: -0.01, 2015: -0.02, 2020: -0.025}
        levels = {"AA": 0.0, "BB": 0.04, "CC": -0.03}
        fit = engel_fit(panel(-0.08, shifts, levels), "food")
        self.assertAlmostEqual(fit.slope, -0.08, places=10)
        for t, a in shifts.items():
            self.assertAlmostEqual(fit.waves[t], a, places=10)
        self.assertAlmostEqual(fit.levels["BB"], 0.04, places=10)
        self.assertEqual(fit.countries, 3)

    def test_base_wave_can_be_chosen(self) -> None:
        shifts = {2005: 0.0, 2010: 0.01, 2015: 0.03}
        fit = engel_fit(panel(-0.05, shifts, {"AA": 0.0, "BB": 0.02}), "food", base=2010)
        self.assertAlmostEqual(fit.waves[2015], 0.02, places=10)
        self.assertAlmostEqual(fit.waves[2005], -0.01, places=10)

    def test_decomposition_adds_up(self) -> None:
        fit = engel_fit(panel(-0.1, {2005: 0.0, 2020: 0.05}, {"AA": 0.0, "BB": 0.01}), "food")
        parts = decompose(0.30, 0.22, 8.7, 9.0, fit, 2005, 2020)
        self.assertAlmostEqual(parts["along"] + parts["shift"] + parts["rest"], parts["change"], places=12)
        self.assertAlmostEqual(parts["along"], -0.1 * 0.3, places=10)
        self.assertAlmostEqual(parts["shift"], 0.05, places=10)


class TestShares(unittest.TestCase):
    def test_cash_shares_remove_imputed_rent(self) -> None:
        row = {"CP01": 200.0, "CP04": 300.0, "CP041": 50.0, "CP042": 200.0, "CP045": 40.0, "CP07": 100.0, "CP08": 30.0}
        out = cash_shares(pd.DataFrame([row])).iloc[0]
        self.assertAlmostEqual(out["cash_total"], 800.0)
        self.assertAlmostEqual(out["food"], 0.25)
        self.assertAlmostEqual(out["housing"], 0.125)
        self.assertAlmostEqual(out["housing_ex_energy"], 0.075)
        self.assertAlmostEqual(out["rent"], 50 / 800)

    def test_missing_imputed_rent_gives_no_cash_share(self) -> None:
        row = {"CP01": 200.0, "CP04": 300.0, "CP041": 50.0, "CP042": np.nan, "CP045": 40.0, "CP07": 100.0, "CP08": 30.0}
        out = cash_shares(pd.DataFrame([row])).iloc[0]
        self.assertTrue(np.isnan(out["food"]))
        self.assertTrue(np.isnan(out["housing"]))

    def test_real_spending_at_base_year(self) -> None:
        cells = pd.DataFrame({"time": [2015, 2020], "pps_ae": [10000.0, 10000.0], "cash_total": [800.0, 800.0]})
        deflator = pd.Series({2015: 90.0, 2020: 100.0})
        x = real_spending(cells, deflator)
        self.assertAlmostEqual(x.iloc[1], 8000.0)
        self.assertAlmostEqual(x.iloc[0], 8000.0 / 0.9)


class TestHelpers(unittest.TestCase):
    def test_spearman(self) -> None:
        a = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
        self.assertAlmostEqual(spearman(a, a**3), 1.0)
        self.assertAlmostEqual(spearman(a, -a), -1.0)

    def test_ameco_reader(self) -> None:
        text = "CODE;COUNTRY;SUB-CHAPTER;TITLE;UNIT;1999;2000;\nX.1;A;B;C;D;70.5;NA;\nEU27.3.1.0.0.PCPH;EU;s;t;u;70.34;72.0;\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ameco0.zip"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("AMECO1.TXT", text.encode("latin-1"))
            path.write_bytes(buf.getvalue())
            s = load_ameco_series(path, "EU27.3.1.0.0.PCPH")
        self.assertEqual(list(s.index), [1999, 2000])
        self.assertAlmostEqual(s[1999], 70.34)


class TestWagesAgainstPrices(unittest.TestCase):
    def test_minimum_wage_needs_both_halves(self) -> None:
        halves = pd.DataFrame(
            {
                "geo": ["PT", "PT", "PT", "ES"],
                "time": ["2020-S1", "2020-S2", "2021-S1", "2020-S1"],
                "value": [740.0, 760.0, 776.0, 1108.0],
            }
        )
        m = annual_minimum_wage(halves)
        self.assertEqual(list(m.index), [("PT", 2020)])
        self.assertAlmostEqual(m[("PT", 2020)], 750.0)

    def test_change_is_wage_growth_over_price_growth(self) -> None:
        wage = pd.Series({2010: 1000.0, 2023: 1300.0})
        price = pd.Series({2010: 100.0, 2023: 125.0})
        self.assertAlmostEqual(purchasing_power_change(wage, price, 2010, 2023), 1.3 / 1.25 - 1.0)
        # The price index base does not matter, only its growth.
        self.assertAlmostEqual(purchasing_power_change(wage, price * 0.37, 2010, 2023), 1.3 / 1.25 - 1.0)

    def test_change_is_missing_when_a_year_is_missing(self) -> None:
        wage = pd.Series({2010: 1000.0, 2023: np.nan})
        price = pd.Series({2010: 100.0, 2023: 125.0})
        self.assertTrue(np.isnan(purchasing_power_change(wage, price, 2010, 2023)))
        self.assertTrue(np.isnan(purchasing_power_change(wage, price, 2009, 2023)))

    def test_path_starts_at_one_hundred(self) -> None:
        wage = pd.Series({2000: 10.0, 2001: 11.0, 2002: 12.1})
        price = pd.Series({2000: 1.0, 2001: 1.0, 2002: 1.21})
        path = purchasing_power_path(wage, price, 2000, [2000, 2001, 2002])
        np.testing.assert_allclose(path.to_numpy(), [100.0, 110.0, 100.0])

    def test_half_years_stay_text(self) -> None:
        doc = {
            "id": ["geo", "time"],
            "size": [1, 2],
            "dimension": {
                "geo": {"category": {"index": {"PT": 0}}},
                "time": {"category": {"index": {"2020-S1": 0, "2020-S2": 1}}},
            },
            "value": {"0": 740, "1": 760},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mw.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            df = read_jsonstat(path)
        self.assertEqual(list(df["time"]), ["2020-S1", "2020-S2"])


if __name__ == "__main__":
    unittest.main()
