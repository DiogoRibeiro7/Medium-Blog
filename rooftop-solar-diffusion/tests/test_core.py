"""The curves, the forecasts and the readers on data built for the purpose."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data  # noqa: E402
import diffusion as dif  # noqa: E402
from fetch import zip5  # noqa: E402


def bass_years(m: float, p: float, q: float, years: int) -> np.ndarray:
    return np.diff(dif.bass_cumulative(np.arange(years + 1.0), m, p, q))


class Curves(unittest.TestCase):
    def test_bass_recovers_its_parameters(self) -> None:
        f = dif.fit("bass", bass_years(1e6, 0.003, 0.45, 26))
        self.assertAlmostEqual(f.params["m"] / 1e6, 1.0, places=3)
        self.assertAlmostEqual(f.params["p"], 0.003, places=5)
        self.assertAlmostEqual(f.params["q"], 0.45, places=4)
        self.assertFalse(f.at_cap or f.at_floor)
        self.assertAlmostEqual(dif.peak_year(f), np.log(0.45 / 0.003) / 0.453, places=2)

    def test_early_growth_leaves_the_ceiling_unbounded(self) -> None:
        f = dif.fit("bass", 100 * 1.4 ** np.arange(10))
        self.assertTrue(f.at_cap)

    def test_a_flat_price_adds_nothing_to_bass(self) -> None:
        y = bass_years(5e5, 0.002, 0.5, 20)
        g = dif.fit_gbm(y, np.full(20, 4.0))
        b = dif.fit("bass", y)
        self.assertLess(g.sse, 1e-6 * max(b.sse, 1.0) + 1.0)
        self.assertAlmostEqual(g.params["m"] / 5e5, 1.0, places=3)

    def test_two_waves_find_the_second_launch(self) -> None:
        y = bass_years(4e5, 0.003, 0.6, 26) + np.concatenate([np.zeros(15), bass_years(9e5, 0.004, 0.9, 11)])
        best = min(range(10, 20), key=lambda t: dif.fit_two_waves(y, t).sse)
        self.assertEqual(best, 15)
        f = dif.fit_two_waves(y, 15)
        self.assertLess(f.sse, 1e-3 * dif.fit("bass", y).sse)

    def test_forecasts_use_only_the_years_before_the_cutoff(self) -> None:
        y = bass_years(1e6, 0.003, 0.45, 20)
        z = y.copy()
        z[15:] *= 3  # change the future
        _, fa = dif.rolling(y, 15, 3, curves=("bass",))
        _, fb = dif.rolling(z, 15, 3, curves=("bass",))
        pa = [r["pred"] for r in fa if r["cutoff"] == 15]
        pb = [r["pred"] for r in fb if r["cutoff"] == 15]
        self.assertEqual(pa, pb)
        naive = [r for r in fa if r["cutoff"] == 15 and r["model"] == "naive"]
        self.assertTrue(all(r["pred"] == y[14] for r in naive))

    def test_bic_charges_for_parameters(self) -> None:
        f = dif.fit("bass", bass_years(1e6, 0.003, 0.45, 26) + 50 * np.sin(np.arange(26)))
        self.assertAlmostEqual(dif.bic(f, 7) - dif.bic(f, 3), 4 * np.log(26))


def workbook(label: str) -> bytes:
    rows = [
        ["Utility Characteristics", "", "", "Photovoltaic", "", "", "", "", ""],
        ["", "", "", "Capacity MW", "", label, "", "Storage Customers", ""],
        ["Year", "State", "Utility Name", "Residential", "Commercial", "Residential", "Commercial", "Residential", "Commercial"],
        ["2024", "CA", "A", "1.5", "2", "300", "4", "50", "1"],
        ["2024", "CA", "B", "1", ".", "200", ".", "7", "."],
        ["2024", "AZ", "C", "0.4", "0", "90", "1", ".", "."],
        ["", "Total", "", "", "", "590", "", "", ""],
    ]
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, sheet_name="States", header=False, index=False)
    return buf.getvalue()


class Readers(unittest.TestCase):
    def test_net_metering_counts_by_state(self) -> None:
        for label in ("Customers", "Installations"):
            s = data.read_net_metering(workbook(label))
            self.assertEqual(s.to_dict(), {"AZ": 90.0, "CA": 500.0})

    def test_coverage_band_keeps_only_steady_states(self) -> None:
        years = list(data.COVERAGE_YEARS)
        res = pd.DataFrame({"state": ["A"] * 13 + ["B"] * 13, "year": years * 2})
        eia = pd.DataFrame(
            {"state": ["A"] * 13 + ["B"] * 13, "year": years * 2, "eia": list(range(1, 14)) + [k * 2 for k in range(1, 14)]}
        )
        cov = data.coverage(res, eia)
        self.assertEqual(data.stable_states(cov), ["A"])
        self.assertAlmostEqual(cov[(cov.state == "B") & (cov.year == 2025)].ratio.iloc[0], 0.5)

    def test_yearly_fills_empty_years(self) -> None:
        s = data.yearly(pd.Series([2001, 2001, 2003], dtype="Int64"), 2000, 2004)
        self.assertEqual(s.tolist(), [0, 2, 0, 1, 0])

    def test_months_and_zip_codes(self) -> None:
        self.assertEqual(data.month_index(pd.Series(["2023-05", ""])).tolist()[0], 2023 * 12 + 4)
        self.assertEqual(zip5(pd.Series(["95648.0", "7001.0", "846632587.0", None])).tolist(), [95648, 7001, pd.NA, pd.NA])


if __name__ == "__main__":
    unittest.main()
