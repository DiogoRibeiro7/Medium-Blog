"""The decomposition and its statistics on constructed data with known answers. No downloads, no credentials."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import decompose as dc  # noqa: E402
import sources  # noqa: E402

YEARS = list(range(2000, 2011))


def constructed() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Factors with known log changes over 2000-2010."""
    t = np.arange(len(YEARS))
    raw = {
        "q": pd.Series(np.exp(0.02 * t), index=YEARS),  # productivity +20 log points
        "s": pd.Series(0.60 * np.exp(-0.005 * t), index=YEARS),  # gross labour share -5
        "n": pd.Series(0.85 * np.exp(-0.001 * t), index=YEARS),  # net/gross -1
        "py": pd.Series(np.exp(0.015 * t), index=YEARS),
        "pc": pd.Series(np.exp(0.018 * t), index=YEARS),  # output prices -3 relative to consumption
        "cpi": pd.Series(np.exp(0.022 * t), index=YEARS),  # CPI +4 relative to the deflator
        "m": pd.Series(0.9 * np.exp(-0.006 * t), index=YEARS),  # median/mean -6
    }
    f = dc.factors(raw["q"], raw["s"], raw["n"], raw["py"], raw["pc"], raw["cpi"], raw["m"])
    return f, raw


class DecomposeTest(unittest.TestCase):
    def test_known_terms(self) -> None:
        f, _ = constructed()
        r = dc.decompose(f, 2000, 2010)
        self.assertAlmostEqual(r["productivity"], 0.20)
        self.assertAlmostEqual(r["labour_share"], 0.05 - 0.01)  # net share s/n falls by 5 - 1
        self.assertAlmostEqual(r["depreciation"], 0.01)
        self.assertAlmostEqual(r["output_prices"], 0.03)
        self.assertAlmostEqual(r["index_choice"], 0.04)
        self.assertAlmostEqual(r["dispersion"], 0.06)
        self.assertAlmostEqual(r["gap"], 0.05 + 0.03 + 0.04 + 0.06)

    def test_gap_is_productivity_minus_real_median_pay(self) -> None:
        f, raw = constructed()
        pay = raw["s"] * raw["q"] * raw["py"] * raw["m"] / raw["cpi"]
        expected = np.log(raw["q"][2010] / raw["q"][2000]) - np.log(pay[2010] / pay[2000])
        self.assertAlmostEqual(dc.decompose(f, 2000, 2010)["gap"], expected)

    def test_specifications(self) -> None:
        f, raw = constructed()
        sg = dc.specification_gaps(f, 2000, 2010).set_index(["productivity", "deflator", "pay"])["gap"]
        # Gross productivity, GDP deflator, mean pay: minus the change in the gross labour share.
        self.assertAlmostEqual(sg[("gross", "GDP deflator", "mean")], 0.05)
        # Gross, CPI, median: the full five-term gap.
        self.assertAlmostEqual(sg[("gross", "CPI", "median")], dc.decompose(f, 2000, 2010)["gap"])
        # Net productivity removes the depreciation term.
        self.assertAlmostEqual(sg[("gross", "CPI", "median")] - sg[("net", "CPI", "median")], 0.01)
        self.assertEqual(len(sg), 12)

    def test_cumulative_starts_at_zero(self) -> None:
        f, _ = constructed()
        cum = dc.cumulative(f, 2000)
        self.assertAlmostEqual(cum.loc[2000, "gap"], 0.0)
        self.assertAlmostEqual(cum.loc[2010, "gap"], dc.decompose(f, 2000, 2010)["gap"])


class StatisticsTest(unittest.TestCase):
    def test_variance_shares_add_to_one(self) -> None:
        rng = np.random.default_rng(1)
        df = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
        self.assertAlmostEqual(dc.variance_shares(df, ["a", "b", "c"]).sum(), 1.0)

    def test_constant_term_has_no_share(self) -> None:
        rng = np.random.default_rng(2)
        df = pd.DataFrame({"a": rng.normal(size=30), "b": 0.3})
        shares = dc.variance_shares(df, ["a", "b"])
        self.assertAlmostEqual(shares["a"], 1.0)
        self.assertAlmostEqual(shares["b"], 0.0)

    def test_bootstrap_is_reproducible_and_centred(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=60)
        df = pd.DataFrame({"a": x, "b": 0.5 * x + rng.normal(scale=0.2, size=60)})
        b1 = dc.bootstrap_shares(df, ["a", "b"], 400, 7)
        b2 = dc.bootstrap_shares(df, ["a", "b"], 400, 7)
        pd.testing.assert_frame_equal(b1, b2)
        point = dc.variance_shares(df, ["a", "b"])
        for t in ("a", "b"):
            self.assertLess(b1.at[t, "p05"], point[t])
            self.assertGreater(b1.at[t, "p95"], point[t])

    def test_last_changed_year_ignores_carried_forward_tail(self) -> None:
        s = pd.Series([0.5, 0.52, 0.55, 0.55, 0.55], index=[2014, 2015, 2016, 2017, 2018])
        self.assertEqual(dc.last_changed_year(s), 2016)
        self.assertEqual(dc.last_changed_year(pd.Series([0.4], index=[2000])), 2000)
        self.assertIsNone(dc.last_changed_year(pd.Series([np.nan], index=[2000])))


class ReaderTest(unittest.TestCase):
    def test_median_to_mean_ratio_and_zero(self) -> None:
        rows = [
            ("USA", "MEAN", 2000, 30.0),
            ("USA", "MEDIAN", 2000, 40.0),
            ("ISR", "MEAN", 2000, 0.0),
            ("ISR", "MEDIAN", 2000, 0.0),
        ]
        df = pd.DataFrame(rows, columns=["REF_AREA", "AGGREGATION_OPERATION", "TIME_PERIOD", "OBS_VALUE"])
        df["MEASURE"] = "MR_WG_FT"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "min2ave.csv"
            df.to_csv(path, index=False)
            ratio = sources.median_to_mean(path)
        self.assertAlmostEqual(ratio[("USA", 2000)], 0.75)
        self.assertNotIn(("ISR", 2000), ratio.index)


if __name__ == "__main__":
    unittest.main()
