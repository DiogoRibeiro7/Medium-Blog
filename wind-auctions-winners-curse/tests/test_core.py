"""Checks of the order statistics, the within-cell linear probability model and the parsers, on simulated data and
small hand-made inputs. No download is needed."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bnetza  # noqa: E402
import boem_rounds  # noqa: E402
import selection as sel  # noqa: E402


class OrderStatistics(unittest.TestCase):
    def test_h_matches_simulated_tail_mean(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=400_000)
        for s in (0.1, 0.4, 0.7):
            cut = np.quantile(x, s)
            self.assertAlmostEqual(-x[x <= cut].mean(), float(sel.h(s)), delta=0.01)
            self.assertAlmostEqual(x[x <= cut].std(), float(sel.tail_sd(s)), delta=0.01)

    def test_h_limits(self) -> None:
        self.assertAlmostEqual(float(sel.h(0.5)), np.sqrt(2 / np.pi), places=10)
        self.assertLess(float(sel.h(0.999)), 0.01)

    def test_sigma_recovered_from_published_means(self) -> None:
        rng = np.random.default_rng(2)
        sigma, s = 0.3, 0.42
        b = 6.0 + rng.normal(0, sigma, 200_000)
        cut = np.quantile(b, s)
        won = b[b <= cut]
        self.assertAlmostEqual(sel.sigma_from_gap(b.mean(), won.mean(), s), sigma, delta=0.005)
        self.assertAlmostEqual(sel.sigma_from_cutoff(b.mean(), won.max(), s), sigma, delta=0.01)

    def test_expected_order_stats(self) -> None:
        # E[max of 2 standard normals] = 1/sqrt(pi); the k-th smallest and the k-th largest are mirror images
        self.assertAlmostEqual(-sel.expected_order_stat(1, 2), 1 / np.sqrt(np.pi), places=6)
        self.assertAlmostEqual(sel.expected_order_stat(3, 10), -sel.expected_order_stat(8, 10), places=6)
        sim = sel.simulate_winners(10, 1, 1.0, 100_000, 3).mean()
        self.assertAlmostEqual(sim, -sel.expected_order_stat(1, 10), delta=0.01)


class WithinCellLPM(unittest.TestCase):
    def test_matches_statsmodels_with_dummies(self) -> None:
        rng = np.random.default_rng(4)
        n = 300
        cell = rng.integers(0, 12, n)
        x = rng.normal(size=n) + 0.2 * cell
        y = (rng.uniform(size=n) < 0.3 + 0.04 * cell - 0.1 * x.clip(-2, 2)).astype(float)
        fit = sel.lpm_within(y, x, cell.astype(str), ["x"])
        df = pd.DataFrame({"y": y, "x": x, "cell": cell.astype(str)})
        ref = smf.ols("y ~ x + C(cell)", data=df).fit(cov_type="HC1")
        b, se = fit.get("x")
        self.assertAlmostEqual(b, ref.params["x"], places=10)
        self.assertAlmostEqual(se, ref.bse["x"], places=10)


class Parsers(unittest.TestCase):
    def test_number(self) -> None:
        self.assertEqual(boem_rounds.number("$1,234,567"), 1234567.0)
        self.assertEqual(boem_rounds.number("41,379,310*"), 41379310.0)
        self.assertIsNone(boem_rounds.number("Live"))

    def test_swiler_row(self) -> None:
        line = "02/23/2022 ATLW-8 NY A-0537 Yes 71,522 71,522 214,566 100 7,152,200 765,000,000 765,000,000"
        m = boem_rounds.ROW.search(line)
        self.assertIsNotNone(m)
        self.assertEqual(m.group("lease"), "A-0537")
        self.assertEqual(m.group("high"), "765,000,000")

    def test_results_page(self) -> None:
        html = """<html><body>
        <h2>Ergebnisse 2018</h2>
        <table><tr><th>Gebotstermin</th><th>Feb.</th><th>Mai</th></tr>
        <tr><td>Ausgeschriebene Menge (MW)</td><td>700</td><td>670</td></tr>
        <tr><td>Durchschnittlicher mengengewichteter Zuschlagswert (ct/kWh)</td><td>4,73</td><td>5,73</td></tr>
        <tr><td>Realisierungsrate (in Prozent)</td><td>61,51</td><td>81,85</td></tr>
        </table></body></html>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "page.html"
            p.write_text(html, encoding="utf-8")
            d = bnetza.results_page(p)
        self.assertEqual(list(d["date"].dt.month), [2, 5])
        self.assertAlmostEqual(d.loc[0, "realisation"], 61.51)
        self.assertAlmostEqual(d.loc[1, "award_mean_page"], 5.73)
        self.assertEqual(d.loc[0, "volume_page"], 700_000)


if __name__ == "__main__":
    unittest.main()
