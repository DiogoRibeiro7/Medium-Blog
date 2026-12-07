"""Known-answer checks; tests do not contact AMECO or the registry."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capital  # noqa: E402


class CapitalTests(unittest.TestCase):
    def test_log_change_and_missing(self) -> None:
        self.assertAlmostEqual(capital.log_change(100, 200), 100 * math.log(2))
        self.assertIsNone(capital.log_change(0, 200))
        self.assertIsNone(capital.log_change(100, None))
        self.assertIsNone(capital.parse_number("NA"))
        with self.assertRaises(ValueError):
            capital.parse_number("nan")

    def test_exact_series_and_year_selection(self) -> None:
        header = ";".join(["CODE", "COUNTRY", "TITLE", "UNIT", "NOTE",
                           *map(str, (*capital.YEARS, 2025, 2026))])
        row = ";".join(["PRT.1.0.0.0.OKND", "Portugal", "Capital", "Currency", "",
                        *(["100"] * 30), "200", "999"])
        values: capital.Values = {}
        metadata: dict[tuple[str, str], list[str]] = {}
        capital.decode_member(header + "\n" + row, values, metadata)
        self.assertEqual(len(values), 30)
        self.assertEqual(values[("PRT", "capital_real", 2024)], 100)
        self.assertNotIn(("PRT", "capital_real", 2025), values)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            capital.decode_member(header + "\n" + row, values, metadata)

    def test_growth_identity_and_elasticity(self) -> None:
        inputs: capital.Values = {}
        for year in capital.YEARS:
            factor = 2 if year == 2024 else 1
            for key, value in {
                "gdp_real": 200 * factor, "hours": 10, "population": 100,
                "working_age": 80, "employment": 50, "capital_real": 300 * factor,
                "investment_nominal": 20, "gdp_nominal": 100,
            }.items():
                inputs[("PRT", key, year)] = value
        rows = capital.panel(inputs)
        r = next(row for row in rows if row["country"] == "PRT" and row["year"] == 2024)
        self.assertEqual(r["investment_gdp_pct"], 20)
        self.assertEqual(r["gdp_per_hour_real"], 40000)
        result = next(row for row in capital.changes(rows)
                      if row["country"] == "PRT" and row["start"] == 2000 and row["end"] == 2024)
        self.assertAlmostEqual(result["identity_residual_log_points"], 0)
        self.assertAlmostEqual(result["capital_contribution_alpha_35"], 35 * math.log(2))
        self.assertAlmostEqual(result["unexplained_residual_alpha_35"], 65 * math.log(2))
        self.assertIsNone(result["real_machinery_per_hour_log_change"])

    def test_missing_country_not_imputed(self) -> None:
        rows = capital.panel({})
        self.assertTrue(all(row["capital_per_hour_real"] is None for row in rows))
        self.assertTrue(all(row["identity_residual_log_points"] is None
                            for row in capital.changes(rows)))


if __name__ == "__main__":
    unittest.main()
