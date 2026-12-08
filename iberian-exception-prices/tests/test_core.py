"""Checks of the estimators, the readers and the design on synthetic data (no download needed)."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402
import data as D  # noqa: E402
import methods as M  # noqa: E402

MONTHS = list(pd.date_range("2019-01-01", periods=30, freq="MS"))
PRE, POST = MONTHS[:22], MONTHS[22:]

# Two real layouts of the CNMC monthly file (Windows-1252, header cells broken across lines), shortened to one row.
OLD_LAYOUT = (
    "PFM_MESES;\r\n2023;05;11;08;36;11;\r\nPeriodo;Energía\r\n final \r\nMWh;Mercado \r\ndiario \r\n€/MWh;Mercado \r\n"
    "intradiario \r\n€/MWh;Mecanismo ajuste \r\ncoste producción\r\n€/MWh;Restricciones\r\n€/MWh;Procesos \r\nOS \r\n"
    "€/MWh;Garantía potencia \r\nPagos capacidad\r\n€/MWh;Coste\r\ns.interrrumpibilidad;Total\r\n€/MWh;\r\n"
    "06/2022;22999862.564;168.40;-0.08;24.41;2.33;3.02;0.22;;198.30;\r\n"
)
NEW_LAYOUT = (
    "PFM_MESES;\r\n2023;10;20;11;18;13;\r\nPeriodo;Energía\r\n final \r\nMWh;Mercado \r\ndiario \r\n€/MWh;Mercado \r\n"
    "intradiario \r\n€/MWh;Restricciones\r\n€/MWh;Procesos \r\nOS \r\n€/MWh;Pagos capacidad\r\n€/MWh;REER\r\n€/MWh;"
    "Liquidación otros conceptos \r\n(Mecanismo ajuste)\r\n€/MWh;Importe participación \r\nservicios \r\n€/MWh;Total\r\n"
    "€/MWh;\r\n11/2022;21649994.379;115.88;-0.14;4.02;2.52;0.26;;6.10;-0.87;127.78;\r\n"
)
BEFORE = (
    "PFM_MESES;\r\n2022;12;22;08;38;17;\r\nPeriodo;Energía\r\n final \r\nMWh;Mercado \r\ndiario \r\n€/MWh;Mercado \r\n"
    "intradiario \r\n€/MWh;Restricciones\r\n€/MWh;Procesos \r\nOS \r\n€/MWh;Garantía potencia \r\nPagos capacidad\r\n"
    "€/MWh;Coste\r\ns.interrrumpibilidad;Total\r\n€/MWh;\r\n01/2022;24282450.284;204.23;-0.03;1.93;1.14;0.39;;207.65;\r\n"
)


def zipped(members: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, raw in members.items():
            z.writestr(name, raw)
    return b.getvalue()


def panel(effect: float = -0.3, seed: int = 0, units: int = 12) -> tuple[pd.Series, pd.DataFrame]:
    """Treated unit built as an exact convex combination of three donors plus a level shift, then an effect."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(len(MONTHS), 2)).cumsum(axis=0) * 0.05
    loads = rng.normal(size=(units, 2))
    donors = pd.DataFrame(factors @ loads.T + rng.normal(size=units), index=MONTHS, columns=[f"u{i}" for i in range(units)])
    w = np.zeros(units)
    w[[1, 4, 7]] = [0.5, 0.3, 0.2]
    y1 = donors @ w + 0.7
    y1[POST] += effect
    return y1, donors


class SimplexTest(unittest.TestCase):
    def test_recovers_convex_weights(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(30, 6))
        w = np.array([0.0, 0.6, 0.0, 0.4, 0.0, 0.0])
        got, _ = M.simplex_ls(a, a @ w)
        np.testing.assert_allclose(got, w, atol=1e-6)

    def test_intercept_is_profiled_out(self):
        rng = np.random.default_rng(2)
        a = rng.normal(size=(25, 5))
        w = np.array([0.2, 0.0, 0.8, 0.0, 0.0])
        got, c = M.simplex_ls(a, a @ w + 3.0, intercept=True)
        np.testing.assert_allclose(got, w, atol=1e-6)
        self.assertAlmostEqual(c, 3.0, places=6)

    def test_weights_on_simplex(self):
        rng = np.random.default_rng(3)
        got, _ = M.simplex_ls(rng.normal(size=(10, 8)), rng.normal(size=10), ridge=0.5)
        self.assertTrue((got >= 0).all())
        self.assertAlmostEqual(got.sum(), 1.0, places=12)


class EstimatorTest(unittest.TestCase):
    def test_synthetic_control_recovers_effect(self):
        y1, donors = panel(-0.3)
        f = M.synth(y1, donors, PRE, POST)
        self.assertAlmostEqual(f.effect, -0.3, places=5)
        self.assertLess(f.rmspe(PRE), 1e-5)

    def test_did_recovers_effect_under_parallel_trends(self):
        rng = np.random.default_rng(4)
        trend = rng.normal(size=len(MONTHS)).cumsum()
        donors = pd.DataFrame({f"u{i}": trend + i for i in range(6)}, index=MONTHS)
        y1 = pd.Series(trend + 10.0, index=MONTHS)
        y1[POST] -= 0.25
        self.assertAlmostEqual(M.did(y1, donors, PRE, POST).effect, -0.25, places=10)

    def test_sdid_recovers_effect_with_unit_and_period_effects(self):
        rng = np.random.default_rng(5)
        trend = rng.normal(size=len(MONTHS)).cumsum()
        donors = pd.DataFrame({f"u{i}": trend + rng.normal() for i in range(8)}, index=MONTHS)
        y1 = pd.Series(trend + 2.0, index=MONTHS)
        y1[POST] += 0.4
        f = M.sdid(y1, donors, PRE, POST)
        self.assertAlmostEqual(f.effect, 0.4, places=6)
        self.assertAlmostEqual(f.time_weights.sum(), 1.0, places=10)

    def test_treated_unit_with_large_effect_ranks_first(self):
        y1, donors = panel(-1.0, seed=6)
        p = pd.concat([y1.rename("T"), donors], axis=1)
        t = M.placebos(p, "T", PRE, POST, "SC")
        self.assertEqual(M.placebo_p(t, "T", "effect", absolute=True), 1 / len(t))

    def test_leave_one_out_drops_each_weighted_donor(self):
        y1, donors = panel(-0.3, seed=7)
        f = M.synth(y1, donors, PRE, POST)
        loo = M.leave_one_out(y1, donors, PRE, POST, f.weights)
        self.assertEqual(sorted(loo.index), sorted(f.weights[f.weights > 1e-3].index))
        self.assertTrue(np.isfinite(loo).all())


class ReaderTest(unittest.TestCase):
    def test_mechanism_column_in_the_old_layout(self):
        t = D.monthly_components(OLD_LAYOUT)
        row = t.loc[pd.Timestamp("2022-06-01")]
        self.assertEqual((row["day_ahead"], row["intraday"], row["adjustment"], row["total"]), (168.40, -0.08, 24.41, 198.30))
        self.assertAlmostEqual(row["energy_mwh"], 22999862.564)

    def test_mechanism_column_in_the_new_layout(self):
        row = D.monthly_components(NEW_LAYOUT).loc[pd.Timestamp("2022-11-01")]
        self.assertEqual((row["day_ahead"], row["adjustment"], row["total"]), (115.88, 6.10, 127.78))

    def test_months_before_the_mechanism_have_zero_cost(self):
        row = D.monthly_components(BEFORE).loc[pd.Timestamp("2022-01-01")]
        self.assertEqual((row["day_ahead"], row["adjustment"]), (204.23, 0.0))

    def test_a_row_that_does_not_match_its_header_is_refused(self):
        broken = BEFORE.replace("1.14;0.39;;207.65;", "1.14;0.39;207.65;")
        with self.assertRaises(ValueError):
            D.monthly_components(broken)

    def test_nested_archives_are_walked(self):
        inner = zipped({"PFMMESES_TOD_20220601_20220630": OLD_LAYOUT.encode(D.ENCODING), "x.htm": b"", "x.xls": b""})
        month = zipped({"PFMMESES_TOD_202206.zip": inner, "PFMHORAS_TOD_202206.zip": zipped({"y": b""})})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Definitivos_2022.zip"
            path.write_bytes(zipped({"C5_202206.zip": month, "ANUAL_DEFINITIVO_2022.zip": zipped({"z": b""})}))
            t = D.final_price_components(path)
        self.assertEqual(list(t.index), [pd.Timestamp("2022-06-01")])
        self.assertEqual(t["adjustment"].iloc[0], 24.41)

    def test_hourly_file_reads_decimal_commas(self):
        raw = 'Día\tPeríodo\t"Mecanismo ajuste coste producción €/MWh"\r\n15/06/2022\t1\t61,96\r\n15/06/2022\t2\t-0,5\r\n'
        h = D.hourly_cost(raw.encode(D.ENCODING))
        self.assertEqual(h["cost"].tolist(), [61.96, -0.5])
        self.assertEqual(h["day"].iloc[0], pd.Timestamp("2022-06-15"))


class DesignTest(unittest.TestCase):
    def test_periods(self):
        self.assertEqual((len(A.PRE), len(A.BINDING), len(A.SLACK)), (41, 7, 11))
        self.assertEqual(A.PRE[-1] + pd.DateOffset(months=2), A.BINDING[0])
        self.assertEqual(A.BINDING[-1] + pd.DateOffset(months=1), A.SLACK[0])
        self.assertNotIn(A.TRANSITION, A.PRE + A.POST)

    def test_treated_and_left_out_countries_are_not_donors(self):
        for c in ("Spain", *A.LEFT_OUT):
            self.assertIn(c, A.EU_NO)
        self.assertNotIn("Switzerland", A.EU_NO)
        self.assertNotIn("United Kingdom", A.EU_NO)

    def test_jump_compares_the_two_windows(self):
        days = pd.date_range("2022-05-01", "2022-07-31", freq="D")
        gap = pd.Series(np.where(days >= A.START_DAY, -0.5, 0.1), index=days)
        self.assertAlmostEqual(A.jump(gap, A.START_DAY), -0.6)
        self.assertAlmostEqual(A.jump(gap, pd.Timestamp("2022-05-20")), 0.0)

    def test_placebo_days_stay_inside_the_pre_period(self):
        days = pd.date_range("2018-12-01", "2022-07-31", freq="D")
        pj = A.placebo_jumps(pd.Series(0.0, index=days))
        self.assertEqual(pj.index[0], A.START + pd.Timedelta(days=14))
        self.assertEqual(pj.index[-1] + pd.Timedelta(days=15), pd.Timestamp("2022-05-31"))

    def test_year_earlier(self):
        self.assertEqual(A.year_earlier(A.BINDING)[0], pd.Timestamp("2021-07-01"))


class FormatTest(unittest.TestCase):
    def test_sig_and_pct(self):
        self.assertEqual(M.sig(-0.123456), "-0.123")
        self.assertEqual(M.sig(1234.5), "1230")
        self.assertAlmostEqual(M.pct(np.log(0.7)), -30.0)


if __name__ == "__main__":
    unittest.main()
