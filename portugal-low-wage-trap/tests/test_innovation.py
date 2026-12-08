"""Offline known-answer tests for innovation data and model alignment."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import innovation as i  # noqa: E402


class InnovationTests(unittest.TestCase):
    def test_wdi_null_zero_and_duplicates(self) -> None:
        code = "IP.PAT.RESD"
        rows = [{"countryiso3code": "PRT", "date": str(t), "indicator": {"id": code},
                 "value": v, "obs_status": ""} for t, v in [(2020, 0), (2021, None)]]
        head = {"sourceid": "2", "lastupdated": "2026-11-11", "page": 1, "pages": 1, "total": 2}
        keys = {("PRT", 2020), ("PRT", 2021)}
        output = i.parse_wdi(json.dumps([head, rows]).encode(), code, keys)
        self.assertEqual(output[("PRT", 2020)], (0.0, ""))
        self.assertIsNone(output[("PRT", 2021)][0])
        with self.assertRaises(ValueError):
            i.parse_wdi(json.dumps([head, [rows[0], rows[0]]]).encode(), code, keys)

    def test_oecd_flags_and_units(self) -> None:
        header = "STRUCTURE_ID,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,PRICE_BASE,TRANSFORMATION,UNIT_MULT,TIME_PERIOD,OBS_VALUE,OBS_STATUS,OBS_STATUS_2,OBS_STATUS_3\n"
        raw = (header + "OECD.STI.STP:DSD_MSTI@DF_MSTI(1.3),PRT,A,G,PT_B1GQ,_Z,_Z,0,2020,1.5,B,P,\n"
               "OECD.STI.STP:DSD_MSTI@DF_MSTI(1.3),PRT,A,B,PT_B1GQ,_Z,_Z,0,2020,0.9,,D,\n").encode()
        out = i.parse_oecd(raw, {("PRT", 2020)})
        self.assertEqual(out["PRT", 2020, "G"], (1.5, "B|P"))
        self.assertEqual(out["PRT", 2020, "B"], (0.9, "D"))
        with self.assertRaises(ValueError):
            i.parse_oecd(raw.replace(b"PT_B1GQ", b"USD_PPP"), {("PRT", 2020)})

    def test_ratio_missing_and_zero(self) -> None:
        self.assertEqual(i.ratio(0, 10, 100), 0)
        self.assertIsNone(i.ratio(1, 0))
        self.assertIsNone(i.ratio(None, 1))

    def test_model_uses_lagged_rd_and_future_growth(self) -> None:
        panel = {("PRT", t): {"oecd_berd": float(t-1995), "oecd_berd_status": ""}
                 for t in i.YEARS}
        levels = {("PRT", t): {"pay": 0.02*(t-1995), "productivity": 0.04*(t-1995)}
                  for t in i.YEARS}
        rows = i.model_rows(panel, levels, "pay", "productivity", 3, "oecd_berd", ("PRT",))
        self.assertEqual((rows[0].year, rows[-1].year, len(rows)), (1996, 2021, 26))
        self.assertEqual(rows[0].rd, 0.)
        self.assertAlmostEqual(rows[0].x, 2.)
        self.assertAlmostEqual(rows[0].y, 4.)
        panel["PRT", 1995]["oecd_berd_status"] = "P|D"
        clean = i.model_rows(panel, levels, "pay", "productivity", 3, "oecd_berd", ("PRT",), True)
        self.assertEqual(clean[0].year, 1997)

    def test_interaction_known_answer(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        for j, c in enumerate(("A", "B", "C")):
            for t in range(2000, 2015):
                x, own, rd = rng.normal(), rng.normal(), rng.uniform(0.5, 3.)
                y = 2*x + 0.4*own - 0.3*(rd-1) + 1.5*x*(rd-1) + j + 0.1*t
                rows.append(i.ModelRow(c,t,x,own,y,rd))
        np.testing.assert_allclose(i.fit(rows, True), [2., -0.3, 1.5], atol=1e-10)
        self.assertTrue(math.isfinite(i.fit(rows, False)[0]))


if __name__ == "__main__":
    unittest.main()
