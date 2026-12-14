"""Offline tests for the real-data run of the Part 12 benchmark (fixtures only)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import real_run as rr  # noqa: E402
import populations as pops  # noqa: E402


def blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest()


class DesignTests(unittest.TestCase):
    def test_reused_designs_and_modules_are_pinned(self) -> None:
        reused = rr.DESIGN["reused"]
        for key in ("phase_b_design", "phase_c_design", "revision_c1_design"):
            self.assertEqual(hashlib.sha256((HERE/reused[key]["path"]).read_bytes()).hexdigest(), reused[key]["sha256"])
        for rel, sha in reused["modules"].items():
            self.assertEqual(blob((HERE/rel).resolve()), sha, rel)

    def test_contracts_exist_and_are_pinned(self) -> None:
        for spec in rr.DESIGN["populations"].values():
            contract = json.loads((HERE/spec["contract"]).read_text())
            self.assertEqual(contract["folder"], "lgt-comparative-assessment")
            self.assertTrue(all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in contract["files"]))


class BuilderTests(unittest.TestCase):
    def test_white_wine_removes_duplicates_and_orders_features(self) -> None:
        header = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
                  "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol", "target"]
        row = [str(float(i)) for i in range(12)]
        text = "\t".join(header)+"\n"+"\t".join(row)+"\n"+"\t".join(row)+"\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"w.tsv.gz"
            path.write_bytes(gzip.compress(text.encode()))
            x = pops.white_wine([path])
        self.assertEqual(x.shape, (1, 8))
        self.assertEqual(list(x[0]), [7., 3., 10., 6., 4., 1., 8., 2.])

    def test_well_logs_require_all_logs_and_positive_resistivity(self) -> None:
        names = ["WELL", "RHOB", "NPHI", "GR", "DTC", "RDEP", "RMED", "CALI", "PEF"]
        rows = [["a", "2.3", ".2", "50", "90", "10", "100", "8.5", "3"],
                ["a", "2.3", "", "50", "90", "10", "100", "8.5", "3"],
                ["a", "2.3", ".2", "50", "90", "0", "100", "8.5", "3"]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"w.csv"
            path.write_text(";".join(names)+"\n"+"\n".join(";".join(r) for r in rows)+"\n")
            x = pops.well_logs([path])
        np.testing.assert_allclose(x, [[2.3, .2, 50, 90, 1., 2., 8.5, 3]])

    def test_california_matches_part_10_when_cached(self) -> None:
        cached = HERE/".cache"/"california-housing"/"housing.csv"
        if not cached.exists():
            self.skipTest("California file not downloaded")
        import subprocess
        code = ("import sys, hashlib, numpy as np; from pathlib import Path; import real_data as r; "
                "x = r.pool(Path(sys.argv[1])); print(hashlib.sha256(np.ascontiguousarray(x, dtype='<f8').tobytes()).hexdigest())")
        out = subprocess.run([sys.executable, "-c", code, str(cached)], cwd=HERE.parents[1]/"lgt-regularisation",
                             capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), pops.digest(pops.california([cached])))


class ProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.table = rng.normal(size=(2500, 8))*[1, 2, 3, 1, 1, 1, 1, 1]+5

    def test_splits_are_disjoint_and_standardised(self) -> None:
        case = rr.RealCase("White wine", 128, 8, 101)
        s = rr.prepare(case, self.table)
        self.assertEqual([len(s.train), len(s.val), len(s.test), len(s.oracle)], [128, 512, 512, 512])
        np.testing.assert_allclose(s.train.mean(axis=0), 0, atol=1e-12)
        rows = np.vstack([s.train, s.val, s.test, s.oracle])
        self.assertEqual(len(np.unique(rows, axis=0)), len(rows))
        self.assertNotEqual(rr.prepare(rr.RealCase("White wine", 128, 8, 127), self.table).fingerprint, s.fingerprint)
        self.assertEqual(rr.prepare(rr.RealCase("White wine", 128, 2, 101), self.table).train.shape[1], 2)

    def test_oracle_draws_held_out_rows(self) -> None:
        case = rr.RealCase("Well logs", 128, 2, 101)
        s = rr.prepare(case, self.table)
        gen = rr.fit(case, s, "Oracle", "draw", "small", rr.Work(), rr.StepWork())
        x = gen.sample(np.random.default_rng(1), 256)
        self.assertEqual(len(np.unique(x, axis=0)), 256)
        self.assertTrue(all(any(np.array_equal(r, o) for o in s.oracle) for r in x[:20]))
        self.assertEqual(gen.sample(np.random.default_rng(2), 2048).shape, (2048, 2))

    def test_quadrant_error_is_zero_for_the_test_rows(self) -> None:
        case = rr.RealCase("California housing", 512, 8, 149)
        s = rr.prepare(case, self.table)
        m = rr.evaluate(s, s.test[:256])
        self.assertGreaterEqual(m["quadrant_mass_error"], 0)
        self.assertEqual(rr.evaluate(s, s.test)["quadrant_mass_error"], 0.)

    def test_workers_replay_for_every_family_with_short_budgets(self) -> None:
        tiers = {"small": {"neural_steps": 8}, "large": {"neural_steps": 16}}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(rr.PHASE_C, {"tiers": tiers}):
            path = Path(tmp)/"t.npy"
            buf = io.BytesIO()
            np.save(buf, self.table, allow_pickle=False)
            path.write_bytes(buf.getvalue())
            sha = pops.digest(self.table)
            for family in rr.FAMILIES:
                a = rr.worker(rr.RealCase("White wine", 128, 2, 101), "small", family, path, sha)
                b = rr.worker(rr.RealCase("White wine", 128, 2, 101), "small", family, path, sha)
                self.assertEqual(a["result"]["status"], "ok", family)
                self.assertEqual(json.dumps(a["result"]), json.dumps(b["result"]), family)
                self.assertEqual(len(a["candidates"]), len(rr.candidates(family)))


if __name__ == "__main__":
    unittest.main()
