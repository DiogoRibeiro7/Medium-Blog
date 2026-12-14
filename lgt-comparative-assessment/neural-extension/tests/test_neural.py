"""Offline tests for the Phase C neural families and protocol (no external inputs)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent/"benchmark"))

import neural_run as run  # noqa: E402
from data import Case, prepare  # noqa: E402
from models import release_key  # noqa: E402
from neural import SplineFlow, cosine_schedule, rq_spline  # noqa: E402

CASE = Case("Curved mixture", 128, 2, 101)


class SplineTests(unittest.TestCase):
    def setUp(self) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = 3*torch.randn(300, 3, generator=g, dtype=torch.float64)
        self.w = torch.randn(300, 3, 8, generator=g, dtype=torch.float64)
        self.h = torch.randn(300, 3, 8, generator=g, dtype=torch.float64)
        self.d = torch.randn(300, 3, 7, generator=g, dtype=torch.float64)

    def test_inverse_and_log_determinant(self) -> None:
        y, ld = rq_spline(self.x, self.w, self.h, self.d, 4., False)
        back, ld_inv = rq_spline(y, self.w, self.h, self.d, 4., True)
        torch.testing.assert_close(back, self.x, rtol=0, atol=1e-10)
        torch.testing.assert_close(ld+ld_inv, torch.zeros_like(ld), rtol=0, atol=1e-10)
        x = self.x.clone().requires_grad_(True)
        y, ld = rq_spline(x, self.w, self.h, self.d, 4., False)
        grad = torch.autograd.grad(y.sum(), x)[0]
        torch.testing.assert_close(torch.log(grad), ld, rtol=0, atol=1e-10)

    def test_zero_parameters_are_identity_and_tails_are_identity(self) -> None:
        y, ld = rq_spline(self.x, 0*self.w, 0*self.h, 0*self.d, 4., False)
        torch.testing.assert_close(y, self.x, rtol=0, atol=1e-12)
        outside = self.x.abs() > 4
        y, ld = rq_spline(self.x, self.w, self.h, self.d, 4., False)
        self.assertTrue(bool(outside.any()))
        torch.testing.assert_close(y[outside], self.x[outside])
        self.assertTrue(bool((ld[outside] == 0).all()))

    def test_flow_density_integrates_to_one_and_round_trips(self) -> None:
        flow = SplineFlow(2, 4, 16, 8, 5., np.random.default_rng(1)).double()
        torch.manual_seed(3)
        for p in flow.parameters():
            torch.nn.init.normal_(p, std=.3)
        grid = torch.linspace(-9, 9, 501, dtype=torch.float64)
        gx, gy = torch.meshgrid(grid, grid, indexing="ij")
        with torch.no_grad():
            lp = flow.log_prob(torch.stack([gx.ravel(), gy.ravel()], 1))
        self.assertAlmostEqual(float(lp.exp().sum()*(grid[1]-grid[0])**2), 1., places=3)
        flow8 = SplineFlow(8, 4, 16, 8, 5., np.random.default_rng(2)).double()
        for p in flow8.parameters():
            torch.nn.init.normal_(p, std=.3)
        z = torch.randn(50, 8, dtype=torch.float64)
        x = flow8.sample_from(z)
        with torch.no_grad():
            for layer, perm in zip(flow8.layers, flow8.perms):
                x, _ = layer(x[:, perm], inverse=False)
        torch.testing.assert_close(x, z, rtol=0, atol=1e-9)


class DiffusionTests(unittest.TestCase):
    def test_cosine_schedule(self) -> None:
        for steps in (50, 200):
            betas, alpha_bar = cosine_schedule(steps)
            self.assertEqual(len(betas), steps)
            self.assertTrue(np.all(np.diff(alpha_bar) < 0))
            self.assertLess(alpha_bar[-1], 1e-4)
            self.assertLessEqual(betas.max(), .999)


class ProtocolTests(unittest.TestCase):
    def test_design_pins_parent_and_reused_modules(self) -> None:
        pins = run.PHASE["parent_design"]
        self.assertEqual(hashlib.sha256((HERE.parent/pins["path"].removeprefix("../")).read_bytes()).hexdigest(),
                         pins["sha256"])
        for rel, blob in pins["reused_modules"].items():
            data = (HERE/rel).resolve().read_bytes()
            self.assertEqual(hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest(), blob, rel)

    def test_four_candidates_and_distinct_streams(self) -> None:
        for family in run.PHASE["new_families"]:
            self.assertEqual(len(run.candidates(family)), 4)
        parent_keys = {release_key(f, p) for f in run.PHASE["parent_families"] for p in (1, 2, 3)}
        parent_keys |= {1, 2, 3, 100, 101, 200, 300}
        new_keys = {v for s in run.PHASE["streams"].values() for v in s.values()}
        self.assertFalse(parent_keys & new_keys)
        self.assertEqual(len(new_keys), sum(len(s) for s in run.PHASE["streams"].values()))

    def test_splits_are_the_phase_b_splits(self) -> None:
        archive = HERE.parent/"evidence"/"results.csv"
        line = next(l for l in archive.read_text().splitlines()[1:]
                    if l.startswith("Curved mixture,128,2,101,small,LGT,"))
        self.assertEqual(line.split(",")[6], prepare(CASE).fingerprint)

    def test_worker_budget_and_same_host_replay(self) -> None:
        tiers = {"small": {"neural_steps": 12}, "large": {"neural_steps": 24}}
        with patch.dict(run.PHASE, {"tiers": tiers}):
            for family in run.PHASE["new_families"]:
                a = run.worker(CASE, "small", family)
                b = run.worker(CASE, "small", family)
                self.assertEqual(a["result"]["status"], "ok")
                self.assertEqual(len(a["candidates"]), 4)
                self.assertTrue(all(c["steps"] == 12 for c in a["candidates"]))
                self.assertEqual(json.dumps(a["result"]), json.dumps(b["result"]))
                self.assertEqual(json.dumps(a["candidates"]), json.dumps(b["candidates"]))

    def test_parent_family_worker_does_not_load_torch(self) -> None:
        code = ("import sys; sys.argv=['neural_run.py']; import neural_run as run; from data import Case; "
                "run.worker(Case('Gaussian',128,2,101),'small','KDE'); print('torch' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
