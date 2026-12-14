"""Offline tests for revision C.1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import neural_run as base  # noqa: E402
from ddpm_clip import clipped_sampler, train_network  # noqa: E402
from data import Case, prepare  # noqa: E402
import neural  # noqa: E402

REV = json.loads((HERE/"design.json").read_text())
CFG = base.PHASE["optimisation"]


class RevisionTests(unittest.TestCase):
    def test_pins_phase_c(self) -> None:
        self.assertEqual(hashlib.sha256((HERE.parent/"design.json").read_bytes()).hexdigest(), REV["phase_c_design_sha256"])
        self.assertEqual(REV["candidates"], base.PHASE["candidates"]["Diffusion"])
        self.assertEqual({k: REV["streams"][k] for k in REV["streams"]}, base.PHASE["streams"]["Diffusion"])
        self.assertEqual(REV["tiers"], base.PHASE["tiers"])

    def test_training_is_the_phase_c_training(self) -> None:
        case = Case("Curved mixture", 128, 2, 101)
        train = prepare(case).train
        w1, w2 = base.StepWork(), base.StepWork()
        model, betas, ab = train_network(train, "width=64;T=50", CFG, 30, 7, w1)
        ref_sample, _, _ = neural.train_diffusion(train, "width=64;T=50", CFG, 30, 7, w2)
        # The Phase C sampler and the clip sampler with an infinite bound are the same algorithm
        # written two ways; with identical networks they agree to float32 rounding.
        ours = clipped_sampler(model, betas, ab, 2, np.inf)(np.random.default_rng(3), 64)
        theirs = ref_sample(np.random.default_rng(3), 64)
        np.testing.assert_allclose(ours, theirs, rtol=2e-3, atol=2e-3)
        self.assertEqual(w1.steps, w2.steps)

    def test_clip_bounds_the_release(self) -> None:
        case = Case("Curved mixture", 128, 2, 101)
        model, betas, ab = train_network(prepare(case).train, "width=64;T=50", CFG, 5, 7, base.StepWork())
        x = clipped_sampler(model, betas, ab, 2, 5.)(np.random.default_rng(1), 256)
        self.assertLessEqual(float(np.abs(x).max()), 5.)

    def test_worker_replays(self) -> None:
        import run_c1
        from unittest.mock import patch
        with patch.dict(run_c1.REVISION, {"tiers": {"small": {"neural_steps": 10}, "large": {"neural_steps": 20}}}):
            a = run_c1.worker(Case("Gaussian", 128, 2, 101), "small")
            b = run_c1.worker(Case("Gaussian", 128, 2, 101), "small")
        self.assertEqual(a["result"]["status"], "ok")
        self.assertEqual(json.dumps(a["result"]), json.dumps(b["result"]))
        self.assertEqual(json.dumps(a["candidates"]), json.dumps(b["candidates"]))


if __name__ == "__main__":
    unittest.main()
