"""Correctness and independent-data protocol tests (no external inputs)."""
from __future__ import annotations
import unittest
from unittest.mock import patch
import numpy as np
from data import Case, DESIGN, check_sample, energy, es95, membership_auc, prepare
from models import Work, fit_candidate, release_key
from run import worker

CASE = Case("Curved mixture", 128, 2, 101)


class ProtocolTests(unittest.TestCase):
    def test_design_size_and_candidate_budget(self) -> None:
        self.assertEqual(len(DESIGN["laws"])*len(DESIGN["dimensions"])*len(DESIGN["training_sizes"])*len(DESIGN["seeds"]), 60)
        for family in ("LGT", "Mean-only", "GMM", "KDE", "VAE"):
            self.assertEqual(len(DESIGN["candidates"][family]), 4)
        self.assertFalse(set(DESIGN["seeds"]) & {11, 23, 37, 51, 79})

    def test_split_reproducibility_and_training_scaling(self) -> None:
        a, b = prepare(CASE), prepare(CASE)
        self.assertEqual(a.fingerprint, b.fingerprint)
        np.testing.assert_array_equal(a.train, b.train)
        np.testing.assert_allclose(a.train.mean(axis=0), 0, atol=1e-14)
        np.testing.assert_allclose(a.train.std(axis=0), 1)
        self.assertFalse(np.array_equal(a.val, a.test))
        self.assertNotEqual(a.fingerprint, prepare(Case(CASE.law, 128, 2, 127)).fingerprint)

    def test_energy_and_tail(self) -> None:
        x = np.array([[0., 0.], [1., 1.]])
        self.assertAlmostEqual(energy(x, x), 0)
        self.assertGreater(energy(x, x+3), 0)
        self.assertEqual(es95(x), 1.)
        with self.assertRaises(FloatingPointError):
            check_sample(np.array([[np.nan, 0.]]), 1, 2)

    def test_membership_ties_and_exact_control(self) -> None:
        x = np.arange(8, dtype=float).reshape(4, 2)
        self.assertEqual(membership_auc(x, x, x), .5)
        self.assertEqual(membership_auc(x, x, x+100), 1.)

    def test_zero_step_and_paired_stream(self) -> None:
        data = prepare(CASE)
        outputs = []
        for family, candidate in (("Gaussian", "fixed"), ("LGT", "zero"), ("Mean-only", "zero")):
            gen = fit_candidate(CASE, data.train, data.mu, data.sd, family, candidate, "small", Work())
            outputs.append(gen.sample(CASE.rng(release_key(family, 2)), 32))
        np.testing.assert_array_equal(outputs[0], outputs[1])
        np.testing.assert_array_equal(outputs[0], outputs[2])
        self.assertNotEqual(release_key("LGT", 1), release_key("LGT", 2))

    def test_matched_flow_budget(self) -> None:
        data = prepare(CASE)
        for family in ("LGT", "Mean-only"):
            work = Work()
            gen = fit_candidate(CASE, data.train, data.mu, data.sd, family, "guarded", "small", work)
            self.assertEqual(work.attempts, DESIGN["tiers"]["small"]["flow_attempts"])
            self.assertEqual(work.fields, work.attempts*len(DESIGN["flow_widths"]))
            self.assertLessEqual(work.accepted, work.attempts)
            check_sample(gen.sample(CASE.rng(2), 32), 32, CASE.d)

    def test_neural_training_and_replay(self) -> None:
        data = prepare(CASE)
        work = Work()
        gen = fit_candidate(CASE, data.train, data.mu, data.sd, "VAE", "width=16;beta=0.1", "small", work)
        self.assertEqual(work.epochs, DESIGN["tiers"]["small"]["vae_epochs"])
        self.assertGreater(gen.parameters, 0)
        a = gen.sample(CASE.rng(1234), 16)
        np.testing.assert_array_equal(a, gen.sample(CASE.rng(1234), 16))
        self.assertFalse(np.array_equal(a, gen.sample(CASE.rng(1235), 16)))

    def test_validation_selection_and_failures(self) -> None:
        payload = worker(CASE, "small", "KDE")
        selected = min(payload["candidates"], key=lambda c: (c["validation_energy"], c["index"]))
        self.assertEqual(payload["result"]["selected_index"], selected["index"])
        self.assertEqual(payload["result"]["status"], "ok")
        with patch("run.validation_score", side_effect=FloatingPointError("test failure")):
            failed = worker(CASE, "small", "KDE")
        self.assertEqual(failed["result"]["status"], "no_valid_candidate")
        self.assertTrue(all(c["status"] == "failed" for c in failed["candidates"]))
        self.assertIsNone(failed["result"]["energy"])

    def test_deterministic_worker_evidence(self) -> None:
        a, b = worker(CASE, "small", "LGT"), worker(CASE, "small", "LGT")
        self.assertEqual(a["result"], b["result"])
        self.assertEqual(a["candidates"], b["candidates"])


if __name__ == "__main__":
    unittest.main()
