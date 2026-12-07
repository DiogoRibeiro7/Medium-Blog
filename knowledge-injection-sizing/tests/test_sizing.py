"""Checks of the sizing arithmetic against values worked by hand and against the published runs."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sizing  # noqa: E402


class TestYield(unittest.TestCase):
    def test_central_yield(self) -> None:
        # 32,570,135,761 words x 1.3 / 8e9 KB = 5.2927 tokens per KB
        self.assertAlmostEqual(sizing.central_yield_tokens_per_kb(), 5.29265, places=4)

    def test_corpus_tokens(self) -> None:
        self.assertEqual(sizing.corpus_tokens(1.0), 1e11)
        self.assertAlmostEqual(sizing.corpus_tokens(20.0) / 2e12, 1.0)

    def test_rejects_nonpositive(self) -> None:
        with self.assertRaises(ValueError):
            sizing.corpus_tokens(0.0)


class TestCompute(unittest.TestCase):
    def test_six_n_d_matches_llama3(self) -> None:
        # 6 x 405e9 x 15.6e12 = 3.79e25, reported 3.8e25
        flops = sizing.training_flops(405e9, 15.6e12)
        self.assertAlmostEqual(flops / 3.8e25, 1.0, delta=0.01)

    def test_llama2_utilisation(self) -> None:
        tp = sizing.effective_throughput(sizing.training_flops(70e9, 2e12), 1_720_320)
        self.assertAlmostEqual(tp / sizing.A100_PEAK, 0.435, places=3)

    def test_cpt_hours_scales_reported_run(self) -> None:
        # The full Llama 3.1 8B run back from the formula
        self.assertAlmostEqual(sizing.cpt_hours("8B", 15e12, 1), 1.46e6)
        # One exposure of 1e11 tokens on 70B: 7.0e6 / 150
        self.assertAlmostEqual(sizing.cpt_hours("70B", 1e11, 1), 7.0e6 / 150)
        self.assertAlmostEqual(sizing.cpt_hours("70B", 1e11, 100), 7.0e6 / 1.5)

    def test_embedding_flops(self) -> None:
        self.assertEqual(sizing.forward_flops(0.6e9, 1e12), 1.2e21)


class TestCapacity(unittest.TestCase):
    def test_capacity_8b(self) -> None:
        self.assertEqual(sizing.capacity_bits(8e9, 2.0), 1.6e10)

    def test_tokens_per_fact(self) -> None:
        # 70B at 2 bits: 7e9 facts of 20 bits; 7e11 tokens -> 100 tokens per fact
        self.assertAlmostEqual(sizing.tokens_per_fact(70e9, 2.0, 7e11), 100.0)


class TestBreakEven(unittest.TestCase):
    def test_model_size_cancels(self) -> None:
        d, m, ctx = 5e11, 100, 5120
        q = sizing.break_even_queries(d, m, ctx)
        for n in (8e9, 70e9):
            training = sizing.training_flops(n, d * m)
            reading = q * sizing.forward_flops(n, ctx)
            self.assertAlmostEqual(training / reading, 1.0)

    def test_value(self) -> None:
        self.assertAlmostEqual(sizing.break_even_queries(5.12e11, 1, 5120), 3e8)


class TestIndex(unittest.TestCase):
    def test_sizes(self) -> None:
        s = sizing.index_size(512e9)
        self.assertEqual(s.chunks, 1e9)
        self.assertEqual(s.float32, 1e9 * 1024 * 4)
        self.assertEqual(s.binary, 1e9 * 128)
        self.assertEqual(s.pq_codes, 32e9)
        self.assertEqual(s.text, 512e9 * 4)


class TestFormat(unittest.TestCase):
    def test_fmt(self) -> None:
        self.assertEqual(sizing.fmt(51_461.3), "51,500")
        self.assertEqual(sizing.fmt(5.2927), "5.29")
        self.assertEqual(sizing.fmt(0.0385), "0.0385")
        self.assertEqual(sizing.fmt(2e15), "2.00e+15")


if __name__ == "__main__":
    unittest.main()
