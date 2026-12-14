"""Offline checks of the real-data validation helpers (no download, deterministic fixtures)."""
from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import real_data as rd


class TestRealData(unittest.TestCase):
    def test_load_keeps_first_copy_of_each_row(self) -> None:
        header = '\t'.join(rd.COLUMNS)
        row = '\t'.join(['1']*12)
        other = '\t'.join(['2']*12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'t.tsv.gz'
            path.write_bytes(gzip.compress(f'{header}\n{row}\n{other}\n{row}\n'.encode()))
            data, dropped = rd.load(path)
        self.assertEqual(dropped, 1)
        np.testing.assert_array_equal(data, [[1.]*12, [2.]*12])

    def test_split_sizes_disjoint_and_reproducible(self) -> None:
        data = np.arange(1359*12, dtype=float).reshape(1359, 12)
        a = rd.split(data, 'Red', 11)
        b = rd.split(data, 'Red', 11)
        self.assertEqual([len(x) for x in a], list(rd.SIZES['Red']))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        rows = np.concatenate(a)[:, 0]
        self.assertEqual(len(np.unique(rows)), len(rows))
        self.assertFalse(np.array_equal(rd.split(data, 'Red', 23)[0], a[0]))

    def test_invalid_rate_flags_each_constraint(self) -> None:
        good = np.ones((1, 12))
        good[0, rd.FREE], good[0, rd.TOTAL], good[0, rd.TARGET] = 10., 30., 6.
        cases = [(rd.CITRIC, -.1), (rd.CITRIC, 0.), (0, 0.), (rd.FREE, 31.), (rd.TARGET, 11.), (rd.TARGET, -1.)]
        mu, sd = np.zeros(12), np.ones(12)
        self.assertEqual(rd.invalid_rate(good, mu, sd), 0.)
        for column, value in cases:
            x = good.copy()
            x[0, column] = value
            self.assertEqual(rd.invalid_rate(x, mu, sd), float(column != rd.CITRIC or value < 0), (column, value))

    def test_vae_width_and_likelihood_sampling(self) -> None:
        torch.manual_seed(0)
        net = rd.VAE(12).double()
        z, eps = torch.zeros(5, 4, dtype=torch.float64), torch.ones(5, 12, dtype=torch.float64)
        mu, lv = net.decode(z)
        out = net.generate(z, eps)
        self.assertEqual(out.shape, (5, 12))
        np.testing.assert_allclose(out, (mu+torch.exp(lv/2)).detach().numpy())


if __name__ == '__main__':
    unittest.main()
