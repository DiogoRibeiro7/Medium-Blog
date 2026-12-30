"""Constructed cases with known answers for identity.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identity import labour_share, markdown_from_shares, split_labour_share_term  # noqa: E402


class LabourShareTest(unittest.TestCase):
    def test_competitive_benchmark_equals_elasticity(self) -> None:
        # No markup, no markdown: labour is paid its marginal product and the share equals theta.
        self.assertAlmostEqual(labour_share(0.65, 1.0, 1.0), 0.65)

    def test_known_values(self) -> None:
        # theta 0.6, markup 1.2, markdown 1.25: share 0.6 / 1.5 = 0.4.
        self.assertAlmostEqual(labour_share(0.6, 1.2, 1.25), 0.4)

    def test_vectorised(self) -> None:
        s = labour_share(np.array([0.6, 0.7]), np.array([1.0, 1.4]), np.array([1.2, 1.0]))
        np.testing.assert_allclose(s, [0.5, 0.5])

    def test_rejects_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            labour_share(0.6, 0.0, 1.0)


class MarkdownTest(unittest.TestCase):
    def test_recovers_constructed_markdown(self) -> None:
        theta_l, theta_m, mu, nu = 0.55, 0.30, 1.15, 1.40
        alpha_m = theta_m / mu  # competitive materials
        alpha_l = theta_l / (mu * nu)  # labour paid MRPL / nu
        self.assertAlmostEqual(markdown_from_shares(theta_l, alpha_l, theta_m, alpha_m), nu)

    def test_no_wage_setting_power(self) -> None:
        self.assertAlmostEqual(markdown_from_shares(0.5, 0.5 / 1.2, 0.3, 0.3 / 1.2), 1.0)


class SplitTest(unittest.TestCase):
    def test_terms_add_up_exactly(self) -> None:
        ch = split_labour_share_term(0.62, 1.10, 1.30, 0.60, 1.25, 1.45)
        self.assertAlmostEqual(ch.residual(), 0.0, places=10)

    def test_only_markdown_moves(self) -> None:
        ch = split_labour_share_term(0.6, 1.2, 1.2, 0.6, 1.2, 1.5)
        self.assertAlmostEqual(ch.markup, 0.0)
        self.assertAlmostEqual(ch.technology, 0.0)
        self.assertAlmostEqual(ch.markdown, 100.0 * np.log(1.5 / 1.2))
        self.assertAlmostEqual(ch.labour_share_term, ch.markdown)


if __name__ == "__main__":
    unittest.main()
