"""Synthetic regression tests for numerically stable paired-t inversion."""

import math
import unittest
from unittest.mock import patch

from scipy.stats import nct, norm

from paired_t_inference import dz_interval


class NoncentralTStabilityTests(unittest.TestCase):
    def test_reflection_at_fractional_statistics(self) -> None:
        """Check both confidence limits over a generic fractional grid."""
        for magnitude in (0.005, 0.615, 1.615, 2.015):
            for level in (0.9, 0.95):
                with self.subTest(magnitude=magnitude, level=level):
                    positive = dz_interval(magnitude, 16, level)
                    negative = dz_interval(-magnitude, 16, level)
                    self.assertEqual(negative, (-positive[1], -positive[0]))
                    tail = (1 - level) / 2
                    self.assertAlmostEqual(nct.cdf(magnitude, 15, positive[0] * 4), 1 - tail)
                    self.assertAlmostEqual(nct.cdf(magnitude, 15, positive[1] * 4), tail)

    def test_nonfinite_cdf_uses_integrated_distribution(self) -> None:
        """Force the fallback and compare against a valid fast-path answer."""
        reference = dz_interval(1.5, 16, 0.95)
        with patch("paired_t_inference.nct.cdf", return_value=math.nan):
            calculated = dz_interval(1.5, 16, 0.95)
            zero = dz_interval(0.0, 25, 0.90)
        for actual, expected in zip(calculated, reference, strict=True):
            self.assertAlmostEqual(actual, expected, places=8)
        expected = float(norm.ppf(0.95)) / 5
        self.assertAlmostEqual(zero[0], -expected, places=9)
        self.assertAlmostEqual(zero[1], expected, places=9)


if __name__ == "__main__":
    unittest.main()
