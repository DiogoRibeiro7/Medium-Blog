"""Synthetic tests for the paired-t inversion and local CSV audit."""

import math
import unittest

from scipy.stats import nct, norm

from paired_t_inference import (
    audit_csv,
    dz_interval,
    minimum_margin,
    rounding_audit,
    signed_t_bounds,
)

HEADER = (
    "endpoint_record_id,n_paired_endpoint_assumed,sucrose_mean,"
    "aspartame_mean,sucrose_sd,aspartame_sd,t_abs_printed,p_interpretation\n"
)


class PairedTInferenceTests(unittest.TestCase):
    def test_zero_statistic_matches_normal_quantile(self) -> None:
        lower, upper = dz_interval(0, 25)
        expected = float(norm.ppf(0.95)) / 5
        self.assertAlmostEqual(lower, -expected, places=10)
        self.assertAlmostEqual(upper, expected, places=10)

    def test_inversion_matches_noncentral_cdf(self) -> None:
        lower, upper = dz_interval(1.7, 24, 0.95)
        self.assertAlmostEqual(nct.cdf(1.7, 23, lower * math.sqrt(24)), 0.975)
        self.assertAlmostEqual(nct.cdf(1.7, 23, upper * math.sqrt(24)), 0.025)

    def test_reflection_and_widening(self) -> None:
        positive = dz_interval(1.2, 20)
        negative = dz_interval(-1.2, 20)
        self.assertAlmostEqual(positive[0], -negative[1])
        self.assertAlmostEqual(positive[1], -negative[0])
        wide = dz_interval(1.2, 20, 0.95)
        self.assertLess(wide[0], positive[0])
        self.assertGreater(wide[1], positive[1])

    def test_rounding_sign(self) -> None:
        self.assertEqual(signed_t_bounds("1.20", "2.0", "1.0"), (1.195, 1.205))
        self.assertEqual(signed_t_bounds("1.20", "1.0", "2.0"), (-1.205, -1.195))
        self.assertEqual(signed_t_bounds("0.00", "1.0", "1.0"), (-0.005, 0.005))
        self.assertEqual(signed_t_bounds("0.5", "1.0", "1.02"), (-0.55, 0.55))

    def test_rounding_envelope_and_threshold(self) -> None:
        result = rounding_audit("0.25", "0.0", "1.0", 32)
        self.assertAlmostEqual(result["absolute_dz_nominal"], 0.25 / math.sqrt(32))
        self.assertLessEqual(result["minimum_margin_best_rounding"], result["minimum_margin_nominal"])
        self.assertGreaterEqual(
            result["minimum_margin_worst_rounding"], result["minimum_margin_nominal"]
        )
        self.assertEqual(result["ci90_rounding_envelope"][0], dz_interval(-0.255, 32)[0])

    def test_ambiguous_sign_does_not_allow_zero_magnitude(self) -> None:
        result = rounding_audit("0.5", "1.0", "1.02", 25)
        self.assertEqual(result["signed_t_rounding_bounds"], [-0.55, 0.55])
        self.assertAlmostEqual(result["minimum_margin_best_rounding"], minimum_margin(0.45, 25))
        self.assertGreater(result["minimum_margin_best_rounding"], minimum_margin(0, 25))

    def test_small_sample_equivalence_limit(self) -> None:
        # Even an exactly zero observed effect cannot demonstrate narrow equivalence.
        self.assertGreater(minimum_margin(0.0, 12), 0.3)
        result = rounding_audit("0.00", "1.0", "1.0", 12)
        self.assertFalse(result["equivalence"]["0.30"]["any_rounding_value"])

    def test_zero_placeholder_and_valid_zero_differ(self) -> None:
        payload = (
            HEADER
            + "A,25,0.00,0.00,0.00,0.00,0.00,all-zero-printed-undefined-test\n"
            + "B,25,2.0,2.0,1.0,1.0,0.00,two-sided-reported\n"
        ).encode()
        result = audit_csv(payload)
        self.assertEqual(result["source_rows"], 2)
        self.assertEqual(result["analysed_rows"], 1)
        self.assertEqual(result["exclusions"][0]["id"], "A")
        self.assertEqual(result["rows"][0]["p_two_sided_nominal"], 1.0)
        self.assertEqual(result["equivalence_counts"]["0.30"]["nominal"], 0)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            dz_interval(1.0, True)
        with self.assertRaises(ValueError):
            dz_interval(math.nan, 10)
        with self.assertRaises(ValueError):
            signed_t_bounds("-0.20", "1.0", "0.0")
        with self.assertRaises(ValueError):
            rounding_audit("-0.5", "1.0", "0.0", 16)
        with self.assertRaises(ValueError):
            audit_csv(b"id,n\nA,10\n")
        with self.assertRaises(ValueError):
            audit_csv((HEADER + "A,12,1,1,1,1,0,unknown\n").encode())
        duplicate = "A,12,1,1,1,1,0,two-sided-reported\n"
        with self.assertRaises(ValueError):
            audit_csv((HEADER + duplicate + duplicate).encode())


if __name__ == "__main__":
    unittest.main()
