"""Deterministic synthetic checks for construct-level dependence sensitivity."""

import math
import unittest

from construct_dependence import (
    Endpoint,
    audit_csv,
    dependence_se_bounds,
    summarize_construct,
)

HEADER = (
    "report_id,cohort_id,construct,endpoint_id,n_complete_assumed,"
    "mean_target,sd_target,mean_comparator,sd_comparator,"
    "rho_reference,rho_lower,rho_upper\n"
)


class ConstructDependenceTests(unittest.TestCase):
    def test_equal_variance_known_answer(self) -> None:
        endpoint = Endpoint(20, 1.0, 2.0, 0.0, 2.0, 0.5, 0.0, 1.0)
        self.assertAlmostEqual(endpoint.effect, 0.5)
        expected = 2 * (1 - 0.5) / 20 + 0.5**2 * (1 + 0.5**2) / (4 * 19)
        self.assertAlmostEqual(endpoint.variance(0.5), expected)

    def test_unequal_variance_wishart_terms(self) -> None:
        endpoint = Endpoint(25, 4.0, 2.0, 1.0, 3.0, 0.4, -1.0, 1.0)
        a = (4 + 9) / 2
        c = 0.4 * 2 * 3
        v_d = (4 + 9 - 2 * c) / 25
        v_a = (4**2 + 9**2 + 2 * c**2) / (2 * 24)
        expected = v_d / a + 3**2 * v_a / (4 * a**3)
        self.assertAlmostEqual(endpoint.variance(0.4), expected)

    def test_scale_and_direction_invariance(self) -> None:
        a = Endpoint(15, 2.0, 1.0, 1.0, 2.0, 0.4, 0.0, 0.8)
        b = Endpoint(15, 200.0, 100.0, 100.0, 200.0, 0.4, 0.0, 0.8)
        c = Endpoint(15, 1.0, 2.0, 2.0, 1.0, 0.4, 0.0, 0.8)
        self.assertAlmostEqual(a.effect, b.effect)
        self.assertAlmostEqual(a.effect, -c.effect)
        self.assertAlmostEqual(a.variance(0.4), b.variance(0.4))
        self.assertAlmostEqual(a.variance(0.4), c.variance(0.4))

    def test_quadratic_extrema_interior(self) -> None:
        endpoint = Endpoint(10, 5.0, 1.0, 0.0, 1.0, 0.4, -1.0, 1.0)
        vertex = 4 * 9 / (10 * 25)
        lo, hi = endpoint.variance_bounds()
        self.assertAlmostEqual(lo, endpoint.variance(vertex))
        self.assertAlmostEqual(hi, endpoint.variance(-1))
        for i in range(101):
            value = endpoint.variance(-1 + 2 * i / 100)
            self.assertGreaterEqual(value, lo - 1e-12)
            self.assertLessEqual(value, hi + 1e-12)

    def test_polygon_bounds(self) -> None:
        self.assertEqual(dependence_se_bounds([3.0]), (3.0, 3.0))
        self.assertEqual(dependence_se_bounds([3.0, 1.0]), (2.0, 4.0))
        self.assertEqual(dependence_se_bounds([2.0, 2.0, 2.0]), (0.0, 6.0))
        self.assertEqual(dependence_se_bounds([0.0, 0.0]), (0.0, 0.0))

    def test_identical_endpoints_do_not_guarantee_precision_gain(self) -> None:
        endpoint = Endpoint(16, 0.2, 1.0, 0.0, 1.0, 0.5, 0.0, 0.9)
        result = summarize_construct([endpoint] * 4)
        se = math.sqrt(endpoint.variance(0.5))
        self.assertAlmostEqual(result["reference_independence_se"], se / 2)
        self.assertAlmostEqual(result["reference_psd_se_upper"], se)
        self.assertAlmostEqual(result["reference_dependence_inflation"], 2.0)
        self.assertGreaterEqual(
            result["correlation_range_psd_se_upper"], result["reference_psd_se_upper"]
        )

    def test_grouping_keeps_cohorts_and_constructs_separate(self) -> None:
        payload = (
            HEADER
            + "R,C1,A,E1,16,1,1,0,1,0.5,0,1\n"
            + "R,C1,A,E2,16,2,1,0,1,0.5,0,1\n"
            + "R,C1,B,E3,16,0,1,1,1,0.5,0,1\n"
            + "R,C2,A,E1,16,0,1,0,1,0.5,0,1\n"
        ).encode()
        result = audit_csv(payload)
        self.assertEqual(result["source_endpoint_count"], 4)
        self.assertEqual(result["construct_group_count"], 3)
        self.assertAlmostEqual(result["groups"][0]["effect_equal_weight"], 1.5)
        self.assertEqual(result["groups"][0]["endpoint_ids"], ["E1", "E2"])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Endpoint(True, 0, 1, 0, 1, 0.5, 0, 1)
        with self.assertRaises(ValueError):
            Endpoint(10, 0, 0, 0, 1, 0.5, 0, 1)
        with self.assertRaises(ValueError):
            Endpoint(10, 0, 1, 0, 1, 0.9, 0, 0.8)
        with self.assertRaises(ValueError):
            dependence_se_bounds([math.nan])
        with self.assertRaises(ValueError):
            summarize_construct([])
        row = "R,C1,A,E1,16,1,1,0,1,0.5,0,1\n"
        with self.assertRaises(ValueError):
            audit_csv((HEADER + row + row).encode())
        with self.assertRaises(ValueError):
            audit_csv((HEADER + row + row.replace("R,C1", "R2,C1")).encode())
        with self.assertRaises(ValueError):
            audit_csv(b"endpoint_id\nE1\n")


if __name__ == "__main__":
    unittest.main()
