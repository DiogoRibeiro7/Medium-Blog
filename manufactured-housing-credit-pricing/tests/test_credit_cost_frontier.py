"""Check closed-form cases, probability conservation and reproducible scenarios."""

import json
import unittest
from dataclasses import replace

from credit_cost_frontier import CONFIG, EXPECTED, ROOT, Loan, compute, equal_npv_pd, evaluate, monthly_probability


class CreditCostTests(unittest.TestCase):
    def setUp(self) -> None:
        self.loan = Loan(60000, 20, 4.9, 0, .4, 0, 4.9, 0, 0)

    def test_no_default_at_coupon(self) -> None:
        self.assertAlmostEqual(evaluate(self.loan)["npv_usd"], 0, places=7)
        self.assertEqual(evaluate(self.loan)["maturity_probability"], 1)

    def test_first_month_default_and_prepay(self) -> None:
        factor = 1 + self.loan.annual_required_yield_pct / 1200
        default = evaluate(replace(self.loan, annual_default_probability=1))
        self.assertAlmostEqual(default["npv_usd"], 36000 / factor - 60000, places=7)
        self.assertAlmostEqual(default["pv_credit_losses_usd"], 24000 / factor, places=7)
        self.assertEqual(default["lifetime_default_probability"], 1)
        prepay = evaluate(replace(self.loan, annual_conditional_prepay_probability=1))
        self.assertAlmostEqual(prepay["npv_usd"], 60000 / factor - 60000, places=7)
        self.assertEqual(prepay["lifetime_prepay_probability"], 1)

    def test_probability_conversion_and_conservation(self) -> None:
        q = monthly_probability(.12)
        self.assertAlmostEqual(1 - (1 - q) ** 12, .12)
        result = evaluate(replace(self.loan, annual_default_probability=.04,
                                  annual_conditional_prepay_probability=.05))
        self.assertAlmostEqual(sum(result[k] for k in ("lifetime_default_probability",
                               "lifetime_prepay_probability", "maturity_probability")), 1)
        self.assertGreater(result["pv_credit_losses_usd"], 0)

    def test_equal_npv_root_and_no_solution(self) -> None:
        loan = replace(self.loan, coupon_pct=8.6, annual_required_yield_pct=3.5)
        target = evaluate(replace(loan, annual_default_probability=.03))["npv_usd"]
        status, root = equal_npv_pd(loan, target)
        self.assertEqual(status, "interior_equal_npv")
        self.assertIsNotNone(root)
        self.assertAlmostEqual(root, .03, places=9)
        self.assertEqual(equal_npv_pd(loan, 1_000_000), ("below_target_at_zero", None))
        self.assertEqual(equal_npv_pd(loan, -1_000_000), ("above_target_at_one", None))

    def test_costs_and_risk_reduce_value_in_reference_scenario(self) -> None:
        loan = replace(self.loan, coupon_pct=8.6, annual_default_probability=.03)
        base = evaluate(loan)["npv_usd"]
        for modified in (replace(loan, loss_given_default=.6),
                         replace(loan, annual_default_probability=.05),
                         replace(loan, annual_required_yield_pct=5.9),
                         replace(loan, annual_servicing_usd=240),
                         replace(loan, upfront_cost_usd=1000)):
            self.assertLess(evaluate(modified)["npv_usd"], base)

    def test_input_guards_and_committed_results(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.loan, annual_default_probability=1.1)
        with self.assertRaises(ValueError):
            replace(self.loan, annual_required_yield_pct=float("nan"))
        with self.assertRaises(ValueError):
            monthly_probability(-.1)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        source = json.loads((ROOT / "published-benchmarks/source.json").read_text(encoding="utf-8"))
        result = compute(cfg, source)
        self.assertEqual(result, json.loads(EXPECTED.read_text(encoding="utf-8")))
        self.assertEqual(len(result["frontier"]), 12)
        self.assertEqual(len(result["npv_grid"]), 60)


if __name__ == "__main__":
    unittest.main()
