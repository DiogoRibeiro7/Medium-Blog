"""Illustrative expected cash-flow frontiers for manufactured housing finance.

The observed inputs are contractual-rate medians, not lender-specific returns.
All risk, cost and required-yield parameters are scenarios.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from published_benchmarks import payment

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "credit-cost-frontier" / "assumptions.json"
EXPECTED = ROOT / "credit-cost-frontier" / "results.json"


@dataclass(frozen=True)
class Loan:
    """Fixed-rate loan with constant monthly conditional exit probabilities."""

    principal_usd: float
    term_years: int
    coupon_pct: float
    annual_default_probability: float
    loss_given_default: float
    annual_conditional_prepay_probability: float
    annual_required_yield_pct: float
    annual_servicing_usd: float
    upfront_cost_usd: float

    def __post_init__(self) -> None:
        payment(self.principal_usd, self.coupon_pct, self.term_years)
        for value in (self.annual_default_probability, self.loss_given_default,
                      self.annual_conditional_prepay_probability):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Probabilities and LGD must be in [0, 1]")
        for value in (self.annual_required_yield_pct, self.annual_servicing_usd,
                      self.upfront_cost_usd):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Yield and costs must be finite and nonnegative")


def monthly_probability(annual_probability: float) -> float:
    """Convert a constant annual conditional probability into a monthly one."""
    if not math.isfinite(annual_probability) or not 0 <= annual_probability <= 1:
        raise ValueError("Annual probability must be in [0, 1]")
    if annual_probability == 1:
        return 1.0
    return -math.expm1(math.log1p(-annual_probability) / 12)


def evaluate(loan: Loan) -> dict[str, float]:
    """Expected lender-side NPV; default first, prepay conditional on no default.

    At each month end, a default recovers (1-LGD) times opening principal.
    A prepayment repays opening principal only. Other survivors pay the
    scheduled instalment. All beginning-of-month active loans incur servicing.
    The initial advance and origination cost are paid at time zero. No fees,
    accrued exit interest, recovery lag, tax or post-default cost is modelled.
    """
    instalment = payment(loan.principal_usd, loan.coupon_pct, loan.term_years)
    q = monthly_probability(loan.annual_default_probability)
    p = monthly_probability(loan.annual_conditional_prepay_probability)
    coupon = loan.coupon_pct / 1200
    hurdle = loan.annual_required_yield_pct / 1200
    balance, survival = loan.principal_usd, 1.0
    pv_receipts = pv_servicing = pv_credit_losses = 0.0
    defaults = prepays = matured = 0.0
    for month in range(1, 12 * loan.term_years + 1):
        discount = (1 + hurdle) ** -month
        default_mass = survival * q
        prepay_mass = survival * (1 - q) * p
        scheduled_mass = survival * (1 - q) * (1 - p)
        scheduled = min(instalment, balance * (1 + coupon))
        # Use the final outstanding amount to absorb floating-point rounding.
        if month == 12 * loan.term_years:
            scheduled = balance * (1 + coupon)
            matured = scheduled_mass
        pv_receipts += discount * (
            default_mass * (1 - loan.loss_given_default) * balance
            + prepay_mass * balance + scheduled_mass * scheduled
        )
        pv_credit_losses += discount * default_mass * loan.loss_given_default * balance
        pv_servicing += discount * survival * loan.annual_servicing_usd / 12
        defaults += default_mass
        prepays += prepay_mass
        balance = max(0.0, balance * (1 + coupon) - scheduled)
        survival = scheduled_mass
    if not math.isclose(defaults + prepays + matured, 1.0, abs_tol=1e-10):
        raise ArithmeticError("Exit probability mass does not close")
    return {
        "npv_usd": pv_receipts - pv_servicing - loan.principal_usd - loan.upfront_cost_usd,
        "pv_credit_losses_usd": pv_credit_losses,
        "pv_servicing_usd": pv_servicing,
        "lifetime_default_probability": defaults,
        "lifetime_prepay_probability": prepays,
        "maturity_probability": matured,
    }


def equal_npv_pd(loan: Loan, target_npv: float) -> tuple[str, float | None]:
    """Solve for an annual conditional default probability with equal NPV.

    Use a monotonicity check on the model grid; reject non-monotone cases
    instead of interpreting a potentially ambiguous root. Endpoint statuses
    mean no interior equality in the specified model, not an observed risk.
    """
    if not math.isfinite(target_npv):
        raise ValueError("Target NPV must be finite")

    def gap(pd: float) -> float:
        return evaluate(replace(loan, annual_default_probability=pd))["npv_usd"] - target_npv

    sampled = [gap(i / 100) for i in range(101)]
    if any(b > a + 1e-7 for a, b in zip(sampled, sampled[1:])):
        raise ValueError("NPV is not monotone on the probability check grid")
    if abs(sampled[0]) < 1e-7:
        return "equal_at_zero", 0.0
    if abs(sampled[-1]) < 1e-7:
        return "equal_at_one", 1.0
    if sampled[0] < 0:
        return "below_target_at_zero", None
    if sampled[-1] > 0:
        return "above_target_at_one", None
    lo, hi = 0.0, 1.0
    for _ in range(48):
        middle = (lo + hi) / 2
        if gap(middle) > 0:
            lo = middle
        else:
            hi = middle
    answer = (lo + hi) / 2
    if abs(gap(answer)) > 1e-5:
        raise ArithmeticError("Equality root does not reproduce target NPV")
    return "interior_equal_npv", answer


def compute(config: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the same principal/term and transparent alternative cost scenarios."""
    principal, term = config["principal_usd"], config["term_years"]
    mortgage = Loan(principal, term, source["pricing"]["mh_mortgage"]["interest_pct"],
                    **config["mortgage"])
    baseline = evaluate(mortgage)
    rate = source["pricing"]["chattel"]["interest_pct"]
    target = baseline["npv_usd"]

    def chattel(lgd: float, yield_gap: float, pd: float = 0) -> Loan:
        return Loan(principal, term, rate, pd, lgd,
                    annual_required_yield_pct=mortgage.annual_required_yield_pct + yield_gap,
                    **config["chattel"])

    def rounded_evaluation(loan: Loan) -> dict[str, float]:
        result = evaluate(loan)
        return {key: round(value, 6 if "probability" in key else 2)
                for key, value in result.items()}

    def boundary(loan: Loan) -> dict[str, Any]:
        status, pd = equal_npv_pd(loan, target)
        lifetime = None if pd is None else evaluate(
            replace(loan, annual_default_probability=pd)
        )["lifetime_default_probability"]
        return {"status": status, "equal_npv_annual_pd_pct": None if pd is None else round(100 * pd, 5),
                "implied_lifetime_default_pct": None if lifetime is None else round(100 * lifetime, 5)}

    frontier, grid, sensitivity = [], [], []
    for gap in config["required_yield_premium_pp"]:
        for lgd in config["loss_given_default_grid"]:
            loan = chattel(lgd, gap)
            frontier.append({"yield_premium_pp": gap, "lgd_pct": 100 * lgd, **boundary(loan)})
            for pd in config["annual_default_probability_grid"]:
                evaluated = evaluate(replace(loan, annual_default_probability=pd))
                grid.append({
                    "yield_premium_pp": gap, "lgd_pct": 100 * lgd, "annual_pd_pct": 100 * pd,
                    "chattel_npv_usd": round(evaluated["npv_usd"], 2),
                    "npv_difference_vs_mortgage_usd": round(evaluated["npv_usd"] - target, 2),
                })
    for scenario in config["sensitivities"]:
        loan = replace(chattel(scenario["loss_given_default"], scenario["yield_premium_pp"]),
                       annual_conditional_prepay_probability=scenario["prepay"],
                       annual_servicing_usd=scenario["servicing"],
                       upfront_cost_usd=scenario["upfront"])
        sensitivity.append({"label": scenario["label"], **boundary(loan)})
    return {
        "analysis_type": "illustrative expected discounted cash flows; not estimated profit or risk",
        "activity_year_of_rate_benchmarks": source["activity_year"],
        "principal_usd": principal, "term_years": term,
        "mortgage_coupon_pct": mortgage.coupon_pct, "chattel_coupon_pct": rate,
        "mortgage_scenario": rounded_evaluation(mortgage),
        "frontier": frontier, "npv_grid": grid, "one_at_a_time_sensitivity": sensitivity,
    }


def render(result: dict[str, Any], out: Path) -> None:
    """Render a break-even boundary and scenario heatmap, not empirical estimates."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    print_mode = os.environ.get("BOOKFIG_MEDIA") == "print"
    size = (117 / 25.4, 3.2) if print_mode else (8.5, 4.7)
    plt.rcParams.update({"font.size": 7 if print_mode else 10})
    out.mkdir(parents=True, exist_ok=True)
    suffix = "pdf" if print_mode else "png"
    fig, ax = plt.subplots(figsize=size)
    for gap in sorted({row["yield_premium_pp"] for row in result["frontier"]}):
        rows = [row for row in result["frontier"] if row["yield_premium_pp"] == gap]
        ax.plot([row["lgd_pct"] for row in rows],
                [float("nan") if row["equal_npv_annual_pd_pct"] is None
                 else row["equal_npv_annual_pd_pct"] for row in rows],
                marker="o", label=f"+{gap:g} pp required yield")
    ax.set_xlabel("Assumed loss given default (%)")
    ax.set_ylabel("Equal-NPV annual conditional PD (%)")
    ax.set_title("Default risk required to match the mortgage scenario")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .02, "Illustrative assumptions; 2019 median coupons, same $60k and 20-year term.",
             ha="center", fontsize=6 if print_mode else 8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(out / f"equal_npv_frontier.{suffix}", dpi=180)
    plt.close(fig)

    rows = [row for row in result["npv_grid"] if row["yield_premium_pp"] == 1]
    lgds = sorted({row["lgd_pct"] for row in rows})
    pds = sorted({row["annual_pd_pct"] for row in rows})
    cells = {(row["lgd_pct"], row["annual_pd_pct"]): row["npv_difference_vs_mortgage_usd"]
             for row in rows}
    values = [[cells[lgd, pd] / 1000 for pd in pds] for lgd in lgds]
    bound = max(abs(value) for row in values for value in row) or 1
    fig, ax = plt.subplots(figsize=size)
    im = ax.imshow(values, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(pds)), [f"{pd:g}" for pd in pds])
    ax.set_yticks(range(len(lgds)), [f"{lgd:g}" for lgd in lgds])
    for y, row in enumerate(values):
        for x, val in enumerate(row):
            ax.text(x, y, f"{val:+.1f}", ha="center", va="center",
                    color="white" if abs(val) > .65 * bound else "black")
    ax.set_xlabel("Assumed annual conditional PD (%)")
    ax.set_ylabel("Assumed LGD (%)")
    ax.set_title("Chattel minus mortgage NPV (+1 pp required yield)")
    fig.colorbar(im, ax=ax, label="Difference (USD thousands)")
    fig.text(.5, .02, "Scenario NPV, not observed profit or an estimate of economic rents.",
             ha="center", fontsize=6 if print_mode else 8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(out / f"npv_sensitivity.{suffix}", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    source = json.loads((ROOT / "published-benchmarks/source.json").read_text(encoding="utf-8"))
    result = compute(config, source)
    if args.check:
        if result != json.loads(EXPECTED.read_text(encoding="utf-8")):
            raise SystemExit("Committed credit-cost scenario results differ")
    else:
        EXPECTED.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8")
    if args.figures is not None:
        render(result, args.figures)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
