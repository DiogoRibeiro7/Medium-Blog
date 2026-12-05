"""Reanalyse published CFPB aggregates; never infer or fabricate microdata."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "published-benchmarks" / "source.json"
EXPECTED = ROOT / "published-benchmarks" / "results.json"
GROUPS = ("site_built", "mh_mortgage", "chattel")
LENDERS = ("specialty", "mixed", "traditional")


def payment(principal: float, annual_pct: float, years: int) -> float:
    """Fixed-rate, fully amortizing monthly payment; no fees or prepayments."""
    if not math.isfinite(principal) or principal <= 0:
        raise ValueError("Principal must be finite and positive")
    if not math.isfinite(annual_pct) or annual_pct < 0:
        raise ValueError("Rate must be finite and nonnegative")
    if type(years) is not int or years <= 0:
        raise ValueError("Term must be a positive whole number of years")
    n = 12 * years
    rate = annual_pct / 1200
    if rate == 0:
        return principal / n
    return principal * rate / (-math.expm1(-n * math.log1p(rate)))


def decided_denial_pct(originated: int, approved: int, denied: int) -> float:
    """Calculate denial among the three decided application outcomes only."""
    counts = (originated, approved, denied)
    if any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
        raise ValueError("Need nonnegative integer counts and positive total")
    return 100 * denied / sum(counts)


def concentration(
    total: int, first: int, second: int, rounding_unit: int,
) -> dict[str, float]:
    """Partial HHI bounds from rounded affiliate counts, not full market HHI.

    Each displayed count is assumed rounded to the nearest rounding_unit.
    The inclusive endpoints conservatively cover either tie convention.
    Both affiliates belong to the same parent; combining them adds 2*s1*s2.
    """
    half = rounding_unit / 2
    if (total <= 0 or rounding_unit <= 0 or first < half or second < half
            or first + second + 2 * half > total):
        raise ValueError("Inconsistent concentration inputs")

    def pct(count: float) -> float:
        return 100 * count / total

    lo1, hi1 = pct(first - half), pct(first + half)
    lo2, hi2 = pct(second - half), pct(second + half)
    s1, s2 = pct(first), pct(second)
    return {
        "affiliate_combined_share_pct_midpoint": round(s1 + s2, 4),
        "affiliate_combined_share_pct_min": round(lo1 + lo2, 4),
        "affiliate_combined_share_pct_max": round(hi1 + hi2, 4),
        "parent_hhi_contribution_midpoint": round((s1 + s2) ** 2, 4),
        "parent_hhi_contribution_min": round((lo1 + lo2) ** 2, 4),
        "parent_hhi_contribution_max": round((hi1 + hi2) ** 2, 4),
        "separate_filer_hhi_contribution_midpoint": round(s1**2 + s2**2, 4),
        "hhi_aggregation_increment_midpoint": round(2 * s1 * s2, 4),
        "hhi_aggregation_increment_min": round(2 * lo1 * lo2, 4),
        "hhi_aggregation_increment_max": round(2 * hi1 * hi2, 4),
    }


def compute(data: dict[str, Any]) -> dict[str, Any]:
    """Return descriptive contrasts, partial bounds and standardized scenarios."""
    prices, decisions = data["pricing"], data["decisions"]
    base, chattel = prices["mh_mortgage"], prices["chattel"]
    principal = 60_000
    scenarios = []
    for years in (10, 15, 20, 25, 30):
        monthly = {key: payment(principal, prices[key]["interest_pct"], years)
                   for key in GROUPS}
        scenarios.append({
            "years": years,
            "monthly_usd": {key: round(value, 2) for key, value in monthly.items()},
            "total_interest_usd": {
                key: round(12 * years * value - principal, 2)
                for key, value in monthly.items()
            },
            "chattel_extra_interest_vs_mh_usd": round(
                12 * years * (monthly["chattel"] - monthly["mh_mortgage"]), 2
            ),
            "chattel_principal_pct_at_equal_mh_payment": round(
                100 * monthly["mh_mortgage"] / monthly["chattel"], 4
            ),
        })
    # Equal principal and term isolate the rate difference in the scenario.
    # Do not combine group medians and describe the result as an actual borrower.
    d = data["direct_owners"]
    direct_owner_gaps = {key: round(d["chattel"][key] - d["mh_mortgage"][key], 4)
                         for key in d["chattel"]}
    lender = data["lender_categories"]
    total_direct_chattel = sum(lender[key]["direct_owner_chattel_n"] for key in LENDERS)
    total_lenders = sum(lender[key]["lenders"] for key in LENDERS)
    total_mh_loans = sum(lender[key]["mh_loans"] for key in LENDERS)
    decision_rates = {}
    for key in GROUPS:
        row = decisions[key]
        # Figure 2 does not label the small approved-but-not-accepted
        # site-built slice. Preserve missingness instead of reconstructing it.
        decision_rates[key] = (
            None if row["approved_not_accepted"] is None
            else round(decided_denial_pct(row["originated"], row["approved_not_accepted"],
                                          row["denied"]), 4)
        )
    c = data["clayton"]
    return {
        "analysis_type": "secondary analysis of published aggregates",
        "activity_year": data["activity_year"],
        "source_url": data["url"],
        "pricing_gap_chattel_minus_mh": {
            "interest_pp": round(chattel["interest_pct"] - base["interest_pct"], 4),
            "rate_spread_pp": round(chattel["spread_pp"] - base["spread_pp"], 4),
            "hpml_pp": round(chattel["hpml_pct"] - base["hpml_pct"], 4),
            "hoepa_pp": round(chattel["hoepa_pct"] - base["hoepa_pct"], 4),
        },
        "denial_decided_pct": decision_rates,
        "denial_all_pct_published": {key: decisions[key]["denial_all_pct"] for key in GROUPS},
        "direct_owner_median_gaps_chattel_minus_mh": direct_owner_gaps,
        "direct_owner_chattel_specialty_vs_traditional_pp": round(
            lender["specialty"]["direct_owner_chattel_pct"]
            - lender["traditional"]["direct_owner_chattel_pct"], 4
        ),
        "direct_owner_chattel_specialty_vs_traditional_ratio": round(
            lender["specialty"]["direct_owner_chattel_pct"]
            / lender["traditional"]["direct_owner_chattel_pct"], 4
        ),
        "direct_owner_chattel_count_in_table10": total_direct_chattel,
        "specialty_share_of_table10_direct_owner_chattel_pct": round(
            100 * lender["specialty"]["direct_owner_chattel_n"] / total_direct_chattel, 4
        ),
        "specialty_share_of_table10_lenders_pct": round(
            100 * lender["specialty"]["lenders"] / total_lenders, 4
        ),
        "specialty_share_of_table10_mh_loans_pct": round(
            100 * lender["specialty"]["mh_loans"] / total_mh_loans, 4
        ),
        "superprime_approval_gap_chattel_minus_mh_pp": (
            data["superprime_approval_pct"]["chattel"] - data["superprime_approval_pct"]["mh_mortgage"]
        ),
        "clayton_hhi_partial": concentration(
            c["chattel_originations"], c["twenty_first_chattel_count_rounded"],
            c["vanderbilt_chattel_count_rounded"], c["figure_count_rounding_unit"]
        ),
        "amortization_principal_usd": principal,
        "amortization_scenarios": scenarios,
    }


def render(data: dict[str, Any], result: dict[str, Any], out: Path) -> None:
    """Create three source-labelled figures; print mode uses 117 mm PDF."""
    import os

    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    print_mode = os.environ.get("BOOKFIG_MEDIA") == "print"
    size = (117 / 25.4, 3.2) if print_mode else (8.5, 4.6)
    plt.rcParams.update({"font.size": 7 if print_mode else 10})
    out.mkdir(parents=True, exist_ok=True)
    suffix = "pdf" if print_mode else "png"
    labels = ["Site-built", "MH mortgage", "Chattel"]

    def save(fig: Any, ax: Any, name: str, caption: str) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.5, 0.02, caption, ha="center", fontsize=6 if print_mode else 9)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(out / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=size)
    values = [data["pricing"][key]["interest_pct"] for key in GROUPS]
    bars = ax.bar(labels, values, color=["#7A8792", "#37728A", "#AF663D"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Median annual interest rate (%)")
    ax.set_title("2019 manufactured housing financing")
    save(fig, ax, "published_pricing", "Source: CFPB (2021), Table 6. Published medians.")

    fig, ax = plt.subplots(figsize=size)
    values = [data["lender_categories"][key]["direct_owner_chattel_pct"] for key in LENDERS]
    bars = ax.bar(["MH specialists", "Mixed", "Traditional"], values,
                  color=["#AF663D", "#37728A", "#7A8792"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 65)
    ax.set_ylabel("Direct owners receiving chattel (%)")
    ax.set_title("Financing choice varies with lender specialization")
    save(fig, ax, "published_direct_owners", "Source: CFPB (2021), Table 10. Unadjusted shares.")

    fig, ax = plt.subplots(figsize=size)
    rows = result["amortization_scenarios"]
    years = [row["years"] for row in rows]
    for key, label, color in zip(GROUPS, labels, ["#7A8792", "#37728A", "#AF663D"], strict=True):
        ax.plot(years, [row["total_interest_usd"][key] for row in rows],
                marker="o", label=label, color=color)
    ax.set_xlabel("Loan term (years)")
    ax.set_ylabel("Nominal interest over term (USD)")
    ax.set_title("Same $60,000 principal, different median rates")
    ax.legend(frameon=False)
    save(fig, ax, "published_amortization", "Illustrative fixed-rate scenarios; no fees or defaults.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against committed results")
    parser.add_argument("--output", type=Path, default=EXPECTED)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    result = compute(data)
    if args.check:
        if result != json.loads(EXPECTED.read_text(encoding="utf-8")):
            raise SystemExit("Committed published benchmark results differ")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                               encoding="utf-8")
    if args.figures is not None:
        render(data, result, args.figures)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
