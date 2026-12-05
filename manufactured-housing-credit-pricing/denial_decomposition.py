"""Decompose published denial gaps and compare financing-market evidence.

Only marginal aggregate counts are available. No joint loan-level adjustment
or causal estimate is made.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "denial-decomposition" / "source.json"
EXPECTED = ROOT / "denial-decomposition" / "results.json"
GROUPS = ("site_built", "mh_mortgage", "chattel")
Count = list[int]


def rate(counts: Count) -> float:
    """Return a denial probability after validating the exact counts."""
    if len(counts) != 2 or any(type(n) is not int for n in counts):
        raise ValueError("Expected integer application and denial counts")
    n, d = counts
    if n <= 0 or not 0 <= d <= n:
        raise ValueError("Invalid application or denial count")
    return d / n


def decompose(a: dict[str, Count], b: dict[str, Count]) -> dict[str, Any]:
    """Symmetric Kitagawa decomposition, A minus B, in percentage points.

    Average stratum weights isolate rate differences descriptively; average
    stratum rates isolate composition differences. Each input must contain
    the same exhaustive, mutually exclusive strata with positive counts.
    """
    if not a or set(a) != set(b):
        raise ValueError("Strata must match")
    keys = sorted(a)
    ra, rb = {k: rate(a[k]) for k in keys}, {k: rate(b[k]) for k in keys}
    na, nb = sum(a[k][0] for k in keys), sum(b[k][0] for k in keys)
    wa = {k: a[k][0] / na for k in keys}
    wb = {k: b[k][0] / nb for k in keys}
    raw = sum(wa[k] * ra[k] - wb[k] * rb[k] for k in keys)
    within = sum((wa[k] + wb[k]) / 2 * (ra[k] - rb[k]) for k in keys)
    composition = sum((ra[k] + rb[k]) / 2 * (wa[k] - wb[k]) for k in keys)
    if not math.isclose(raw, within + composition, abs_tol=1e-12):
        raise ArithmeticError("Decomposition does not close")

    def pct(x: float) -> float:
        return round(100 * x, 6)

    return {
        "raw_gap_pp": pct(raw),
        "within_stratum_component_pp": pct(within),
        "composition_component_pp": pct(composition),
        "a_common_weight_rate_pct": pct(sum((wa[k] + wb[k]) / 2 * ra[k] for k in keys)),
        "b_common_weight_rate_pct": pct(sum((wa[k] + wb[k]) / 2 * rb[k] for k in keys)),
        "strata": {
            k: {"a_rate_pct": pct(ra[k]), "b_rate_pct": pct(rb[k]),
                "a_weight_pct": pct(wa[k]), "b_weight_pct": pct(wb[k]),
                "a_applications": a[k][0], "b_applications": b[k][0]}
            for k in keys
        },
    }


def top_k_hhi_floor(share_pct: float, k: int, *, rounding_pp: float = 0.1) -> float:
    """Conservative HHI floor from the rounded combined share of k filers."""
    if (type(k) is not int or k < 1 or not 0 <= share_pct <= 100
            or not math.isfinite(rounding_pp) or rounding_pp < 0):
        raise ValueError("Invalid share, count or rounding")
    return round(max(0.0, share_pct - rounding_pp / 2) ** 2 / k, 6)


def compute(source: dict[str, Any], cfpb: dict[str, Any]) -> dict[str, Any]:
    """Compute separate single-margin decompositions and source-specific contrasts."""
    groups = source["unc"]["groups"]
    for key in GROUPS:
        total = groups[key]["total"]
        rate(total)
        for axis in ("size", "agency"):
            cells = groups[key][axis]
            for counts in cells.values():
                rate(counts)
            if [sum(cell[i] for cell in cells.values()) for i in (0, 1)] != total:
                raise ValueError(f"{key} {axis}: counts do not reconcile to total")
    comparisons = {}
    for baseline in ("mh_mortgage", "site_built"):
        comparisons[baseline] = {
            axis: decompose(groups["chattel"][axis], groups[baseline][axis])
            for axis in ("size", "agency")
        }
    urban = source["urban"]["groups"]
    gao = source["gao"]["groups"]
    add = source["cfpb_additional"]["groups"]
    rates = [
        {"year": 2019, "source": "CFPB", "rates": {
            k: cfpb["pricing"][k]["interest_pct"] for k in GROUPS}},
        {"year": 2021, "source": "GAO", "rates": {k: gao[k]["rate"] for k in GROUPS}},
        {"year": 2022, "source": "Urban Institute", "rates": {
            k: urban[k]["rate"] for k in GROUPS}},
    ]
    for row in rates:
        row["chattel_minus_mh_pp"] = round(
            row["rates"]["chattel"] - row["rates"]["mh_mortgage"], 6)
    return {
        "unc_period": source["unc"]["period"],
        "unc_raw_denial_pct": {k: round(100 * rate(groups[k]["total"]), 6) for k in GROUPS},
        "chattel_minus_baseline": comparisons,
        "pricing_benchmarks_not_harmonized": rates,
        "gao_2021_reported_denial_pct": {k: gao[k]["denial"] for k in GROUPS},
        "pew_2021_completed_denial_pct": source["pew"]["denial"],
        "urban_2022_reported_denial_pct": {k: urban[k]["denial"] for k in GROUPS},
        "urban_2022_known_mh_chattel_share_pct": round(
            100 * urban["chattel"]["count"]
            / (urban["chattel"]["count"] + urban["mh_mortgage"]["count"]), 6),
        "urban_2022_top10_share_pct": {k: urban[k]["top10_pct"] for k in GROUPS},
        "urban_2022_top10_hhi_floor": {
            k: top_k_hhi_floor(urban[k]["top10_pct"], 10) for k in GROUPS},
        "urban_2022_portfolio_share_pct": {
            k: urban[k]["channel"]["portfolio"] for k in ("chattel", "mh_mortgage")},
        "urban_2022_gse_federal_channel_share_pct": {
            k: round(sum(urban[k]["channel"][c] for c in ("gse", "fha", "va", "usda")), 6)
            for k in ("chattel", "mh_mortgage")},
        "cfpb_2019_refinance_originations_share_pct": {
            k: round(add[k]["refinance"] + add[k]["cashout"], 6) for k in GROUPS},
        "cfpb_2019_conventional_not_sold_share_pct": {
            k: add[k]["conventional_not_sold"] for k in GROUPS},
    }


def render(result: dict[str, Any], out: Path) -> None:
    """Render two figures with separate source and denominator labels."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    print_mode = os.environ.get("BOOKFIG_MEDIA") == "print"
    size = (117 / 25.4, 3.2) if print_mode else (8.5, 4.7)
    plt.rcParams.update({"font.size": 7 if print_mode else 10})
    out.mkdir(parents=True, exist_ok=True)
    suffix = "pdf" if print_mode else "png"

    def save(fig: Any, ax: Any, name: str, caption: str) -> None:
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.5, 0.025, caption, ha="center", fontsize=6 if print_mode else 8)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(out / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    rows = result["chattel_minus_baseline"]["mh_mortgage"]
    fig, ax = plt.subplots(figsize=size)
    pos = [0, 1]
    within = [rows[k]["within_stratum_component_pp"] for k in ("size", "agency")]
    mix = [rows[k]["composition_component_pp"] for k in ("size", "agency")]
    ax.bar([x - .18 for x in pos], within, width=.36, color="#37728A", label="Within strata")
    ax.bar([x + .18 for x in pos], mix, width=.36, color="#AF663D", label="Composition")
    for x, v in zip(pos, within, strict=True):
        ax.annotate(f"{v:.1f}", (x - .18, v), xytext=(0, 3 if v >= 0 else -3),
                    textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top")
    for x, v in zip(pos, mix, strict=True):
        ax.annotate(f"{v:.1f}", (x + .18, v), xytext=(0, 3 if v >= 0 else -3),
                    textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top")
    ax.set_xticks(pos, ["Loan amount", "Agency"])
    ax.axhline(0, color="black", linewidth=.6)
    ax.margins(y=.25)
    ax.set_ylabel("Contribution to denial gap (pp)")
    ax.set_title("Chattel vs MH mortgages: separate marginal decompositions")
    ax.legend(frameon=False)
    save(fig, ax, "denial_decomposition",
         "Source: UNC (2021), Tables 3–4, 2018–19. Not a joint adjustment or causal effect.")

    fig, ax = plt.subplots(figsize=size)
    rows = result["pricing_benchmarks_not_harmonized"]
    for key, label, color in zip(GROUPS, ["Site-built", "MH mortgage", "Chattel"],
                                 ["#7A8792", "#37728A", "#AF663D"], strict=True):
        ax.scatter(range(len(rows)), [r["rates"][key] for r in rows], label=label,
                   color=color, s=48 if print_mode else 75)
    ax.set_xticks(range(len(rows)), [f"{r['year']}\n{r['source']}" for r in rows])
    ax.set_ylim(0, 10)
    ax.set_ylabel("Reported median rate (%)")
    ax.set_title("Published pricing benchmarks from three studies")
    ax.legend(frameon=False)
    save(fig, ax, "cross_study_pricing",
         "Separate HMDA analyses; samples and definitions are not harmonized.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    cfpb = json.loads((ROOT / "published-benchmarks/source.json").read_text(encoding="utf-8"))
    result = compute(source, cfpb)
    if args.check:
        if result != json.loads(EXPECTED.read_text(encoding="utf-8")):
            raise SystemExit("Committed decomposition results differ")
    else:
        EXPECTED.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8")
    if args.figures is not None:
        render(result, args.figures)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
