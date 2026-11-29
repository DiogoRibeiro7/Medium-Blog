"""Generate Bayesian observational results and separate synthetic evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bayesian_meta import Prior, checked_summary, prior_predictive_interval
from fetch_data import ROOT, fetch
from meta_analysis import load_evidence
from paired_simulation import scenarios, simulate


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write all rows in a deterministic column order."""
    if not rows:
        raise ValueError("Cannot write an empty result table")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir: Path, results: Path, *, replicates: int, seed: int) -> None:
    """Run the Bayesian and synthetic analyses with distinct output contracts."""
    fetch(data_dir, offline=True)
    _, effects = load_evidence(data_dir)
    results.mkdir(parents=True, exist_ok=True)
    bayesian: list[dict[str, Any]] = []
    for label, selected in (
        ("all-nine", effects),
        ("omit-kim-2018", [e for e in effects if e.study_id != "kim-2018"]),
    ):
        for mean_sd in (0.25, 0.50, 1.00):
            for tau_sd in (0.10, 0.25, 0.50):
                prior = Prior(mean_sd, tau_sd)
                lower, upper = prior_predictive_interval(prior)
                bayesian.append({
                    "status": "observational-association-not-causal",
                    "dataset": label, "k": len(selected),
                    "mean_prior_sd_log_or": mean_sd, "tau_prior_scale_log_or": tau_sd,
                    "prior_predictive95_lower": lower, "prior_predictive95_upper": upper,
                    **checked_summary(selected, prior),
                })
    write_csv(results / "bayesian_sensitivity.csv", bayesian)
    simulation_rows: list[dict[str, Any]] = []
    for index, scenario in enumerate(scenarios()):
        simulation_rows.extend(simulate(scenario, replicates=replicates, seed=seed + index))
    write_csv(results / "paired_simulation.csv", simulation_rows)
    manifest = {
        "bayesian": {
            "model": "normal-normal hierarchical log-OR; analytic integration of mean",
            "mean_prior": "normal, zero-centred; SD 0.25, 0.50, 1.00",
            "heterogeneity_prior": "half-normal; scale 0.10, 0.25, 0.50",
            "tau_grid": "4001 vs 8001 trapezoidal points; max(3, 8*tau_prior_scale)",
            "equivalence_regions": "illustrative reciprocal OR factors 1.05, 1.10, 1.20",
            "causal": False,
        },
        "simulation": {
            "status": "synthetic-not-clinical-evidence",
            "seed": seed, "replicates_per_scenario": replicates,
            "scenario_count": len(scenarios()),
            "margin_count": 3,
            "effect_units": "known population marginal outcome SD",
            "test": "paired t-test and TOST at alpha=0.05",
            "correlation": "base Gaussian pair, before hypothetical heterogeneous response",
            "assumptions": "independent participants; no carryover, period effect or missingness",
        },
        "experimental_1995": "blocked-study-level-estimates-unavailable",
    }
    (results / "sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def draw(results: Path, figures: Path) -> None:
    """Draw prior-sensitivity and simulated decision-rate figures."""
    figures.mkdir(parents=True, exist_ok=True)
    with (results / "bayesian_sensitivity.csv").open(encoding="utf-8", newline="") as stream:
        bayesian = list(csv.DictReader(stream))
    with (results / "paired_simulation.csv").open(encoding="utf-8", newline="") as stream:
        synthetic = list(csv.DictReader(stream))
    rows = [r for r in bayesian if r["dataset"] == "all-nine"]
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    labels: list[str] = []
    for i, row in enumerate(rows):
        median = float(row["median_or"])
        low, high = float(row["cr95_lower"]), float(row["cr95_upper"])
        p_low, p_high = float(row["predictive95_lower"]), float(row["predictive95_upper"])
        ax.hlines(i, p_low, p_high, color="#94a3b8", linewidth=2)
        ax.errorbar(median, i, xerr=[[median - low], [high - median]],
                    color="#0f766e", fmt="o", capsize=3)
        labels.append(f"Mean SD {row['mean_prior_sd_log_or']}, tau scale {row['tau_prior_scale_log_or']}")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(1, color="#64748b", linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (log scale)")
    fig.suptitle("Bayesian prior sensitivity: observational evidence", fontweight="bold")
    ax.set_title("Green: 95% credible interval; grey: 95% predictive interval", fontsize=10)
    fig.savefig(figures / "bayesian_prior_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Reference scenario: a zero true average, rho=0.5, illustrative delta=0.20.
    rows = sorted(
        [r for r in synthetic if r["scenario"] == "homogeneous"
         and float(r["true_mean"]) == 0 and float(r["base_pair_correlation"]) == 0.5
         and float(r["margin"]) == 0.2],
        key=lambda r: int(r["n_pairs"]),
    )
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    x = [int(r["n_pairs"]) for r in rows]
    for key, label in (
        ("significant", "Reject zero effect"),
        ("equivalent", "Demonstrate equivalence"),
        ("neither", "Neither conclusion"),
    ):
        ax.plot(x, [float(r[key]) for r in rows], marker="o", label=label)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xlabel("Paired participants")
    ax.set_ylabel("Fraction of synthetic experiments")
    ax.legend(loc="best")
    fig.suptitle("A non-significant result is not necessarily equivalence", fontweight="bold")
    ax.set_title("True mean 0; base correlation 0.5; illustrative bounds ±0.20 SD", fontsize=10)
    fig.savefig(figures / "synthetic_equivalence_power.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Contrast a homogeneous null with a zero-average heterogeneous mixture.
    rows = [r for r in synthetic if int(r["n_pairs"]) == 384
            and float(r["base_pair_correlation"]) == 0.8 and float(r["margin"]) == 0.2
            and (r["scenario"] != "homogeneous" or float(r["true_mean"]) == 0)]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    positions = list(range(len(rows)))
    ax.barh([i - 0.18 for i in positions], [float(r["significant"]) for r in rows],
            height=0.32, label="Reject zero effect")
    ax.barh([i + 0.18 for i in positions], [float(r["equivalent"]) for r in rows],
            height=0.32, label="Demonstrate equivalence")
    ax.set_yticks(positions, [r["scenario"].replace("-", " ") for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of synthetic experiments")
    ax.legend(loc="lower right")
    fig.suptitle("An average effect cannot identify a susceptible subgroup", fontweight="bold")
    ax.set_title("Hypothetical mixtures only; n=384, base correlation 0.8, margin ±0.20 SD", fontsize=10)
    fig.savefig(figures / "synthetic_heterogeneity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Reproduce the two analyses and render their separate plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    run(args.data_dir, args.results, replicates=args.replicates, seed=args.seed)
    draw(args.results, args.figures)


if __name__ == "__main__":
    main()
