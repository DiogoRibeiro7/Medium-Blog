"""Draw publication-ready forest and influence plots from computed outputs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fetch_data import ROOT
from meta_analysis import Z


def draw(results: Path, figures: Path) -> None:
    """Render two figures, with all estimates explicitly labeled observational."""
    report = json.loads((results / "observational_results.json").read_text(encoding="utf-8"))
    with (results / "study_effects.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    model = report["primary"]
    labels: list[str] = []
    points: list[tuple[float, float, float]] = []
    for row in rows:
        center, se = float(row["log_or"]), math.sqrt(float(row["variance"]))
        points.append((math.exp(center), math.exp(center - Z * se), math.exp(center + Z * se)))
        labels.append(f"{row['study_id']} (n={int(row['n']):,})")
    for label, key in (
        ("Pooled OR (HK 95% CI)", "ci95_hk"),
        ("Prediction interval (normal)", "pi95_normal"),
        ("Prediction interval (Student t)", "pi95_t"),
    ):
        labels.append(label)
        points.append((model["or"], *model[key]))
    figures.mkdir(parents=True, exist_ok=True)
    plot_intervals(
        labels, points, figures / "observational_forest.png",
        "Sugar-sweetened beverages and ADHD-related outcomes",
        "Adjusted observational odds ratios; heterogeneous exposure contrasts; not causal",
        pooled_start=len(rows),
    )
    omitted = report["leave_one_out"]
    labels = [f"Exclude {name}" for name in omitted]
    points = [(row["or"], *row["ci95_hk"]) for row in omitted.values()]
    plot_intervals(
        labels, points, figures / "leave_one_out.png",
        "Influence of individual studies",
        "Paule–Mandel / Hartung–Knapp 95% confidence intervals; observational associations",
        reference=model["or"],
    )


def plot_intervals(
    labels: list[str],
    points: list[tuple[float, float, float]],
    target: Path,
    title: str,
    subtitle: str,
    *,
    pooled_start: int | None = None,
    reference: float | None = None,
) -> None:
    """Use a log OR axis, a visible null reference and unclipped interval endpoints."""
    fig, ax = plt.subplots(figsize=(11, 0.48 * len(labels) + 2.5), layout="constrained")
    for index, (center, lower, upper) in enumerate(points):
        color = "#0f766e" if pooled_start is not None and index >= pooled_start else "#334155"
        ax.errorbar(
            center, index, xerr=[[center - lower], [upper - center]],
            fmt="D" if pooled_start is not None and index >= pooled_start else "o",
            color=color, capsize=3, markersize=5,
        )
    ax.axvline(1, color="#64748b", linestyle="--", linewidth=1)
    if reference is not None:
        ax.axvline(reference, color="#0f766e", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio (log scale)")
    ax.set_title(subtitle, fontsize=10)
    fig.suptitle(title, fontweight="bold")
    ax.grid(axis="x", alpha=0.15)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Render figures from a previously computed result directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    draw(args.results, args.figures)


if __name__ == "__main__":
    main()
