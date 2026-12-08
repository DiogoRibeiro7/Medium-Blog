"""The five figures of the article, from results/ (run analysis.py first).

python figures.py            # from results/
python figures.py --quick    # from results/quick/, written to figures/quick/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA, MAGENTA = "#257de0", "#f47230", "#00b894", "#c2378f"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

LABEL = {"sonar": "Sonar", "ionosphere": "Ionosphere", "spambase": "Spambase", "secom": "SECOM", "diabetes": "Hospital"}


def note(fig, text: str, y: float = 0.012) -> None:
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def frame_of(res: dict) -> pd.DataFrame:
    return pd.DataFrame([r for r in res["rows"] if r["kind"] == "case"])


def ordered(summary: dict, kind: str, names: tuple[str, ...]) -> list[tuple[str, str, dict]]:
    out = []
    for key, e in summary["cases"].items():
        name, step, k = key.split("|")
        if k == kind and name in names:
            out.append((name, step, e))
    return out


def fig1_gaps(summary: dict, out: Path) -> None:
    rows = ordered(summary, "real", ("sonar", "ionosphere", "spambase", "secom"))
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    grid(ax, "x")
    ys = np.arange(len(rows))[::-1]
    labels = []
    for y, (name, step, e) in zip(ys, rows, strict=True):
        ax.plot([e["honest"], e["leaky"]], [y, y], color=MUTED, linewidth=2, solid_capstyle="round", zorder=1)
        ax.scatter(e["honest"], y, s=64, facecolor=SURFACE, edgecolor=BLUE, linewidth=2, zorder=3)
        ax.scatter(e["leaky"], y, s=64, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.scatter(e["test"], y, marker="|", s=180, color=INK, linewidth=1.8, zorder=2)
        if e["gap"] > 0.02:
            ax.text(e["leaky"] + 0.008, y, f"+{e['gap']:.3f}", va="center", fontsize=8.5, color=INK2)
        labels.append(f"{LABEL[name]}: {step}")
    ax.set_yticks(ys, labels, fontsize=9)
    ax.set_xlabel("Area under the ROC curve")
    ax.scatter(
        [],
        [],
        s=64,
        facecolor=SURFACE,
        edgecolor=BLUE,
        linewidth=2,
        label="cross-validation, every step fitted inside the folds",
    )
    ax.scatter([], [], s=64, color=ORANGE, label="cross-validation, steps up to this one fitted before the split")
    ax.scatter([], [], marker="|", s=180, color=INK, linewidth=1.8, label="held-out test set")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for i in range(1, len(rows)):
        if rows[i][0] != rows[i - 1][0]:
            ax.axhline(ys[i] + 0.5, color=GRID, linewidth=1.2)
    ax.set_title(
        "The same model, two estimates: resampling and selection move the number, the rest barely",
        loc="left",
        fontsize=12,
    )
    note(fig, "Mean over repetitions (Sonar and Ionosphere 200, Spambase and SECOM 100), logistic regression, 5 folds.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig1_leaky_vs_honest.png", dpi=150)
    plt.close(fig)


def fig2_null(summary: dict, frame: pd.DataFrame, out: Path) -> None:
    null = frame[frame.null]
    rows = []
    for name, step, _ in ordered(summary, "null", ("sonar", "ionosphere", "spambase", "secom", "diabetes")):
        if step == "patient grouping":
            continue
        g = null[(null.dataset == name) & (null.step == step)]
        leaky = g["leaky_rows"] if step == "random oversampling" and name == "diabetes" else g["leaky"]
        label = f"{LABEL[name]}: {step}"
        if name == "diabetes" and step == "random oversampling":
            label = "Hospital: random oversampling, folds by encounter"
        d = (leaky - g["honest"]).to_numpy()
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        rows.append((name, label, float(g["honest"].mean()), float(leaky.mean()), half))
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    grid(ax, "x")
    ys = np.arange(len(rows))[::-1]
    for i, (y, (name, _label, honest, leaky, half)) in enumerate(zip(ys, rows, strict=True)):
        ax.plot([leaky - half, leaky + half], [y, y], color=ORANGE, alpha=0.45, linewidth=6, zorder=1)
        ax.scatter(honest, y, s=56, facecolor=SURFACE, edgecolor=BLUE, linewidth=2, zorder=3)
        ax.scatter(leaky, y, s=56, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        if leaky - honest > 0.02:
            ax.text(leaky + max(half, 0.004) + 0.008, y, f"{leaky:.3f}", va="center", fontsize=8.5, color=INK2)
        if i and rows[i - 1][0] != name:
            ax.axhline(y + 0.5, color=GRID, linewidth=1.2)
    ax.axvline(0.5, color=INK2, linewidth=1.2, linestyle="--")
    ax.text(0.505, ys[-1] - 0.45, "no signal: 0.5", fontsize=8.5, color=INK2, va="top")
    ax.set_ylim(ys[-1] - 0.9, ys[0] + 0.6)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=9)
    ax.set_xlabel("Cross-validated AUC with permuted labels")
    ax.scatter([], [], s=56, facecolor=SURFACE, edgecolor=BLUE, linewidth=2, label="every step inside the folds")
    ax.scatter([], [], s=56, color=ORANGE, label="steps fitted before the split (band: 95% interval)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("With the labels shuffled, whatever sits above 0.5 is leakage", loc="left", fontsize=12)
    note(
        fig,
        "Labels permuted before the development/test split (hospital data: across encounters). "
        "5 (hospital) to 200 repetitions.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig2_permuted_labels.png", dpi=150)
    plt.close(fig)


def fig3_noise(summary: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    grid(ax)
    colors = {50: AQUA, 500: BLUE, 5000: MAGENTA}
    for p in A.SIM_P:
        means = [summary["sim"][f"{n}|{p}"]["mean"] for n in A.SIM_N]
        sds = [summary["sim"][f"{n}|{p}"]["sd"] for n in A.SIM_N]
        ax.fill_between(A.SIM_N, np.subtract(means, sds), np.add(means, sds), color=colors[p], alpha=0.12, linewidth=0)
        ax.plot(A.SIM_N, means, color=colors[p], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE)
        ax.text(A.SIM_N[-1] * 1.08, means[-1], f"{p:,} candidate features", va="center", fontsize=9, color=INK2)
    ax.axhline(0.5, color=INK2, linewidth=1.2, linestyle="--")
    ax.text(A.SIM_N[0], 0.505, "true AUC of every model here: 0.5", fontsize=8.5, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(A.SIM_N, [f"{n:,}" for n in A.SIM_N])
    ax.set_xlim(80, A.SIM_N[-1] * 3.2)
    ax.set_xlabel("Rows")
    ax.set_ylabel("Cross-validated AUC, top 10 features chosen on all rows")
    ax.set_title(
        "Selecting on noise: the leak grows with the candidates and shrinks with the rows", loc="left", fontsize=12
    )
    note(
        fig,
        "Gaussian features, coin-flip labels, logistic regression, 5 folds. "
        f"Mean and one SD over {A.SIM_REPEATS} data sets.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig3_selection_on_noise.png", dpi=150)
    plt.close(fig)


def dot_rows(ax, rows: list[tuple], gaps_after: tuple[int, ...] = ()) -> None:
    """Rows of (label, estimate, colour, test AUC or None), top to bottom, with extra space after some rows."""
    ys, y = [], 0.0
    for i in range(len(rows)):
        ys.append(y)
        y -= 1.6 if i in gaps_after else 1.0
    for yy, (_, value, color, test) in zip(ys, rows, strict=True):
        hollow = color == BLUE
        ax.scatter(
            value,
            yy,
            s=70,
            facecolor=SURFACE if hollow else color,
            edgecolor=color if hollow else SURFACE,
            linewidth=2 if hollow else 1.5,
            zorder=3,
        )
        if test is not None:
            ax.scatter(test, yy, marker="|", s=220, color=INK, linewidth=1.8, zorder=2)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
    grid(ax, "x")


def fig4_hospital(summary: dict, out: Path) -> None:
    c = summary["cases"]
    te_lr = c["diabetes|target encoding, plain means|real"]
    te_gb = c["diabetes|target encoding, plain means (boosting)|real"]
    grp_lr = c["diabetes|patient grouping|real"]
    grp_gb = c["diabetes|patient grouping (boosting)|real"]
    over = c["diabetes|random oversampling|real"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True)
    left = [
        ("logistic: plain means fitted on all rows", te_lr["leaky"], ORANGE, None),
        ("logistic: plain means fitted in each fold", te_lr["honest"], BLUE, te_lr["test"]),
        ("logistic: cross-fitted encoder in each fold", te_lr["crossfit_cv"], AQUA, te_lr["crossfit_test"]),
        ("boosting: plain means fitted on all rows", te_gb["leaky"], ORANGE, None),
        ("boosting: plain means fitted in each fold", te_gb["honest"], BLUE, te_gb["test"]),
        ("boosting: cross-fitted encoder in each fold", te_gb["crossfit_cv"], AQUA, te_gb["crossfit_test"]),
    ]
    dot_rows(a, left, gaps_after=(2,))
    a.set_title("Target encoding of the diagnosis and specialty codes", loc="left", fontsize=11)
    right = [
        ("logistic: folds by encounter", grp_lr["leaky"], ORANGE, None),
        ("logistic: folds by patient", grp_lr["honest"], BLUE, grp_lr["test"]),
        ("boosting: folds by encounter", grp_gb["leaky"], ORANGE, None),
        ("boosting: folds by patient", grp_gb["honest"], BLUE, grp_gb["test"]),
        ("oversampled first, folds by encounter", over["leaky_rows"], ORANGE, None),
        ("oversampled first, folds by patient", over["leaky"], MUTED, None),
        ("oversampled inside each fold", over["honest"], BLUE, over["test"]),
    ]
    dot_rows(b, right, gaps_after=(1, 3))
    b.set_title("Repeat patients and copied encounters", loc="left", fontsize=11)
    for ax in (a, b):
        ax.set_xlabel("AUC, readmission within 30 days")
    handles = [
        plt.Line2D(
            [], [], marker="o", linestyle="", color=ORANGE, markersize=8, label="fitted or copied before the split"
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=SURFACE,
            markeredgecolor=BLUE,
            markeredgewidth=2,
            markersize=8,
            label="inside each fold",
        ),
        plt.Line2D([], [], marker="o", linestyle="", color=AQUA, markersize=8, label="cross-fitted encoder"),
        plt.Line2D(
            [], [], marker="|", linestyle="", color=INK, markersize=14, markeredgewidth=1.8, label="test patients"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle(
        "Hospital readmissions: the plain encoder leaks, repeat patients do not, copied encounters do",
        x=0.01,
        ha="left",
    )
    note(
        fig,
        "Diabetes 130-US hospitals, 1999-2008. Means of 10 repetitions, 5 folds. "
        "Test sets hold patients not seen in development.",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(out / "fig4_hospital_readmissions.png", dpi=150)
    plt.close(fig)


def fig5_secom_reps(frame: pd.DataFrame, out: Path) -> None:
    sel = frame[(frame.dataset == "secom") & (~frame.null)]
    panels = [
        ("feature selection (top 20)", "Top-20 selection"),
        ("random oversampling", "Random oversampling"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    for ax, (step, title) in zip(axes, panels, strict=True):
        g = sel[sel.step == step]
        grid(ax)
        ax.plot([0.4, 1.0], [0.4, 1.0], color=MUTED, linewidth=1, linestyle="--")
        ax.scatter(
            g["test"], g["honest"], s=22, facecolor="none", edgecolor=BLUE, linewidth=1.2, label="inside the folds"
        )
        ax.scatter(g["test"], g["leaky"], s=22, color=ORANGE, alpha=0.85, edgecolor="none", label="before the split")
        ax.set_xlim(0.45, 0.85)
        ax.set_ylim(0.45, 1.0)
        ax.set_xlabel("Test AUC of the final model")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("Cross-validated AUC on development data")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.suptitle(
        "SECOM, one point per repetition: right on average, but a good development split means a hard test split",
        x=0.01,
        ha="left",
    )
    note(
        fig,
        "100 repetitions with a fresh 75/25 split each. "
        "Points above the dashed line overstate that repetition's test AUC.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "fig5_secom_repetitions.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((src / "results.json").read_text())
    summary = A.summarise(res["rows"])
    fig1_gaps(summary, out)
    fig2_null(summary, frame_of(res), out)
    fig3_noise(summary, out)
    if "diabetes|patient grouping (boosting)|real" in summary["cases"]:
        fig4_hospital(summary, out)
    fig5_secom_reps(frame_of(res), out)


if __name__ == "__main__":
    main()
