"""The five figures of the article, from results/ (run analysis.py first).

python figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
DATASET_COLOURS = {"secom": BLUE, "sonar": ORANGE, "spambase": AQUA, "ionosphere": YELLOW, "simulation": MAGENTA}
DATASET_NAMES = {
    "secom": "SECOM",
    "sonar": "Sonar",
    "spambase": "Spambase",
    "ionosphere": "Ionosphere",
    "simulation": "Simulation",
}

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

SUMMARY = json.loads((RESULTS / "summary.json").read_text())
CONFIG, S = SUMMARY["config"], SUMMARY["summary"]
BUDGETS = CONFIG["sa_budgets"]
TOP = max(BUDGETS)


def note(fig, text, y=0.012):
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def describe(dataset):
    d = S[dataset]
    return f"{DATASET_NAMES[dataset]}: {d['p']} features, {d['n_validation']} validation rows"


def spread(values, gap):
    """Positions for labels at ``values`` moved apart so neighbours are at least ``gap`` apart."""
    order = np.argsort(values)
    out = np.asarray(values, dtype=float).copy()
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        out[cur] = max(out[cur], out[prev] + gap)
    return out


LABEL_BOX = {"fc": SURFACE, "ec": "none", "pad": 0.6}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------------


def fig1_search_path():
    """The best validation AUC found so far and the test AUC of the same subset, along one search."""
    traces = {t["dataset"]: t["trace"] for t in json.loads((RESULTS / "trace.json").read_text())}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True)
    for ax, dataset in zip(axes.flat, A.DATASETS, strict=False):
        tr = traces[dataset]
        it = [x["iteration"] for x in tr] + [TOP]
        crit = [x["criterion"] for x in tr] + [tr[-1]["criterion"]]
        test = [x["test"] for x in tr] + [tr[-1]["test"]]
        ax.step(it, crit, where="post", color=BLUE, lw=2, label="validation AUC (what the search maximises)")
        ax.step(it, test, where="post", color=ORANGE, lw=2, label="test AUC of the same subset")
        ax.set_title(describe(dataset), fontsize=9, loc="left", color=INK)
        ax.set_xlim(0, TOP)
        grid(ax)
        for value, va in ((crit[-1], "bottom"), (test[-1], "top")):
            ax.text(TOP * 0.98, value, f"{value:.3f}", ha="right", va=va, fontsize=8, color=INK, bbox=LABEL_BOX)
    last = axes.flat[-1]
    last.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    last.legend(handles, labels, loc="center", frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("annealing move")
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC")
    fig.suptitle(
        f"One annealing run per dataset ({TOP:,} moves): the score it maximises and the test score of the same subset",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    note(fig, "First split of each dataset. A step marks a new best subset. Test rows were never used in the search.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    save(fig, "fig1_search_path")


def fig2_budget():
    """Optimism and the gain over the lasso as the annealing budget grows."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    x = np.array(BUDGETS)
    ends = [S[d]["methods"][f"sa_{TOP}"]["optimism"]["mean"] for d in A.DATASETS]
    label_y = spread(ends, 0.012)
    for i, (dataset, ly) in enumerate(zip(A.DATASETS, label_y, strict=True)):
        m = S[dataset]["methods"]
        col = DATASET_COLOURS[dataset]
        xd = x * 1.045 ** (i - 2)  # small horizontal offsets so the intervals do not hide each other
        opt = [m[f"sa_{k}"]["optimism"] for k in BUDGETS]
        gain = [m[f"sa_{k}"]["test_minus_lasso"] for k in BUDGETS]
        for ax, vals in ((a, opt), (b, gain)):
            mean = np.array([v["mean"] for v in vals])
            lo = np.array([v["lo"] for v in vals])
            hi = np.array([v["hi"] for v in vals])
            ax.plot(xd, mean, color=col, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=DATASET_NAMES[dataset])
            ax.vlines(xd, lo, hi, color=col, lw=1.4)
        a.text(x[-1] * 1.12, ly, DATASET_NAMES[dataset], va="center", fontsize=8.5, color=INK)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{k:,}" for k in BUDGETS])
        ax.minorticks_off()
        ax.set_xlabel("annealing moves (after 50 calibration moves)")
        grid(ax)
    a.set_xlim(x[0] / 1.3, x[-1] * 2.2)
    b.set_xlim(x[0] / 1.3, x[-1] * 1.3)
    a.set_ylabel("validation AUC minus test AUC")
    a.set_title("How much the search score flatters the subset it picked", fontsize=10, loc="left")
    b.axhline(0, color=INK2, lw=1)
    b.set_ylabel("test AUC minus the lasso's test AUC")
    b.set_title("What the extra search buys on the test rows", fontsize=10, loc="left")
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower right", ncol=5, bbox_to_anchor=(0.99, 0.0))
    note(fig, f"Means over {S['secom']['splits']} splits per dataset, bars are 95% intervals.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig2_budget")


METHODS_VS_LASSO = (
    ("all", "all features, fixed penalty"),
    ("ridge", "all features, tuned ridge"),
    ("forward", "forward stepwise"),
    ("random", f"random search, {CONFIG['random_budget']:,} subsets"),
    (f"sa_{TOP}", f"annealing, {TOP:,} moves"),
    (f"sa_sparse_{TOP}", "annealing, sparse start"),
    (f"sa_cv_{CONFIG['cv_budget']}", f"annealing on 5-fold CV, {CONFIG['cv_budget']:,} moves"),
)


def fig3_versus_lasso():
    """Paired difference in test AUC against the lasso, by dataset and method."""
    fig, axes = plt.subplots(1, len(A.DATASETS), figsize=(12, 4.4), sharey=True)
    y = np.arange(len(METHODS_VS_LASSO))[::-1]
    for ax, dataset in zip(axes, A.DATASETS, strict=True):
        m = S[dataset]["methods"]
        for yi, (key, _) in zip(y, METHODS_VS_LASSO, strict=True):
            d = m[key]["test_minus_lasso"]
            col = BLUE if key.startswith("sa_") else INK2
            ax.hlines(yi, d["lo"], d["hi"], color=col, lw=2)
            ax.plot(d["mean"], yi, "o", color=col, ms=7, mec=SURFACE, mew=1.5)
        ax.axvline(0, color=ORANGE, lw=1.5)
        ax.set_title(DATASET_NAMES[dataset], fontsize=10, loc="left")
        grid(ax, "x")
        ax.tick_params(axis="x", labelsize=8)
        lo, hi = ax.get_xlim()
        span = max(abs(lo), abs(hi))
        ax.set_xlim(-span, span)
    axes[0].set_yticks(y, [label for _, label in METHODS_VS_LASSO])
    axes[len(axes) // 2].set_xlabel("test AUC minus the lasso's test AUC (orange line = lasso)")
    fig.suptitle(
        "Test AUC of each method minus the test AUC of the lasso on the same split",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    note(fig, "Means of paired differences over splits, lines are 95% intervals. Annealing variants in blue.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig3_versus_lasso")


def fig4_simulation_selection():
    """How often each of the 200 simulated features is selected, for four methods."""
    m = S["simulation"]["methods"]
    rows = (
        ("lasso", "lasso"),
        ("forward", "forward stepwise"),
        (f"sa_{TOP}", f"annealing, {TOP:,} moves"),
        (f"sa_sparse_{TOP}", "annealing, sparse start"),
    )
    p = A.SIM_BLOCKS * A.SIM_BLOCK_SIZE
    informative = np.zeros(p, dtype=bool)
    informative[list(A.SIM_INFORMATIVE)] = True
    lead = len(A.SIM_INFORMATIVE) * A.SIM_BLOCK_SIZE
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, (key, label) in zip(axes, rows, strict=True):
        f = np.asarray(m[key]["selection_frequency"])
        colours = np.where(informative, ORANGE, BLUE)
        ax.bar(np.arange(p), f, width=0.8, color=colours, lw=0)
        for b in range(0, p + 1, A.SIM_BLOCK_SIZE):
            ax.axvline(b - 0.5, color=GRID, lw=0.8, zorder=0)
        e = m[key]
        ax.set_title(
            f"{label}: {e['k']['mean']:.0f} features on average, {e['true_found_mean']:.1f} of 10 informative found",
            fontsize=9.5,
            loc="left",
        )
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("share of splits", fontsize=8)
    axes[-1].set_xlim(-1, p)
    axes[-1].set_xticks(
        [lead / 2, lead + (p - lead) / 2],
        ["blocks 1 to 10: one informative feature (orange) and nine look-alikes each", "blocks 11 to 20: noise"],
    )
    axes[-1].tick_params(axis="x", length=0)
    fig.suptitle(
        f"Simulation: which of the 200 features each method picks, over {S['simulation']['splits']} samples",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    note(
        fig,
        f"Features come in 20 blocks of 10 with within-block correlation {A.SIM_RHO}. "
        "Vertical lines separate the blocks.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    save(fig, "fig4_simulation_selection")


def fig5_cv_objective():
    """Annealing on a cross-validated score: the CV score, a fresh holdout and the test rows."""
    key = f"sa_cv_{CONFIG['cv_budget']}"
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = np.arange(len(A.DATASETS))[::-1]
    for yi, dataset in zip(y, A.DATASETS, strict=True):
        e = S[dataset]["methods"][key]
        crit = e["criterion"]["mean"]
        fresh = crit - e["criterion_minus_fresh"]["mean"]
        test = e["test"]["mean"]
        ax.hlines(yi, min(crit, fresh, test), max(crit, fresh, test), color=GRID, lw=2, zorder=1)
        ax.plot(crit, yi, "o", color=BLUE, ms=9, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(fresh, yi, "s", color=AQUA, ms=8, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(test, yi, "D", color=ORANGE, ms=7, mec=SURFACE, mew=1.5, zorder=3)
        ax.text(
            1.01,
            yi,
            f"CV {crit:.3f}   holdout {fresh:.3f}   test {test:.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.plot([], [], "o", color=BLUE, ms=9, label="5-fold CV AUC inside the training rows (maximised)")
    ax.plot([], [], "s", color=AQUA, ms=8, label="AUC on the validation rows, never used by this search")
    ax.plot([], [], "D", color=ORANGE, ms=7, label="AUC on the test rows")
    ax.set_yticks(y, [DATASET_NAMES[d] for d in A.DATASETS])
    ax.set_xlabel("AUC, mean over splits")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    grid(ax, "x")
    values = []
    for d in A.DATASETS:
        e = S[d]["methods"][key]
        values += [e["test"]["mean"], e["criterion"]["mean"] - e["criterion_minus_fresh"]["mean"]]
    ax.set_xlim(min(values) - 0.03, 1.0)
    note(fig, f"Annealing with {CONFIG['cv_budget']:,} moves, scored by cross-validation inside the training rows.")
    fig.tight_layout(rect=(0, 0.04, 0.8, 1))
    save(fig, "fig5_cv_objective")


if __name__ == "__main__":
    fig1_search_path()
    fig2_budget()
    fig3_versus_lasso()
    fig4_simulation_selection()
    fig5_cv_objective()
