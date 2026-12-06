"""Figures for the article, drawn from results/summary.json (run analyse.py first).

Usage: python figures.py
Writes the five PNG files the article links to publication_figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402

FIG = HERE / "publication_figures"
S = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))

# reference palette, light surface
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
SOURCE = (
    "Data: FareedKhan-dev/thirty-agents, commit 8e681ba, stored per-item results. Analysis and figure: Diogo Ribeiro"
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "font.family": "DejaVu Sans",
    }
)


def finish(fig, name, title, subtitle, top=0.86):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(
        0.01,
        0.985 - 0.045 * (11 / fig.get_figheight()) ** 0.6,
        subtitle,
        ha="left",
        va="top",
        fontsize=9.6,
        color=INK2,
        wrap=True,
    )
    fig.text(0.01, 0.008, SOURCE, ha="left", va="bottom", fontsize=7.8, color=INK2)
    fig.subplots_adjust(top=top)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


SHORT = {
    1: "Intent router",
    2: "Prompt chain + gates",
    3: "Parallel playbook workers",
    4: "Judge panel",
    5: "Rules in the tool layer",
    6: "Grounded text-to-SQL",
    7: "Code mode (answers)",
    8: "Tool search (answers)",
    9: "Plan and execute",
    10: "Formalize then solve",
    11: "Computer use repair",
    12: "Evaluator-optimizer",
    13: "Finder and refuter",
    14: "Test filters",
    15: "Migration harness",
    16: "Reproduce-first fix",
    17: "Agentic RAG",
    18: "Knowledge graph RAG",
    19: "Wide research",
    20: "Fact-first scribe",
    21: "Handoffs",
    22: "Socratic tutor",
    23: "Negotiation floor",
    24: "Memory file",
    25: "Advisor model",
    26: "Injection isolation",
    27: "Approval gateway",
    28: "Policy guardrail",
    29: "Hypothesis tree",
}


def fig_forest():
    rows = [r for r in S["chapters"] if r["item_level"]]
    fig, ax = plt.subplots(figsize=(9.6, 11.6))
    fig.subplots_adjust(left=0.36, right=0.97, bottom=0.16)
    ax.axvspan(-10, 10, color="#f1f1f1", zorder=0, lw=0)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    tr = ax.get_yaxis_transform()
    for i, r in enumerate(rows):
        y = len(rows) - i
        if r["chapter"] == 7:
            g = r["guard"]
            d, lo, hi, reading = g["diff"], g["lo"], g["hi"], r["guard_reading"]
        elif r["chapter"] == 8:
            d, lo, hi, reading = r["diff"], r["lo"], r["hi"], r["guard_reading"]
        else:
            d, lo, hi, reading = r["diff"], r["lo"], r["hi"], r["reading"]
        few = r.get("clustered") and r["clusters"] < 10
        if few:  # too few clusters for a robust interval: show the item one
            lo, hi = r["naive"]["lo"], r["naive"]["hi"]
        color = BLUE if reading.startswith("agent") else AQUA if reading.startswith("equivalent") else GRAY
        style = (0, (2, 2)) if few else "-"
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=2, ls=style, solid_capstyle="round", zorder=2)
        hollow = r["chapter"] in (7, 8, 27)
        ax.plot(100 * d, y, "o", ms=8, mfc="white" if hollow else color, mec=color, mew=2, zorder=3)
        verdict = {"same": "same result"}.get(r["verdict"], r["verdict"])
        ax.text(
            -0.52,
            y,
            f"{r['chapter']:>2}  {SHORT[r['chapter']]}",
            transform=tr,
            ha="left",
            va="center",
            fontsize=9,
            color=INK,
            clip_on=False,
        )
        ax.text(
            -0.14,
            y,
            verdict,
            transform=tr,
            ha="left",
            va="center",
            fontsize=8.6,
            color=INK2,
            style="italic",
            clip_on=False,
        )
        note = ""
        if few:
            unit = {11: "pages", 12: "prompts", 21: "conversations"}[r["chapter"]]
            note = f"{r['clusters']} {unit}"
        elif r.get("clustered"):
            note = f"{r['clusters']} clusters"
        if r["chapter"] == 9:
            note = "exact p = 0.06"
        if note:
            ax.text(100 * hi + 2, y, note, ha="left", va="center", fontsize=8, color=INK2)
    ax.set_ylim(0.3, len(rows) + 1.0)
    ax.set_xlim(-75, 95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ticks = [-60, -40, -20, 0, 20, 40, 60, 80]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:+d}" if t else "0" for t in ticks])
    ax.set_xlabel("Agent minus simplest design, percentage points of success rate")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.text(
        -0.52, len(rows) + 0.75, "chapter", transform=tr, fontsize=8.6, color=INK2, fontweight="bold", clip_on=False
    )
    ax.text(
        -0.14, len(rows) + 0.75, "his verdict", transform=tr, fontsize=8.6, color=INK2, fontweight="bold", clip_on=False
    )
    ax.text(0, len(rows) + 0.75, "±10-point band", fontsize=8.6, color=INK2, ha="center")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=BLUE, marker="o", lw=2, label="significant difference (exact test at 0.05)"),
        Line2D([], [], color=AQUA, marker="o", lw=2, label="equivalent within ±10 points (90% interval)"),
        Line2D([], [], color=GRAY, marker="o", lw=2, label="inconclusive"),
        Line2D([], [], color=GRAY, ls=(0, (2, 2)), lw=2, label="items treated as independent (under 10 clusters)"),
        Line2D(
            [],
            [],
            color=GRAY,
            marker="o",
            mfc="white",
            lw=0,
            mew=2,
            label="answer check on a design judged on tokens or by construction",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=8.4,
        labelcolor=INK2,
        ncol=2,
        bbox_to_anchor=(0.02, 0.035),
    )
    finish(
        fig,
        "fig1_forest",
        "Twenty-eight comparisons, read with intervals instead of item gaps",
        "Each line is a 95% interval for the paired difference in success rate on the chapter's main measure. "
        "Two differ from zero\nat the 0.05 level and three sit inside the ±10-point band. Clustered chapters "
        "with 10 or more clusters use cluster-robust intervals.",
        top=0.90,
    )


def fig_clusters():
    rows = [r for r in S["chapters"] if r["item_level"] and r.get("clustered")]
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    m = np.arange(1, 16)
    ax.plot(m, 2 / 2.0**m, color=INK2, lw=1.6, zorder=2)
    ax.axhline(0.05, color=ORANGE, lw=1.4, ls=(0, (4, 3)), zorder=1)
    ax.text(15.9, 0.058, "p = 0.05", color=INK, va="bottom", ha="right", fontsize=9)
    units = {
        3: "contracts",
        5: "tasks",
        11: "page versions",
        12: "prompts",
        14: "functions",
        21: "conversations",
        25: "notes",
    }
    offsets = {12: (8, 6), 11: (8, 6), 14: (8, 4), 21: (8, 4), 25: (8, 4), 5: (8, 4), 3: (-8, 10)}
    for r in rows:
        k = r["clusters_with_a_difference"]
        p = r["smallest_possible_p"]
        ax.plot(k, p, "o", ms=9, color=BLUE, mec="white", mew=1.5, zorder=3)
        dx, dy = offsets[r["chapter"]]
        txt = f"ch {r['chapter']}: {r['n']} items in {r['clusters']} {units[r['chapter']]}, {k} differ"
        ax.annotate(
            txt,
            (k, p),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            color=INK,
            ha="right" if dx < 0 else "left",
        )
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 2)
    ax.set_xlim(0.5, 16.2)
    ax.set_xticks(range(1, 16))
    ax.set_xlabel("Clusters in which the two designs differ at all")
    ax.set_ylabel("Smallest two-sided p a cluster permutation can return")
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.grid(axis="y", color=GRID, lw=0.6, which="major")
    fig.subplots_adjust(bottom=0.14, left=0.11)
    finish(
        fig,
        "fig2_clusters",
        "The number of independent units caps the evidence, whatever the item count",
        "Flipping the sign of each cluster's difference is an exact test with 2 to the power k outcomes, so "
        "with k clusters that differ\nno result can reach p below 2 / 2^k. Below six differing clusters, "
        "0.05 is out of reach.",
        top=0.85,
    )


def fig_rule():
    ns = np.arange(5, 61)
    oc = S["rule_oc"]["0.2"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True)
    cols = {"0.0": GRAY, "0.1": BLUE, "0.2": ORANGE}
    labs = {"0.0": "no real difference", "0.1": "agent truly +10 points", "0.2": "agent truly +20 points"}
    mc = {dl: [analyse.mcnemar_power(int(n), 0.2, float(dl)) for n in ns] for dl in ("0.0", "0.1", "0.2")}
    for ax, data, title in (
        (axes[0], oc, "Rule of thumb: ahead by 3 or more items"),
        (axes[1], mc, "Exact McNemar test at 0.05"),
    ):
        ax.axvspan(5, 30, color="#f1f1f1", lw=0, zorder=0)
        for dl, ys in data.items():
            ax.plot(ns, ys, color=cols[dl], lw=2, zorder=2)
            ax.text(61, ys[-1], labs[dl], color=INK, fontsize=8.4, va="center")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("Items per comparison")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlim(5, 60)
        ax.text(17.5, 0.97, "sizes used in\nthe thirty chapters", ha="center", va="top", fontsize=8, color=INK2)
    axes[0].set_ylabel("Chance the comparison reads 'agent ahead'")
    axes[0].set_ylim(0, 1)
    fig.subplots_adjust(wspace=0.55, right=0.83, left=0.08, bottom=0.16)
    finish(
        fig,
        "fig3_rule_of_thumb",
        "A fixed item gap is not a fixed error rate",
        "Both panels assume 20% of items come out differently under the two designs. The rule's false "
        "'ahead' rate climbs with sample size,\nwhile the exact test holds it below 5% but barely detects "
        "anything at the sizes used.",
        top=0.78,
    )


def fig_votes():
    sim = S["simulation"]
    sc = sim["scenarios"]
    k = len(sim["chapters"])
    obs = sim["observed_rule"]["ahead"]
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 7.4), sharex=True)
    for ax, (name, v) in zip(axes, sc.items(), strict=True):
        dist = np.array(v["ahead_dist"], float) / sum(v["ahead_dist"])
        x = np.arange(len(dist))
        ax.bar(x, dist, width=0.8, color=BLUE if name != "no net effect" else GRAY, edgecolor="white", lw=2, zorder=2)
        ax.axvline(obs, color=ORANGE, lw=1.6, ls=(0, (4, 3)), zorder=3)
        gain = v["mean_true_gain_points"]
        gain = 0.0 if abs(gain) < 0.05 else gain
        label = "no net effect (each chapter's own churn)" if name == "no net effect" else name
        ax.text(
            0.99,
            0.92,
            f"{label}\naverage true gain {gain:+.1f} points\n"
            f"'same result' is the majority in {100 * v['p_same_is_majority']:.1f}% of runs",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.8,
            color=INK,
        )
        ax.set_ylim(0, max(dist) * 1.35)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylabel("share of runs", fontsize=9)
    axes[0].text(obs + 0.15, axes[0].get_ylim()[1] * 0.92, f"observed: {obs}", color=INK, fontsize=8.8, va="top")
    axes[-1].set_xlim(-0.6, 14.6)
    axes[-1].set_xticks(range(0, 15))
    axes[-1].set_xlabel(f"Chapters out of {k} that read 'agent ahead' under the 3-item rule")
    fig.subplots_adjust(hspace=0.18, bottom=0.09)
    finish(
        fig,
        "fig4_vote_count",
        "What the scoreboard would say under known truths",
        f"{k} independent-item chapters re-simulated 20,000 times at their own sizes and baseline rates. "
        "Even when every design fixes 60% of\nthe simple design's failures, most chapters read 'same "
        "result'. Five 'ahead' readings are rare unless real gains exist.",
        top=0.88,
    )


def fig_sizes():
    sz = S["sample_sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9))
    ax = axes[0]
    ax.axhspan(5, 30, color="#f1f1f1", lw=0, zorder=0)
    cols = {"0.1": AQUA, "0.2": BLUE, "0.3": ORANGE}
    for psi, v in sz.items():
        mg = sorted(v["equivalence"])
        xs = [100 * float(x) for x in mg]
        ys = [v["equivalence"][x] for x in mg]
        ax.plot(xs, ys, "o-", color=cols[psi], lw=2, ms=6, zorder=2)
        ax.text(
            xs[0] - 1.3,
            ys[0],
            f"{int(100 * float(psi))}% of items differ",
            ha="right",
            va="center",
            fontsize=8.4,
            color=INK,
        )
    ax.set_yscale("log")
    ax.set_xlim(-8, 21.5)
    ax.set_xticks([5, 10, 15, 20])
    ax.set_xticklabels(["±5", "±10", "±15", "±20"])
    ax.set_ylim(4, 1500)
    ax.set_yticks([5, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(["5", "10", "30", "100", "300", "1000"])
    ax.set_xlabel("Equivalence margin, points")
    ax.set_ylabel("Items for 80% power")
    ax.set_title("Showing a tie within a margin", loc="left", fontsize=10.5)
    ax.text(20.5, 12, "chapter sizes", ha="right", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax = axes[1]
    n = np.arange(3, 400)
    up = 1 - 0.05 ** (1 / n)
    ax.plot(n, 100 * up, color=BLUE, lw=2)
    for nn in (10, 59, 299):
        u = 100 * (1 - 0.05 ** (1 / nn))
        ax.plot(nn, u, "o", color=BLUE, ms=7, mec="white", mew=1.5)
        ax.annotate(
            f"{nn} clean runs: below {u:.1f}%",
            (nn, u),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.4,
            color=INK,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.5, 100)
    ax.set_yticks([1, 3, 10, 30, 100])
    ax.set_yticklabels(["1%", "3%", "10%", "30%", "100%"])
    ax.set_xlabel("Trials with zero failures")
    ax.set_ylabel("95% upper bound on the failure rate")
    ax.set_title("What zero failures can rule out", loc="left", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.subplots_adjust(wspace=0.38, bottom=0.16, left=0.10)
    finish(
        fig,
        "fig5_sizes",
        "How many items the claims in the scoreboard would have needed",
        "Left: items needed to show two designs are within a margin of each other (TOST at 90% intervals, "
        "true difference zero).\nRight: the one-sided 95% Clopper-Pearson bound when nothing went wrong in n "
        "trials, the exact form of the rule of three.",
        top=0.80,
    )


if __name__ == "__main__":
    fig_forest()
    fig_clusters()
    fig_rule()
    fig_votes()
    fig_sizes()
