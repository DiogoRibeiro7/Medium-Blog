"""The three figures of the article, from results/ (run analysis.py first).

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

METHODS = [
    ("greedy", "greedy", MUTED),
    ("improved", "local search or Lagrangian", ORANGE),
    ("root", "solver, root node", AQUA),
    ("final", "solver, 2,000 nodes", BLUE),
]


def note(fig, text: str, y: float = 0.012) -> None:
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def gaps(r: dict) -> dict:
    return {
        "greedy": A.gap_pct(r["greedy"], r["best"]),
        "improved": A.gap_pct(r["improved"], r["best"]),
        "root": A.gap_pct(A.root_value(r["mip"]), r["best"]),
        "final": A.gap_pct(r["mip"]["value"], r["best"]),
    }


def fig1_gaps(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), gridspec_kw={"width_ratios": [9, 4, 4]}, sharey=True)
    for ax, family in zip(axes, A.FAMILIES, strict=True):
        fam = [r for r in rows if r["family"] == family]
        groups = list(dict.fromkeys(r["group"] for r in fam))
        grid(ax, "y")
        for gi, g in enumerate(groups):
            rs = [r for r in fam if r["group"] == g]
            for mi, (key, _, color) in enumerate(METHODS):
                vals = np.array([max(gaps(r)[key], 0.0) for r in rs])
                x = gi + (mi - 1.5) * 0.18 + np.linspace(-0.05, 0.05, len(vals))
                ax.scatter(x, vals, s=16, color=color, alpha=0.85, edgecolor="none", zorder=3)
                ax.plot(
                    [gi + (mi - 1.5) * 0.18 - 0.08, gi + (mi - 1.5) * 0.18 + 0.08],
                    [vals.mean()] * 2,
                    color=color,
                    linewidth=2.2,
                    zorder=4,
                )
        ax.set_xticks(range(len(groups)), groups)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_yticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
        ax.set_title(A.FAMILY_NAME[family].capitalize(), loc="left", fontsize=11)
        ax.set_xlabel("instance set")
    axes[0].set_ylabel("% above the optimal or best known value")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=6, label=lab) for _, lab, c in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle(
        "The solver's root node is at least as good as both heuristics on every instance, "
        "and branching closes most of the rest",
        x=0.01,
        ha="left",
    )
    note(
        fig,
        "One dot per instance, bars are set means. Symmetric log scale, zero at the bottom. "
        "OR-Library, HiGHS 1.16.1 on one thread.",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out / "fig1_gaps.png", dpi=150)
    plt.close(fig)


def trajectory(mip: dict, best: float, grid_nodes: np.ndarray) -> np.ndarray:
    return np.array([A.gap_pct(A.incumbent_at(mip, int(n)), best) for n in grid_nodes])


def fig2_anytime(rows: list[dict], out: Path) -> None:
    panels = [
        ("scp", ("NRE", "NRF", "NRG", "NRH"), "Set covering, sets NRE to NRH"),
        ("gap", ("C", "D"), "Generalised assignment, types C and D"),
    ]
    colors = {"NRE": BLUE, "NRF": MAGENTA, "NRG": AQUA, "NRH": ORANGE, "C": AQUA, "D": MAGENTA}
    nodes = np.unique(np.r_[0, np.round(np.logspace(0, np.log10(A.NODE_LIMIT), 60))]).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    for ax, (family, groups, title) in zip(axes, panels, strict=True):
        grid(ax)
        for g in groups:
            rs = [r for r in rows if r["family"] == family and r["group"] == g]
            for r in rs:
                ax.step(
                    nodes + 1,
                    trajectory(r["mip"], r["best"], nodes),
                    where="post",
                    color=colors[g],
                    alpha=0.55,
                    linewidth=1.3,
                )
            imp = np.mean([A.gap_pct(r["improved"], r["best"]) for r in rs])
            ax.axhline(imp, color=colors[g], linestyle="--", linewidth=1.2)
            ax.plot([], [], color=colors[g], linewidth=1.6, label=f"{g}: solver, one line per instance")
            ax.plot([], [], color=colors[g], linestyle="--", linewidth=1.2, label=f"{g}: better heuristic, set mean")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1, A.NODE_LIMIT * 1.5)
        ax.set_ylim(-0.3, None)
        ax.set_xlabel("branch-and-bound nodes explored, plus one")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("best solution so far, % above best known")
    fig.suptitle("Hardest sets: the solver's best solution so far against the nodes it has explored", x=0.01, ha="left")
    note(
        fig,
        "Solutions found at the root node are plotted at 1. Each run stops at 2,000 nodes.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "fig2_anytime.png", dpi=150)
    plt.close(fig)


def fig3_lp_gap(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    grid(ax)
    colors = {"scp": BLUE, "ufl": AQUA, "gap": MAGENTA}
    for family in A.FAMILIES:
        fam = [r for r in rows if r["family"] == family]
        lp = np.array([max(-A.gap_pct(r["lp_bound"], r["best"]), 0.0) for r in fam])
        nodes = np.array([r["mip"]["nodes"] for r in fam])
        proved = np.array([r["mip"]["status"] == "Optimal" for r in fam])
        ax.scatter(
            lp[proved],
            nodes[proved],
            s=38,
            color=colors[family],
            edgecolor=SURFACE,
            linewidth=0.8,
            label=f"{A.FAMILY_NAME[family]}, proved optimal",
            zorder=3,
        )
        if (~proved).any():
            ax.scatter(
                lp[~proved],
                nodes[~proved],
                s=46,
                facecolor=SURFACE,
                edgecolor=colors[family],
                linewidth=1.6,
                label=f"{A.FAMILY_NAME[family]}, not proved",
                zorder=3,
            )
    ax.axhline(A.NODE_LIMIT, color=INK2, linestyle="--", linewidth=1)
    ax.text(0.0005, A.NODE_LIMIT * 1.12, "node limit", fontsize=8.5, color=INK2)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(-0.002, 60)
    ax.set_xticks([0, 0.01, 0.1, 1, 10], ["0", "0.01", "0.1", "1", "10"])
    ax.set_yscale("log")
    ax.set_ylim(0.7, A.NODE_LIMIT * 2.5)
    ax.set_xlabel("LP relaxation, % below the optimal or best known value")
    ax.set_ylabel("branch-and-bound nodes")
    ax.legend(loc="center left", frameon=False, fontsize=8.5)
    ax.set_title(
        "A loose LP bound is what the solver cannot close, but a tight one does not guarantee a proof",
        loc="left",
        fontsize=11,
    )
    note(
        fig,
        "One point per instance (94). Instances proved at the root sit at one node.\n25 instances (14 facility "
        "location, 10 set covering, 1 assignment) have an exact LP bound and share the leftmost point.",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "fig3_lp_gap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((src / "results.json").read_text())["results"]
    fig1_gaps(rows, out)
    fig2_anytime(rows, out)
    fig3_lp_gap(rows, out)


if __name__ == "__main__":
    main()
