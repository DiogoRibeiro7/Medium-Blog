"""Figures for the retrieval article, drawn from ``results/summary.json``.

    python report.py > output.txt
    python figures.py

Writes five PNG files to ``publication_figures/``:

- ``fig1_ndcg_by_dataset``: mean nDCG@10 of the eight retrievers on each dataset, with 95% intervals.
- ``fig2_ceiling``: share of queries with no relevant document in the top 10, by retriever and dataset,
  next to the share no retriever finds.
- ``fig3_paired_differences``: paired differences in nDCG@10 for four comparisons, with 95% intervals
  and the minimum detectable difference of each dataset.
- ``fig4_miss_overlap``: which queries BM25 and the bge-base encoder each find in their top 10.
- ``fig5_better_worse``: share of queries whose nDCG@10 rises or falls when a stage is added or swapped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np

HERE: Final[Path] = Path(__file__).resolve().parent
OUT: Final[Path] = HERE / "publication_figures"

# Categorical slots 1 to 3 of the reference palette, validated all-pairs in light mode; the fourth
# family (reranking) is drawn in ink with its own marker. Every series is also named on an axis.
BLUE: Final[str] = "#257de0"
ORANGE: Final[str] = "#f47230"
AQUA: Final[str] = "#00b894"
INK: Final[str] = "#191919"
INK_2: Final[str] = "#666666"
GRID: Final[str] = "#e6e6e6"
LIGHT: Final[str] = "#c8c8c8"
# Diverging poles of the reference palette (blue 500 and red), validated as a pair in light mode.
GAIN: Final[str] = "#2370cd"
LOSS: Final[str] = "#ec4647"

DATASETS: Final[list[str]] = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa"]
LABEL: Final[dict[str, str]] = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "fiqa": "FiQA-2018",
}
SYSTEMS: Final[list[str]] = [
    "bm25",
    "dense-minilm",
    "dense-bge-small",
    "dense-bge-base",
    "hybrid-minilm",
    "hybrid-bge-small",
    "hybrid-bge-base",
    "rerank",
]
NAME: Final[dict[str, str]] = {
    "bm25": "BM25",
    "dense-minilm": "Dense, MiniLM",
    "dense-bge-small": "Dense, bge-small",
    "dense-bge-base": "Dense, bge-base",
    "hybrid-minilm": "Hybrid, MiniLM",
    "hybrid-bge-small": "Hybrid, bge-small",
    "hybrid-bge-base": "Hybrid, bge-base",
    "rerank": "Hybrid bge-base + rerank",
}


def family(system: str) -> tuple[str, str]:
    if system == "bm25":
        return BLUE, "o"
    if system.startswith("dense"):
        return ORANGE, "s"
    if system.startswith("hybrid"):
        return AQUA, "D"
    return INK, "*"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "savefig.dpi": 200,
            "savefig.facecolor": "white",
        }
    )


def fig1(s: dict) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 5.2), sharey=True)
    y = np.arange(len(SYSTEMS))[::-1]
    for ax, d in zip(axes, DATASETS, strict=True):
        m = s["datasets"][d]["means"]
        for yi, sys_ in zip(y, SYSTEMS, strict=True):
            colour, marker = family(sys_)
            v, lo, hi = m[sys_]["ndcg10"], m[sys_]["ndcg10_lo"], m[sys_]["ndcg10_hi"]
            ax.plot([lo, hi], [yi, yi], color=colour, lw=2, solid_capstyle="round")
            ax.plot(v, yi, marker, color=colour, ms=9 if marker == "*" else 7, mec="white", mew=1.5, zorder=3)
        ax.set_title(f"{LABEL[d]} (n = {s['datasets'][d]['n_queries']:,})", fontsize=10.5, loc="left")
        ax.grid(axis="y", visible=False)
        lo_all = min(m[x]["ndcg10_lo"] for x in SYSTEMS)
        hi_all = max(m[x]["ndcg10_hi"] for x in SYSTEMS)
        pad = 0.08 * (hi_all - lo_all)
        ax.set_xlim(lo_all - pad, hi_all + pad)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([NAME[x] for x in SYSTEMS])
    fig.supxlabel("Mean nDCG@10 over the test queries (dot) with a 95% bootstrap interval (line)", fontsize=10)
    fig.suptitle("Eight retrievers on five BEIR test sets", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(OUT / "fig1_ndcg_by_dataset.png")
    plt.close(fig)


def fig2(s: dict) -> None:
    shown = ["bm25", "dense-bge-base", "hybrid-bge-base", "rerank"]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    y = np.arange(len(DATASETS))[::-1]
    for yi, d in zip(y, DATASETS, strict=True):
        m = s["datasets"][d]["means"]
        vals = [m[x]["miss10"] for x in shown]
        ax.plot([min(vals), max(vals)], [yi, yi], color=LIGHT, lw=2, zorder=1)
        for x in shown:
            colour, marker = family(x)
            ax.plot(
                m[x]["miss10"], yi, marker, color=colour, ms=10 if marker == "*" else 8, mec="white", mew=1.5, zorder=3
            )
        floor = s["datasets"][d]["none_hit10"]
        ax.plot(floor, yi, "|", color=INK_2, ms=18, mew=2, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[d] for d in DATASETS])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{100 * v:.0f}%"))
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], ls="", marker=family(x)[1], color=family(x)[0], ms=9, label=NAME[x]) for x in shown
    ] + [plt.Line2D([], [], ls="", marker="|", color=INK_2, ms=14, mew=2, label="No retriever of the eight")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9.5)
    ax.set_xlabel("Queries with no relevant document in the top 10")
    ax.set_title("What no answer can recover: retrieval misses at 10", loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_ceiling.png")
    plt.close(fig)


def fig3(s: dict) -> None:
    comps = [
        ("dense-bge-base|bm25", "Dense bge-base minus BM25"),
        ("hybrid-bge-base|dense-bge-base", "Hybrid minus its dense half"),
        ("rerank|hybrid-bge-base", "Reranked minus hybrid"),
        ("dense-bge-base|dense-bge-small", "bge-base minus bge-small"),
    ]
    fig, axes = plt.subplots(1, len(comps), figsize=(13, 4.6), sharey=True)
    y = np.arange(len(DATASETS))[::-1]
    for ax, (key, title) in zip(axes, comps, strict=True):
        rows = s["comparisons"][key]["rows"]
        for yi, d in zip(y, DATASETS, strict=True):
            r = rows[d]
            ax.axhspan(yi - 0.32, yi + 0.32, xmin=0, xmax=1, color="white", zorder=0)
            ax.plot([-r["mdd"], r["mdd"]], [yi - 0.22, yi - 0.22], color=LIGHT, lw=5, solid_capstyle="butt", zorder=1)
            colour = BLUE if (r["lo"] > 0 or r["hi"] < 0) else INK_2
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=colour, lw=2, zorder=2)
            ax.plot(r["diff"], yi, "o", color=colour, ms=7, mec="white", mew=1.5, zorder=3)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=9)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[d] for d in DATASETS])
    fig.supxlabel(
        "Difference in mean nDCG@10 with a 95% bootstrap interval over queries. Blue: interval excludes zero. "
        "Grey bar: smallest difference the query set could detect (80% power).",
        fontsize=9.5,
    )
    fig.suptitle("Paired comparisons, query by query", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "fig3_paired_differences.png")
    plt.close(fig)


def fig4(s: dict) -> None:
    parts = [
        ("both", "Both find one", LIGHT),
        ("only_a", "Only BM25", BLUE),
        ("only_b", "Only dense bge-base", ORANGE),
        ("neither", "Neither", INK_2),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(DATASETS))[::-1]
    for yi, d in zip(y, DATASETS, strict=True):
        o = s["overlap"][d]
        left = 0.0
        for key, _label, colour in parts:
            w = o[key] / o["n"]
            ax.barh(yi, w, left=left, color=colour, height=0.6, edgecolor="white", linewidth=2)
            if key in ("only_a", "only_b") and w >= 0.04:
                ax.text(
                    left + w / 2,
                    yi,
                    f"{100 * w:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
            left += w
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[d] for d in DATASETS])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{100 * v:.0f}%"))
    ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _k, lab, c in parts]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=9.5)
    ax.set_title("Who finds a relevant document in the top 10, query by query", loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_miss_overlap.png")
    plt.close(fig)


def fig5(s: dict) -> None:
    gates = [
        ("dense-bge-base|bm25", "Swap BM25 for bge-base"),
        ("hybrid-bge-base|dense-bge-base", "Add BM25 to bge-base by RRF"),
        ("rerank|hybrid-bge-base", "Add the cross-encoder"),
    ]
    fig, axes = plt.subplots(1, len(gates), figsize=(13, 4.6), sharey=True)
    y = np.arange(len(DATASETS))[::-1]
    for ax, (key, title) in zip(axes, gates, strict=True):
        rows = s["gates"][key]["rows"]
        for yi, d in zip(y, DATASETS, strict=True):
            r = rows[d]
            worse, better, equal = r["worse"] / r["n"], r["better"] / r["n"], r["equal"] / r["n"]
            ax.barh(yi, -worse, color=LOSS, height=0.6, edgecolor="white", linewidth=2)
            ax.barh(yi, better, color=GAIN, height=0.6, edgecolor="white", linewidth=2)
            ax.text(-worse - 0.015, yi, f"{100 * worse:.0f}%", ha="right", va="center", fontsize=9, color=INK)
            ax.text(better + 0.015, yi, f"{100 * better:.0f}%", ha="left", va="center", fontsize=9, color=INK)
            ax.text(-0.97, yi, f"{100 * equal:.0f}% equal", ha="left", va="center", fontsize=8.5, color=INK_2)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_xlim(-0.98, 0.8)
        ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{100 * abs(v):.0f}%"))
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[d] for d in DATASETS])
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=LOSS, label="Queries with lower nDCG@10 after the change"),
        plt.Rectangle((0, 0), 1, 1, color=GAIN, label="Queries with higher nDCG@10 after the change"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("What each change does to individual queries", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "fig5_better_worse.png")
    plt.close(fig)


def main() -> None:
    s = json.loads((HERE / "results" / "summary.json").read_text())
    OUT.mkdir(exist_ok=True)
    style()
    fig1(s)
    fig2(s)
    fig3(s)
    fig4(s)
    fig5(s)


if __name__ == "__main__":
    main()
