"""Draw the three publication figures into publication_figures/.

Run from the repository root:  python analysis/figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import concepts as C
import lockin as L

FIG_DIR = L.ROOT / "publication_figures"

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = {"payload": "#257de0", "glue": "#f47230", "marketplace": "#00b894"}
ORDINAL = {"file": "#0f4a96", "component": "#257de0", "outside": "#84b9f3", "workaround": "#efefef"}
BLUES = ["#f2f7fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def fig_line_composition(sets) -> Path:
    order = sorted(L.PROVIDERS, key=lambda p: len(sets[("native", p)].lines))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    xmax = max(len(fs.lines) for fs in sets.values()) * 1.12
    for ax, style, title in zip(
        axes, L.STYLES, ["Native style: logic inline", "Thin style: logic in ci.sh"]
    ):
        for y, p in enumerate(order):
            c = sets[(style, p)].counts
            left = 0
            for cls in ("payload", "marketplace", "glue"):
                w = c[cls]
                if w:
                    ax.barh(y, w - 0.6, left=left, height=0.62, color=SERIES[cls], linewidth=0)
                left += w
            ax.text(left + 2, y, f"{left}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Non-blank, non-comment lines")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(order)), [L.LABELS[p] for p in order])
    handles = [
        Patch(color=SERIES[k], label=lab)
        for k, lab in [
            ("payload", "Payload: the project's own commands"),
            ("marketplace", "Marketplace: actions, tasks, orbs, pipes, plugins"),
            ("glue", "Glue: the provider's own keywords"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "The same pipeline on ten CI providers, line by line",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.06,
        0.935,
        "Moving the logic into one shell script shortens every file; "
        "most of what remains is provider glue.",
        fontsize=10,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    out = FIG_DIR / "fig1_line_composition.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_copy_share(sets) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.0))
    labels = [
        L.LABELS[p].replace(" Pipelines", "").replace(" Actions", "").replace(" CI/CD", "")
        for p in L.PROVIDERS
    ]
    bounds = [0, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 1.0]
    for ax, style, title in zip(axes, L.STYLES, ["Native style", "Thin style"]):
        m = L.copy_matrix(sets, style)
        n = len(L.PROVIDERS)
        for i in range(n):
            for j in range(n):
                if i == j:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=SURFACE, edgecolor=AXIS, lw=0.6))
                    ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=8, color=INK2)
                    continue
                v = m[i][j]
                k = max(b for b in range(len(bounds) - 1) if v >= bounds[b])
                color = BLUES[k]
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor=SURFACE, lw=2))
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{v * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#ffffff" if k >= 5 else INK,
                )
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_xticks([x + 0.5 for x in range(n)], labels, rotation=55, ha="right", fontsize=8.5)
        ax.set_yticks([y + 0.5 for y in range(n)], labels, fontsize=8.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("equal")
        mean = L.off_diagonal_mean(m)
        ax.set_title(f"{title}: mean {mean * 100:.1f}% copyable", loc="left", fontsize=11, pad=8)
        ax.set_xlabel("Target provider (the file you have to write)")
        ax.set_ylabel("Source provider (the file you already have)")
    handles = [
        Patch(
            facecolor=BLUES[k],
            edgecolor=AXIS,
            linewidth=0.5,
            label=f"{bounds[k] * 100:.0f}–{bounds[k + 1] * 100:.0f}%",
        )
        for k in range(len(bounds) - 1)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=8,
        frameon=False,
        fontsize=8.5,
        title="Share of the target's lines found verbatim in the source",
        title_fontsize=9,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle(
        "How much of one provider's CI file can be copied from another's",
        x=0.04,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.04,
        0.935,
        "Line-identical after trimming indentation. Families copy well "
        "(GitHub and Forgejo, Woodpecker and Drone); almost nothing else does.",
        fontsize=10,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.93))
    out = FIG_DIR / "fig2_copy_share.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_concepts() -> Path:
    providers = L.PROVIDERS
    concepts = C.CONCEPTS
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    short = {
        "file": "file",
        "component": "component",
        "outside": "outside",
        "workaround": "workaround",
    }
    for i, (key, _) in enumerate(concepts):
        for j, p in enumerate(providers):
            cat, note, _src = C.GRID[key][p]
            face = ORDINAL[cat]
            ax.add_patch(
                Rectangle(
                    (j, i),
                    1,
                    1,
                    facecolor=face,
                    edgecolor=SURFACE,
                    lw=2.5,
                    hatch="////" if cat == "workaround" else None,
                )
            )
            txt = short[cat]
            if key == "schedule" and "UTC" in note and "time zone" not in note:
                txt += "\nUTC only"
            ax.text(
                j + 0.5,
                i + 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=7.6,
                color="#ffffff" if cat in ("file", "component") else INK,
                bbox={"facecolor": "#efefef", "edgecolor": "none", "pad": 1.2}
                if cat == "workaround"
                else None,
            )
    n, k = len(providers), len(concepts)
    ax.set_xlim(0, n)
    ax.set_ylim(k, 0)
    ax.set_xticks(
        [x + 0.5 for x in range(n)],
        [L.LABELS[p] for p in providers],
        rotation=35,
        ha="right",
        fontsize=9,
    )
    ax.set_yticks([y + 0.5 for y in range(k)], [lab for _, lab in concepts], fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [
        Patch(facecolor=ORDINAL["file"], label="file: the provider's own keywords"),
        Patch(facecolor=ORDINAL["component"], label="component: an action, task, orb or plugin"),
        Patch(facecolor=ORDINAL["outside"], label="outside: settings, UI, CLI or API"),
        Patch(
            facecolor=ORDINAL["workaround"],
            hatch="////",
            edgecolor=AXIS,
            label="workaround: no direct equivalent",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.suptitle(
        "Where each part of the pipeline lives, provider by provider",
        x=0.03,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.03,
        0.935,
        "Eight concepts every provider understands; no concept is expressed "
        "the same way on all ten.",
        fontsize=10,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    out = FIG_DIR / "fig3_where_concepts_live.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    sets = L.load_all()
    for path in (fig_line_composition(sets), fig_copy_share(sets), fig_concepts()):
        print(path.relative_to(L.ROOT))


if __name__ == "__main__":
    main()
