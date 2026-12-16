"""Draw the article's figures from results/summary.json (run analyse.py first).

python figures.py      writes three PNG files to publication_figures/
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
DATA = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
SOURCE = "Data: Sierra Research, τ-bench and τ²-bench released runs. Analysis and figure: Diogo Ribeiro"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2})
plt.rcParams.update({"xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}


def canvas(title, subtitle, height=6.2):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.83, bottom=0.15)
    fig.text(0.02, 0.965, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.912, subtitle, fontsize=10.8, color=INK2, va="top")
    fig.text(0.02, 0.02, SOURCE, fontsize=8.8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def next_run():
    fig, ax = canvas(
        "How often the next run breaks the pattern",
        "Chance that one more run disagrees, after s runs of the same task that all agreed",
    )
    s = np.linspace(1, 7.3, 200)
    ax.plot(s, 50 / (s + 1), color=GRAY, lw=2, zorder=1)
    ax.text(5.3, 8.7, "one in 2(s + 1)", color=INK2)
    one, two = DATA["next_run"]["Sonnet 3.5"], DATA["next_run"]["tau2-bench"]
    ax.scatter(range(1, 8), np.multiply(one, 100), s=95, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.scatter(range(1, 4), np.multiply(two, 100), s=95, marker="D", color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
    for x, v in enumerate(one, 1):
        if x in (1, 2, 4, 7):
            ax.text(x + 0.09, 100 * v + 0.75, f"{100 * v:.0f}%", color=INK)
    ax.scatter([4.6], [23.2], s=95, color=BLUE, edgecolor="white", linewidth=2)
    ax.text(4.75, 23.2, "Claude 3.5 Sonnet on τ-bench, 8 runs per task", va="center", color=INK)
    ax.scatter([4.6], [21.2], s=95, marker="D", color=ORANGE, edgecolor="white", linewidth=2)
    ax.text(4.75, 21.2, "Four models on τ²-bench, 4 runs per task", va="center", color=INK)
    ax.set(xlim=(0.7, 7.6), ylim=(0, 27), xlabel="Runs that agreed so far, s")
    ax.set_yticks(range(0, 26, 5), [f"{v}%" for v in range(0, 26, 5)])
    save(fig, "fig1_next_run")


def worth():
    fig, ax = canvas(
        "Dropping settled tasks puts a lid on what the budget can buy",
        "Precision of the gap between two models, in runs per task of an even plan. Median of 20 comparisons, simulated",
        6.8,
    )
    fig.subplots_adjust(right=0.80)
    race = {name: {int(b): v[0] for b, v in row.items()} for name, row in DATA["race"].items()}
    ax.plot([3, 13], [3, 13], color=GRAY, lw=2)
    ax.text(13.15, 12.75, "even plan", va="center", color=INK)
    x = sorted(race["ceiling"])
    ax.plot(x, [race["ceiling"][b] for b in x], color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(13.15, race["ceiling"][13], "every pass rate known", va="center", color=INK)
    ax.plot(x, [race["proportional"][b] for b in x], color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.text(13.15, race["proportional"][13] + 0.35, "fewer runs, never none", va="center", color=INK)
    for k, shade in ((4, "#f9b08a"), (3, "#f69260"), (2, ORANGE)):
        row = race[f"drop after {k}"]
        x = sorted(row)
        ax.plot(x, [row[b] for b in x], color=shade, lw=2, marker="o", ms=7, mec="white", mew=1.5)
        ax.text(13.15, row[13], f"drop after {k} agree", va="center", color=INK)
    ax.set(xlim=(2.8, 13.05), ylim=(0, 18), xlabel="Runs per task actually paid for, on average")
    ax.set_ylabel("Worth, in runs per task of an even plan")
    ax.set_xticks([3, 4, 5, 6, 8, 10, 13])
    save(fig, "fig2_worth")


def stopping():
    fig, ax = canvas(
        "The clearer the gap, the more early stopping saves",
        "Share of a fixed plan's runs saved by stopping the whole comparison early, 20 model comparisons, simulated",
    )
    points = {name: (100 * gap, 100 * saved) for name, (saved, gap) in DATA["stop"].items()}
    xy = np.array(list(points.values()))
    rule = 100 * (1 - 13 / DATA["race"]["proportional"]["13"][0])
    ax.axhline(rule, color=ORANGE, lw=2)
    ax.text(15.9, rule + 1.9, "reweighting tasks by their noise, 13 runs per task", color=INK, ha="right", bbox=BOX)
    ax.scatter(xy[:, 0], xy[:, 1], s=95, color=BLUE, edgecolor="white", linewidth=1.2, alpha=0.75, zorder=3)
    for name, text, dx, dy, ha in (
        ("tau2-bench telecom: Sonnet 3.7 - GPT-4.1", "telecom, Sonnet 3.7 against GPT-4.1", -0.25, 0, "right"),
        ("tau2-bench retail: Sonnet 3.7 - GPT-4.1-mini", "retail, Sonnet 3.7 against GPT-4.1-mini", -0.25, 0, "right"),
        ("tau2-bench telecom: GPT-4.1-mini - o4-mini", "telecom, GPT-4.1-mini against o4-mini", 0.25, -2.6, "left"),
    ):
        x, y = points[name]
        ax.text(x + dx, y + dy, text, ha=ha, va="center", color=INK, fontsize=10, bbox=BOX)
    ax.set(xlim=(0, 16), ylim=(0, 78), xlabel="Observed gap between the two models, in percentage points")
    ax.set_yticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)])
    save(fig, "fig3_stopping")


if __name__ == "__main__":
    next_run()
    worth()
    stopping()
