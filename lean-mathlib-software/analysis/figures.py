"""Draw the article's figures from the committed tables in analysis/tables/."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
OUT = HERE.parent / "publication_figures"

# Reference palette, light mode: categorical slots 1 and 2, text and grid inks.
LEAN3 = "#257de0"
LEAN4 = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
SHADE = "#f2f2f2"
PORT = (
    date(2022, 10, 1),
    date(2023, 7, 15),
)  # coordinated port, to the mathlib 3 freeze

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read(name: str) -> list[dict]:
    with (TABLES / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def thousands(ax) -> None:
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
    )


def fig_growth() -> None:
    rows = read("growth.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    style(ax)
    ax.axvspan(*PORT, color=SHADE, zorder=0)
    ax.text(
        PORT[0],
        1.0,
        " port to Lean 4",
        transform=ax.get_xaxis_transform(),
        va="top",
        color=INK_2,
        fontsize=9,
    )
    for label, colour, name in (
        ("mathlib (Lean 3)", LEAN3, "mathlib, Lean 3"),
        ("Mathlib (Lean 4)", LEAN4, "Mathlib, Lean 4"),
    ):
        pts = [
            (date.fromisoformat(r["date"]), int(r["theorems"]))
            for r in rows
            if r["library"] == label
        ]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colour, linewidth=2, solid_capstyle="round")
        ax.plot(
            xs[-1],
            ys[-1],
            "o",
            color=colour,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        ax.annotate(
            f"{name}\n{ys[-1]:,} at {xs[-1]:%b %Y}",
            (xs[-1], ys[-1]),
            xytext=(-6, 10),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=INK,
            fontsize=9,
        )
    thousands(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0, 225_000)
    ax.set_title(
        "Theorem and lemma statements written in Mathlib's source, 2017–2026",
        loc="left",
        color=INK,
        fontsize=11.5,
    )
    fig.text(
        0.01,
        0.01,
        "Quarterly snapshots of the git history. Counts lines that open with theorem or lemma, so "
        "declarations Lean generates\n(for example with to_additive) are not counted. Source: "
        "leanprover-community/mathlib and mathlib4, pinned commits in\nanalysis/history.py. "
        "Figure: Diogo Ribeiro.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "fig1_mathlib_growth.png")
    plt.close(fig)


def fig_maintenance() -> None:
    yearly = [r for r in read("yearly.csv") if 2017 <= int(r["year"]) <= 2026]
    growth = [r for r in read("growth.csv") if r["library"] == "Mathlib (Lean 4)"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]}
    )

    style(a)
    years = [int(r["year"]) for r in yearly]
    people = [int(r["authors"]) for r in yearly]
    bars = a.bar(years, people, width=0.72, color=LEAN3, edgecolor="white", linewidth=1)
    for rect, v, y in zip(bars, people, years):
        if y in (years[0], years[-1]) or v == max(people):
            a.annotate(
                f"{v}",
                (rect.get_x() + rect.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
    a.set_xticks(years, [f"'{y % 100:02d}" for y in years])
    a.set_title(
        "People who authored a merged change, per year",
        loc="left",
        color=INK,
        fontsize=10,
    )
    a.text(
        0,
        -0.13,
        "2026 runs to 16 Nov (v4.36.0).",
        transform=a.transAxes,
        color=INK_2,
        fontsize=8,
    )

    style(b)
    xs = [date.fromisoformat(r["date"]) for r in growth]
    ys = [int(r["deprecated"]) for r in growth]
    b.plot(xs, ys, color=LEAN4, linewidth=2)
    b.plot(
        xs[-1],
        ys[-1],
        "o",
        color=LEAN4,
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    b.annotate(
        f"{ys[-1]:,}",
        (xs[-1], ys[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    thousands(b)
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    b.set_ylim(0, None)
    b.set_title(
        "Deprecation markers in Mathlib (Lean 4)", loc="left", color=INK, fontsize=10
    )

    fig.text(
        0.01,
        0.01,
        "Left: distinct human author names of merged changes (one author per pull request) in both "
        "repositories, bots removed. Right: deprecated attributes\nin the source at quarterly snapshots. "
        "Source: leanprover-community/mathlib and mathlib4 git history. Figure: Diogo Ribeiro.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig2_people_and_deprecations.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig_growth()
    fig_maintenance()


if __name__ == "__main__":
    main()
