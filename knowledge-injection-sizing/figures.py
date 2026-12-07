"""Figures for the knowledge-injection sizing article, drawn from ``results/summary.json``.

    python sizing.py > output.txt
    python figures.py

Writes three PNG files to ``publication_figures/``:

- ``fig1_compute_vs_exposures``: H100-hours of continued pretraining against the number of times each
  fact is seen, next to one embedding pass over the corpus and Llama 3.1 405B's whole pretraining.
- ``fig2_capacity``: how many 20-bit facts per page of the corpus the weights can hold, by model size.
- ``fig3_break_even``: questions a retrieval system can answer before its reading has cost as much compute
  as training the corpus into the weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

from sizing import (
    CHUNK_TOKENS,
    FACT_BITS,
    LLAMA31_HOURS,
    QUESTIONS_PER_DAY,
    TOKENS_PER_PAGE,
    break_even_queries,
    cpt_hours,
)

HERE: Final[Path] = Path(__file__).resolve().parent
OUT: Final[Path] = HERE / "publication_figures"

# Categorical slots 1 to 3 of the reference palette (validated all-pairs, light mode). Their contrast
# on white is below 3:1 for two of them, so every series is also direct-labelled and drawn in its
# own line style.
BLUE: Final[str] = "#257de0"
ORANGE: Final[str] = "#f47230"
AQUA: Final[str] = "#00b894"
INK: Final[str] = "#191919"
INK_2: Final[str] = "#666666"
GRID: Final[str] = "#e6e6e6"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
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


def human(x: float, _pos: object = None) -> str:
    """Axis labels in words: 1k, 1M, 1B, 1T."""
    for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            v = x / div
            return f"{v:.0f}{suffix}" if v >= 1 and v == round(v) else f"{v:g}{suffix}"
    return f"{x:g}"


def log_axes(ax: plt.Axes, which: str = "both") -> None:
    if which in ("x", "both"):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(human))
    if which in ("y", "both"):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax.grid(which="minor", visible=False)


def label_along(
    ax: plt.Axes, fig: plt.Figure, x0: float, x1: float, y0: float, y1: float, text: str, offset_pts: float = 7.0
) -> None:
    """Write ``text`` along the straight (on screen) segment from (x0, y0) to (x1, y1), just above it.

    Call after the limits and the layout are final, so the on-screen angle is the drawn one.
    """
    fig.canvas.draw()
    (a, b), (c, d) = ax.transData.transform([(x0, y0), (x1, y1)])
    angle = float(np.degrees(np.arctan2(d - b, c - a)))
    ax.annotate(
        text,
        xy=(x0, y0),
        xytext=(0, offset_pts),
        textcoords="offset points",
        rotation=angle,
        rotation_mode="anchor",
        ha="left",
        va="bottom",
        color=INK,
        fontsize=10,
    )


def fig1(summary: dict) -> None:
    tokens = summary["tokens"]
    embed = summary["embed"]["central"]
    m = np.logspace(0, 3, 200)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for model, colour, ls in (("70B", ORANGE, "-"), ("8B", BLUE, "--")):
        central = np.array([cpt_hours(model, tokens["central"], x) for x in m])
        low = np.array([cpt_hours(model, tokens["low"], x) for x in m])
        high = np.array([cpt_hours(model, tokens["high"], x) for x in m])
        ax.fill_between(m, low, high, color=colour, alpha=0.12, linewidth=0)
        ax.plot(m, central, color=colour, lw=2, ls=ls)
    ref = LLAMA31_HOURS["405B"]
    ax.axhline(ref, color=INK_2, lw=1.2, ls=":")
    ax.text(1.05, ref * 1.25, "All of Llama 3.1 405B's pretraining (30.8M H100-hours)", color=INK_2, fontsize=9.5)
    ax.axhspan(embed["hours_low"], embed["hours_high"], color=AQUA, alpha=0.35, linewidth=0)
    ax.text(
        1.05,
        embed["hours_high"] * 1.35,
        "One embedding pass over the corpus (0.6B encoder)",
        color=INK,
        fontsize=9.5,
    )
    for x, label in (
        (100, "100 exposures:\nabout 1 bit/param"),
        (350, "EntiGraph:\n350x tokens"),
        (1000, "1,000:\n2 bits/param"),
    ):
        ax.axvline(x, color=GRID, lw=1.2, zorder=0)
        ax.text(x * 0.93, 45, label, ha="right", va="bottom", color=INK_2, fontsize=8.5)
    log_axes(ax)
    ax.set_xlim(1, 1000)
    ax.set_ylim(30, 2e9)
    ax.set_xlabel("Times each fact is seen in training (exposures, m)")
    ax.set_ylabel("H100-hours")
    ax.set_title("Training 100 TB of PDFs into the weights against embedding it once", loc="left", fontsize=13)
    fig.text(
        0.01,
        0.01,
        "Central line: 5.3 tokens per KB of PDF (0.53T tokens). Band: 1 to 20 tokens per KB. Hours scaled from the "
        "Llama 3.1 model card.",
        color=INK_2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for model in ("70B", "8B"):
        x0, x1 = 1.3, 8.0
        label_along(
            ax,
            fig,
            x0,
            x1,
            cpt_hours(model, tokens["central"], x0),
            cpt_hours(model, tokens["central"], x1),
            f"Continued pretraining, {model}",
        )
    fig.savefig(OUT / "fig1_compute_vs_exposures.png")
    plt.close(fig)


def fig2(summary: dict) -> None:
    d = summary["tokens"]["central"]
    d_low = summary["tokens"]["low"]
    d_high = summary["tokens"]["high"]
    n = np.logspace(9, np.log10(405e9), 200)
    bpp_100 = summary["bits_per_param_100_llama"]

    def per_page(params: np.ndarray, bpp: float, tokens: float) -> np.ndarray:
        facts = params * bpp / FACT_BITS
        return facts / tokens * TOKENS_PER_PAGE

    fig, ax = plt.subplots(figsize=(9, 5.6))
    for bpp, colour, ls, label in (
        (2.0, BLUE, "-", "1,000 exposures, 2 bits per parameter"),
        (bpp_100, ORANGE, "--", f"100 exposures, LLaMA-type, {bpp_100:.2f} bits per parameter"),
    ):
        ax.fill_between(n, per_page(n, bpp, d_high), per_page(n, bpp, d_low), color=colour, alpha=0.12, linewidth=0)
        y = per_page(n, bpp, d)
        ax.plot(n, y, color=colour, lw=2, ls=ls)
        if colour == BLUE:
            ax.annotate(
                label, xy=(n[-1], y[-1]), xytext=(-6, 8), textcoords="offset points", ha="right", color=INK, fontsize=10
            )
        else:
            ax.annotate(
                label, xy=(n[8], y[8]), xytext=(0, -18), textcoords="offset points", ha="left", color=INK, fontsize=10
            )
        for size in (8e9, 70e9, 405e9):
            v = per_page(np.array([size]), bpp, d)[0]
            ax.plot(size, v, "o", ms=8, color=colour, mec="white", mew=2, zorder=5)
    for yv, text in ((1.0, "one fact per page"), (TOKENS_PER_PAGE / 25, "one fact per 25-token sentence")):
        ax.axhline(yv, color=INK_2, lw=1.1, ls=":")
        ax.text(1.05e9, yv * 1.12, text, color=INK_2, fontsize=9.5)
    for size, name in ((8e9, "8B"), (70e9, "70B"), (405e9, "405B")):
        ax.text(size, 0.0105, name, ha="center", color=INK_2, fontsize=9.5)
    log_axes(ax)
    ax.set_xlim(1e9, 5.5e11)
    ax.set_ylim(0.01, 300)
    ax.set_xlabel("Parameters")
    ax.set_ylabel("20-bit facts per page the weights can hold")
    ax.set_title("How dense the corpus may be for its facts to fit in the weights", loc="left", fontsize=13)
    fig.text(
        0.01,
        0.01,
        "Capacity from Allen-Zhu and Li (2025). Lines: 0.53T tokens, 650 tokens per page. Bands: 0.1T to 2T tokens.",
        color=INK_2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig2_capacity.png")
    plt.close(fig)


def fig3(summary: dict) -> None:
    d = summary["tokens"]["central"]
    m = np.logspace(0, 3, 200)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for ctx, colour, ls in (
        (2 * CHUNK_TOKENS, AQUA, "-."),
        (10 * CHUNK_TOKENS, BLUE, "-"),
        (40 * CHUNK_TOKENS, ORANGE, "--"),
    ):
        y = np.array([break_even_queries(d, x, ctx) for x in m])
        ax.plot(m, y, color=colour, lw=2, ls=ls)
    for years in (1, 10, 100):
        q = QUESTIONS_PER_DAY * 365.25 * years
        ax.axhline(q, color=INK_2, lw=1.1, ls=":")
        ax.text(
            950,
            q * 1.15,
            f"100,000 questions a day for {years} year{'s' if years > 1 else ''}",
            color=INK_2,
            fontsize=9.5,
            ha="right",
        )
    log_axes(ax)
    ax.set_xlim(1, 1000)
    ax.set_ylim(1e7, 3e12)
    ax.set_xlabel("Times each fact would be seen in training (exposures, m)")
    ax.set_ylabel("Questions answered before training would\nhave cost the same compute")
    ax.set_title("Reading at question time against training once", loc="left", fontsize=13)
    fig.text(
        0.01,
        0.01,
        "Break-even = 3 D m / (k c): training is 6 N D m, reading is 2 N k c per question, so model size cancels. "
        "D = 0.53T tokens.",
        color=INK_2,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ctx, x0 in ((2 * CHUNK_TOKENS, 14.0), (10 * CHUNK_TOKENS, 14.0), (40 * CHUNK_TOKENS, 60.0)):
        x1 = x0 * 6
        label_along(
            ax,
            fig,
            x0,
            x1,
            break_even_queries(d, x0, ctx),
            break_even_queries(d, x1, ctx),
            f"{ctx:,} retrieved tokens per question",
        )
    fig.savefig(OUT / "fig3_break_even.png")
    plt.close(fig)


def main() -> None:
    summary = json.loads((HERE / "results" / "summary.json").read_text())
    OUT.mkdir(exist_ok=True)
    style()
    fig1(summary)
    fig2(summary)
    fig3(summary)


if __name__ == "__main__":
    main()
