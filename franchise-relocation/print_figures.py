"""Print versions of the four publication figures, for the book (run fetch.py and analysis.py first).

    python print_figures.py      # writes figures/print/fig*.pdf

Each figure is drawn again from results/results.json, the same results as the Medium PNG in
publication_figures/, 117 mm wide (the book's text width) and without the title, subtitle and
source line, which the book's caption carries. The drawing uses UltraPlot in the house style of
medium-research-lab, the shared figure module pinned in requirements.txt, so the print figures
match the rest of the book. The Medium PNGs are unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from medium_research.visualisation import (
    HOUSE_PALETTE,
    HOUSE_TEXT,
    HOUSE_TEXT_SECONDARY,
    FigureProfile,
    export_print,
    house_axes,
    house_figure,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "print"
BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN = HOUSE_PALETTE
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
SHADE, WHITE = "#e6e6e6", "#ffffff"


def fig1(profile: FigureProfile, res: dict) -> Any:
    """Relocation rate per 1,000 franchise-seasons, US leagues then European countries."""
    small = profile.font_points - 1
    rows = res["by_league"]
    order = [r for r in rows if r["kind"] == "US"] + [r for r in rows if r["kind"] == "EU"]
    colors = [ORANGE if r["kind"] == "US" else BLUE for r in order]
    fig, ax = house_figure(profile)
    n_us = sum(r["kind"] == "US" for r in order)
    y = np.array([i if i < n_us else i + 0.7 for i in range(len(order))])  # a gap between the two groups
    ax.barh(y, [r["rate"] for r in order], width=0.72, absolute_width=True, color=colors, edgecolor=WHITE, linewidth=0.6)
    for yy, r in zip(y, order, strict=True):
        if r["rate"] > 0.05:
            ax.text(r["rate"] + 0.12, yy, f"{r['rate']:.1f}  ({r['relocations']} in {r['seasons']:,})", va="center", fontsize=small, color=INK)
        else:
            ax.text(0.12, yy, f"0  (0 in {r['seasons']:,} club-seasons)", va="center", fontsize=small, color=MUTED)
    ax.set_yticks(y, [r["league"] for r in order])
    ax.set_xlabel("metropolitan relocations per 1,000 franchise-seasons, 1950-2025")
    ax.set_xlim(0, 13)
    house_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y[-1] + 0.6, -1.3)
    ax.text(0.12, -0.95, "US major leagues", fontsize=small, color=ORANGE, fontweight="bold")
    ax.text(0.12, n_us - 0.05, "European top divisions", fontsize=small, color=BLUE, fontweight="bold")
    return fig


def fig2(profile: FigureProfile, res: dict) -> Any:
    """Timeline: every relocation as a tick by year and league."""
    small = profile.font_points - 1
    relo = res["relocations"]
    us_leagues = ["NFL", "NBA", "MLB", "NHL", "MLS"]
    eu_row = "European\ntop flights"
    rows = [*us_leagues, eu_row]
    ypos = {lg: i for i, lg in enumerate(rows)}
    fig, ax = house_figure(profile)
    for lg in rows:
        ax.axhline(ypos[lg], color=SHADE, lw=0.7, zorder=0)
    for r in relo:
        if r["league"] in us_leagues:
            ax.scatter([r["year"]], [ypos[r["league"]]], s=16, color=ORANGE, edgecolor=WHITE, linewidth=0.5, zorder=3)
    for r in (r for r in relo if r["country"] == "GBR"):  # the one European case, flagged, on the European row
        ax.scatter([r["year"]], [ypos[eu_row]], s=24, color=BLUE, edgecolor=WHITE, linewidth=0.6, zorder=3, marker="D")
        ax.annotate(
            "Wimbledon to\nMilton Keynes (2nd tier)",
            (r["year"], ypos[eu_row]),
            xytext=(-6, 10),
            textcoords="offset points",
            fontsize=small,
            color=BLUE,
            ha="right",
            va="bottom",
        )
    ax.set_yticks(list(ypos.values()), rows)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(1948, 2027)
    ax.set_xlabel("year of relocation")
    house_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    return fig


def fig3(profile: FigureProfile, res: dict) -> Any:
    """Guardrail index: stacked bars, which structural features each league or country has."""
    small = profile.font_points - 1
    guard = res["guardrails"]
    names = {
        "promotion_relegation": "promotion and relegation",
        "no_territorial_monopoly": "no protected territory",
        "no_closed_membership": "open membership",
        "local_licensing": "licence tied to locality",
        "fan_member_ownership": "member or 50+1 ownership",
        "identity_tied_to_place": "identity bound to the town",
    }
    palette = [BLUE, AQUA, YELLOW, ORANGE, PINK, GREEN]
    order = [g for g in guard if g["kind"] == "US"] + [g for g in guard if g["kind"] == "EU"]
    fig, ax = house_figure(profile)
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for k, col in zip(names, palette, strict=True):
        vals = np.array([g[k] for g in order], dtype=float)
        ax.barh(y, vals, left=left, width=0.72, absolute_width=True, color=col, edgecolor=WHITE, linewidth=0.8, label=names[k])
        left += vals
    for yy, g in zip(y, order, strict=True):
        ax.text(g["index"] + 0.12, yy, f"{g['index']}/6", va="center", fontsize=small, color=INK, fontweight="bold")
    ax.set_yticks(y, [g["entity"] for g in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 6.5)
    ax.set_xlabel("number of structural guardrails against relocation")
    house_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig4(profile: FigureProfile, res: dict) -> Any:
    """The erosion model: relocation surplus under four configurations."""
    small = profile.font_points - 1
    cfgs = res["erosion"]["configs"]
    short = [
        "US major league\n(closed, no veto)",
        "Europe today\n(open + member\nveto)",
        "Europe, veto\nbought out\n(open pyramid)",
        "Europe, closed\nSuper League\n(no veto)",
    ]
    surpluses = [c["surplus"] for c in cfgs]
    fig, ax = house_figure(profile)
    x = np.arange(len(cfgs))
    cap = -0.75  # draw the veto (-inf) as a capped bar
    heights = [s if s is not None else cap for s in surpluses]
    colors = [BLUE if s is None or s <= 0 else ORANGE for s in surpluses]
    ax.bar(x, heights, width=0.62, absolute_width=True, color=colors, edgecolor=WHITE, linewidth=0.6)
    ax.axhline(0, color=MUTED, lw=0.8)
    for xi, (s, h) in enumerate(zip(surpluses, heights, strict=True)):
        if s is None:
            ax.text(xi, cap - 0.06, "member veto\n(no deal)", ha="center", va="top", fontsize=small, color=BLUE)
        else:
            ax.text(
                xi,
                h + (0.04 if h >= 0 else -0.04),
                f"{s:+.2f}",
                ha="center",
                va="bottom" if h >= 0 else "top",
                fontsize=small,
                color=INK,
                fontweight="bold",
            )
    ax.set_xticks(x, short)
    ax.set_ylabel("relocation surplus to the owner\n(units of a closed-league premium)")
    ax.set_ylim(-0.95, 0.85)
    ax.text(1.5, 0.45, "relocation pays", fontsize=small, color=ORANGE, ha="center")
    ax.text(2.0, -0.4, "relocation does\nnot pay", fontsize=small, color=BLUE, ha="center")
    return fig


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    figures: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
        "fig1_relocation_rate": (lambda p: fig1(p, res), 0.62),
        "fig2_timeline": (lambda p: fig2(p, res), 0.5),
        "fig3_guardrails": (lambda p: fig3(p, res), 0.72),
        "fig4_erosion_model": (lambda p: fig4(p, res), 0.62),
    }
    for name, (draw, ratio) in figures.items():
        path = OUT / f"{name}.pdf"
        path.unlink(missing_ok=True)
        export_print(path, draw, height_ratio=ratio)
        print(f"Saved {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
