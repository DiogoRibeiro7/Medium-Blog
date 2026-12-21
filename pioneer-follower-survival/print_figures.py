"""Print versions of the five publication figures, for the book (run fetch.py and analysis.py first).

    python print_figures.py      # writes figures/print/fig*.pdf

Each figure is drawn again from results/results.json, like the Medium PNG in publication_figures/,
117 mm wide (the book's text width) and without the title, subtitle and source line, which the
book's caption carries. Panels that sit side by side on Medium are stacked where their labels need
the width. The drawing uses UltraPlot in the house style of medium-research-lab, the shared figure
module pinned in requirements.txt, so the print figures match the rest of the book. The Medium PNGs
are unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from medium_research.visualisation import (
    HOUSE_PALETTE,
    HOUSE_TEXT,
    HOUSE_TEXT_SECONDARY,
    FigureProfile,
    export_print,
    house_axes,
    house_figure,
)

from figures import LAST_YEAR, SHORT

# figures.py sets Matplotlib's global style for the Medium PNGs when it is imported. The print figures take
# only its row labels, so the defaults come back before the house style is applied.
mpl.rcdefaults()

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "print"
BLUE, ORANGE, AQUA = HOUSE_PALETTE[:3]
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
GRID, BACK, WHITE = "#e6e6e6", "#b8b8b8", "#ffffff"
# Two category names are shortened in the lanes figure, where the headers share a narrow panel.
SHORT_CATEGORY = {"Music streaming subscriptions": "Music streaming", "Subscription video streaming": "Video streaming"}
PERCENT = mticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")


def lanes_panel(ax: Any, E: pd.DataFrame, x0: int, x1: int, small: float) -> None:
    """One horizontal lane per entry, grouped by category in order of the pioneer's entry."""
    order = E[E["role"] == "pioneer"].sort_values("entry_year")["category_id"].tolist()
    y, ticks, labels = 0.0, [], []
    for cat in order:
        g = E[E["category_id"] == cat].copy()
        g["is_pioneer"] = g["role"] == "pioneer"
        g = g.sort_values(["is_pioneer", "entry_year"], ascending=[False, True])
        header = SHORT_CATEGORY.get(g["category"].iloc[0], g["category"].iloc[0])
        ax.text(x0 + 0.5, y + 0.1, header, fontsize=small, fontweight="bold", color=INK, va="center", ha="left")
        y += 1.0
        for _, r in g.iterrows():
            start = int(r["entry_year"])
            end = int(r["exit_year"]) if pd.notna(r["exit_year"]) else int(r["observed_until"])
            ax.plot([start, max(end, start + 0.35)], [y, y], color=BACK, linewidth=1.1, solid_capstyle="butt", zorder=2)
            if pd.notna(r["leader_year"]):
                lead_end = int(r["lost_lead_year"]) if pd.notna(r["lost_lead_year"]) else end
                ax.plot(
                    [int(r["leader_year"]), max(lead_end, int(r["leader_year"]) + 0.6)],
                    [y, y],
                    color=ORANGE,
                    linewidth=2.6,
                    solid_capstyle="butt",
                    zorder=3,
                )
            pioneer = r["role"] == "pioneer"
            ax.plot(start, y, "o", markersize=3.2 if pioneer else 2.2, color=AQUA if pioneer else INK, zorder=4)
            if pd.notna(r["exit_year"]):
                ax.plot(int(r["exit_year"]), y, marker="x", markersize=3.2, markeredgewidth=0.9, color=INK, zorder=5)
            elif end >= LAST_YEAR - 1:
                ax.plot(end + 0.3, y, marker=">", markersize=2.4, color=BACK, zorder=2)
            ticks.append(y)
            labels.append(SHORT.get(r["entry_id"], r["firm"]))
            y += 1.0
        y += 0.35
    ax.set_ylim(y - 0.2, -0.7)
    ax.set_yticks(ticks, labels, fontsize=small - 0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(x0, x1)
    house_axes(ax, "x")


def fig1_lanes(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    E = pd.DataFrame(res["entrants"])
    fig, (left, right) = house_figure(profile, 1, 2, wratios=(1, 1))
    lanes_panel(left, E[E["domain"] == "classic"], 1945, 2028, small)
    lanes_panel(right, E[E["domain"] == "tech"], 1993, 2028, small)
    left.set_xticks([1950, 1970, 1990, 2010], ["1950", "1970", "1990", "2010"])
    right.set_xticks([1995, 2005, 2015, 2025], ["1995", "2005", "2015", "2025"])
    left.set_title("Classic categories (first seller before 1990)", loc="left", fontsize=profile.font_points)
    right.set_title("Tech categories", loc="left", fontsize=profile.font_points)
    handles = [
        Line2D([], [], color=AQUA, marker="o", linestyle="", markersize=3.2, label="pioneer enters"),
        Line2D([], [], color=INK, marker="o", linestyle="", markersize=2.2, label="follower enters"),
        Line2D([], [], color=INK, marker="x", linestyle="", markersize=3.2, markeredgewidth=0.9, label="left the category"),
        Line2D([], [], color=BACK, linewidth=1.1, label="selling, not leading"),
        Line2D([], [], color=ORANGE, linewidth=2.6, label="leading the category"),
    ]
    fig.legend(handles=handles, loc="t", ncols=3, order="F", frameon=False, fontsize=small)
    return fig


def fig2_pioneers(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    km = pd.DataFrame(res["pioneer_km"])
    P = pd.DataFrame(res["pioneers"])
    fig, (ax, bars) = house_figure(profile, 2, 1, hratios=(1, 1.35))
    t = np.concatenate([[0], km["time"].to_numpy()])
    s = np.concatenate([[1], km["survival"].to_numpy()])
    lo = np.concatenate([[1], km["lower"].to_numpy(dtype=float)])
    hi = np.concatenate([[1], km["upper"].to_numpy(dtype=float)])
    lo, hi = np.where(np.isnan(lo), s, lo), np.where(np.isnan(hi), s, hi)
    tmax = float(P["tenure"].max())
    t = np.append(t, tmax)
    s, lo, hi = np.append(s, s[-1]), np.append(lo, lo[-1]), np.append(hi, hi[-1])
    ax.fill_between(t, lo, hi, step="post", color=AQUA, alpha=0.18, linewidth=0)
    ax.plot(t, s, drawstyle="steps-post", color=AQUA, linewidth=1.4, label="pioneers still leading, with 95% band")
    for _, r in P[~P["lost"]].iterrows():
        sv = s[np.searchsorted(t, r["tenure"], side="right") - 1]
        ax.plot(r["tenure"], sv, marker="|", markersize=6, markeredgewidth=1.1, color=INK)
    ax.plot([], [], marker="|", linestyle="", markersize=6, markeredgewidth=1.1, color=INK, label="still leading when last observed")
    med = km[km["survival"] <= 0.5]["time"].iloc[0]
    ax.plot([0, med], [0.5, 0.5], color=INK, linewidth=0.6, linestyle=":")
    ax.plot([med, med], [0, 0.5], color=INK, linewidth=0.6, linestyle=":")
    ax.text(med + 1.2, 0.52, f"median {med:.0f} years", fontsize=small, color=INK)
    ax.set_xlim(0, tmax + 2)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("years since the pioneer's entry")
    ax.set_ylabel("pioneers still leading")
    ax.set_title(f"{int(P['lost'].sum())} of {len(P)} pioneers lost the lead (Kaplan-Meier)", loc="left", fontsize=profile.font_points)
    ax.legend(loc="upper right", ncols=1, frameon=False, fontsize=small)

    P = P.sort_values("tenure")
    yy = np.arange(len(P))
    for y, (_, r) in zip(yy, P.iterrows(), strict=True):
        col = ORANGE if r["lost"] else BLUE
        bars.barh(y, max(r["tenure"], 0.4), color=col, width=0.62, absolute_width=True)
        if not r["lost"]:
            bars.plot(r["tenure"] + 0.9, y, marker=">", color=BLUE, markersize=2.8)
    bars.set_yticks(yy, [f"{r['category']} ({r['entry_year']})" for _, r in P.iterrows()], fontsize=small)
    bars.tick_params(axis="y", length=0)
    bars.set_ylim(-0.7, len(P) - 0.3)
    bars.set_xlim(0, tmax + 2)
    house_axes(bars, "x")
    bars.set_xlabel("years the pioneer led")
    bars.set_title("Tenure of each pioneer", loc="left", fontsize=profile.font_points)
    bars.text(tmax * 0.45, 2.0, "lost the lead", color=ORANGE, fontsize=small, fontweight="bold")
    bars.text(tmax * 0.45, 0.6, "still leading (censored)", color=BLUE, fontsize=small, fontweight="bold")
    return fig


def cif_panel(ax: Any, curves: dict, names: dict[str, str], colors: dict[str, str], small: float, horizon: float = 25) -> None:
    labels = []
    for key in ("1", "0"):
        c = pd.DataFrame(curves[key])
        c = c[c["time"] <= horizon]
        t = np.concatenate([[0], c["time"].to_numpy(), [horizon]])
        f1 = np.concatenate([[0], c["cif_1"].to_numpy(), [c["cif_1"].iloc[-1]]])
        f2 = np.concatenate([[0], c["cif_2"].to_numpy(), [c["cif_2"].iloc[-1]]])
        ax.plot(t, f1, drawstyle="steps-post", color=colors[key], linewidth=1.4)
        ax.plot(t, f2, drawstyle="steps-post", color=colors[key], linewidth=1.0, linestyle="--")
        labels.append([f1[-1], f"{names[key]}: led", colors[key], "bold"])
        labels.append([f2[-1], f"{names[key]}: left", colors[key], "normal"])
    labels.sort(key=lambda r: r[0])
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 0.06)
    for y, text, col, weight in labels:
        ax.text(horizon + 0.5, y, text, color=col, fontsize=small, va="center", fontweight=weight)
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_ylabel("cumulative incidence")


def fig3_followers(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    fig, (top, bottom) = house_figure(profile, 2, 1, sharex=True)
    cif_panel(top, res["money_curves"], {"1": "richer", "0": "not richer"}, {"1": ORANGE, "0": BLUE}, small)
    top.set_title("By money: richer than the leader at entry", loc="left", fontsize=profile.font_points)
    cif_panel(bottom, res["assets_curves"], {"1": "with assets", "0": "without"}, {"1": ORANGE, "0": BLUE}, small)
    bottom.set_title("By assets: a channel, default or catalogue", loc="left", fontsize=profile.font_points)
    bottom.set_xlabel("years since the follower's entry")
    handles = [
        Line2D([], [], color=MUTED, linewidth=1.4, label="took the lead"),
        Line2D([], [], color=MUTED, linewidth=1.0, linestyle="--", label="left without leading"),
    ]
    fig.legend(handles=handles, loc="b", ncols=2, frameon=False, fontsize=small)
    return fig


def stacked(ax: Any, rows: list[tuple[str, int, int, int]], small: float) -> None:
    yy = np.arange(len(rows))[::-1]
    for y, (_label, led, racing, left) in zip(yy, rows, strict=True):
        n = led + racing + left
        x = 0.0
        for val, col in ((led, ORANGE), (racing, BACK), (left, BLUE)):
            if val:
                ax.barh(y, val / n, left=x, color=col, width=0.62, absolute_width=True, edgecolor=WHITE, linewidth=0.8)
                ax.text(
                    x + val / n / 2, y, f"{val}", ha="center", va="center", fontsize=small, color=INK if col == BACK else WHITE, fontweight="bold"
                )
            x += val / n
        ax.text(1.02, y, f"n = {n}", va="center", fontsize=small, color=MUTED)
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=small)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.set_major_formatter(PERCENT)
    house_axes(ax, "x")


def fig4_cells(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    cells = {(c["money"], c["assets"]): c for c in res["cells"]}
    rows_a = []
    for m, a, label in (
        (1, 1, "Richer, with assets"),
        (1, 0, "Richer, no assets"),
        (0, 1, "Not richer, with assets"),
        (0, 0, "Not richer, no assets"),
    ):
        c = cells[(m, a)]
        rows_a.append((label, c["led"], c["racing"], c["left"]))
    F = pd.DataFrame(res["followers"])
    F = F[F["money"].notna()]
    rows_b = []
    for ap, m, label in (
        (True, 1, "Against the pioneer, richer"),
        (True, 0, "Against the pioneer, not richer"),
        (False, 1, "Against a later leader, richer"),
        (False, 0, "Against a later leader, not richer"),
    ):
        g = F[(F["against_pioneer"] == ap) & (F["money"] == m)]
        rows_b.append((label, int((g["cause"] == 1).sum()), int((g["cause"] == 0).sum()), int((g["cause"] == 2).sum())))
    fig, (top, bottom) = house_figure(profile, 2, 1, sharex=True)
    stacked(top, rows_a, small)
    top.set_title("Money and assets at entry", loc="left", fontsize=profile.font_points)
    stacked(bottom, rows_b, small)
    bottom.set_title("Money, by the leader they entered against", loc="left", fontsize=profile.font_points)
    bottom.set_xlabel("share of followers in the group (counts in the bars)")
    handles = [
        Rectangle((0, 0), 1, 1, color=ORANGE, label="took the lead"),
        Rectangle((0, 0), 1, 1, color=BACK, label="still in the race"),
        Rectangle((0, 0), 1, 1, color=BLUE, label="left without leading"),
    ]
    fig.legend(handles=handles, loc="t", ncols=3, frameon=False, fontsize=small)
    return fig


def fig5_displacements(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    D = pd.DataFrame(res["displacements"]).sort_values("pioneer_entry", ascending=False).reset_index(drop=True)
    fig, ax = house_figure(profile)
    for y, r in D.iterrows():
        m = r["money"]
        col = MUTED if pd.isna(m) else (ORANGE if int(m) == 1 else BLUE)
        e, lead = r["entry_year"] - r["pioneer_entry"], r["leader_year"] - r["pioneer_entry"]
        ax.plot([0, lead], [y, y], color=GRID, linewidth=1.2, zorder=1)
        ax.plot(e, y, "o", markersize=4, markerfacecolor=WHITE, markeredgecolor=col, markeredgewidth=1.1, zorder=3)
        ax.plot(lead, y, "o", markersize=4, color=col, zorder=4)
        ax.text(lead + 1.2, y, f"{r['displacer'].split(' (')[0]}", va="center", fontsize=small, color=col)
    ax.axvline(13, color=INK, linewidth=0.6, linestyle=":")
    ax.text(
        23,
        2.5,
        "dotted line: Golder and Tellis, early\nleaders entered 13 years after the\npioneer, on average",
        fontsize=small,
        color=INK,
        va="center",
    )
    ax.set_yticks(range(len(D)), [f"{r['category']} ({r['pioneer_entry']})" for _, r in D.iterrows()], fontsize=small)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(D) - 0.4)
    ax.set_xlim(-0.8, 80)
    ax.set_xticks(range(0, 71, 10), [str(v) for v in range(0, 71, 10)])
    house_axes(ax, "x")
    ax.set_xlabel("years after the pioneer's entry")
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", markersize=4, markerfacecolor=WHITE, markeredgecolor=INK, markeredgewidth=1.1, label="displacer enters"
        ),
        Line2D([], [], marker="o", linestyle="", markersize=4, color=INK, label="displacer leads"),
        Line2D([], [], marker="s", linestyle="", markersize=4, color=ORANGE, label="richer than the leader it entered against"),
        Line2D([], [], marker="s", linestyle="", markersize=4, color=BLUE, label="not richer"),
        Line2D([], [], marker="s", linestyle="", markersize=4, color=MUTED, label="no comparison (pioneer gone or no figures)"),
    ]
    fig.legend(handles=handles, loc="b", ncols=1, frameon=False, fontsize=small)
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((HERE / "results" / "results.json").read_text())
    figures: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
        "fig1_market_lanes": (lambda p: fig1_lanes(p, res), 1.28),
        "fig2_pioneer_tenure": (lambda p: fig2_pioneers(p, res), 1.15),
        "fig3_follower_cumulative_incidence": (lambda p: fig3_followers(p, res), 0.95),
        "fig4_money_assets_outcomes": (lambda p: fig4_cells(p, res), 0.72),
        "fig5_displacements": (lambda p: fig5_displacements(p, res), 0.95),
    }
    for name, (draw, ratio) in figures.items():
        path = OUT / f"{name}.pdf"
        path.unlink(missing_ok=True)
        export_print(path, draw, height_ratio=ratio)
        print(f"Saved {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
