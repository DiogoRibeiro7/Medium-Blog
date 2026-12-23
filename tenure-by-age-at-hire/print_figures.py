"""Print versions of the article's five figures, for the book, from ``data/`` and ``results/``.

    python print_figures.py      # writes figures/print/fig*.pdf (run tenure_numbers.py first)

Each figure is drawn again from the same data and results as the Medium PNG in ``figures/``, 117 mm
wide (the book's text width) and without the title and source line, which the book's caption
carries. The drawing uses UltraPlot in the house style of medium-research-lab, the shared figure
module pinned in requirements.txt, so the print figures match the rest of the book. The Medium
PNGs are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.lines import Line2D
from medium_research.visualisation import (
    HOUSE_PALETTE,
    HOUSE_TEXT,
    HOUSE_TEXT_SECONDARY,
    FigureProfile,
    export_print,
    house_axes,
    house_figure,
)

from tenure_core import RESULTS, interval_hazards, knots_from_F, nlsy79_rows, pick, read_csv, rmst, survival_at

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "print"

BLUE, ORANGE, AQUA = HOUSE_PALETTE[:3]
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
SHADE, WHITE, GREY = "#eeeeee", "#ffffff", "#9a9a9a"
# categorical slots in fixed order, one per age-at-start group, always with direct labels
AGE = dict(zip(["18-24", "25-34", "35-44", "45-54", "55-58"], HOUSE_PALETTE[:5], strict=True))
BANDS = ["18-24", "25-34", "35-44", "45-54", "55-58"]

rows = nlsy79_rows()
HIRE = {g: pick(rows, "2019-08-22", g) for g in ["18-24", "25-34", "35-44", "45-52"]}
WORKER = {g: pick(rows, "2025-08-26", g) for g in BANDS}
M = np.load(RESULTS / "model.npz")


def curve(ax: Any, r: dict, color: str, label: str, small: float, dy: float = 0, leader: bool = False) -> None:
    t, S = knots_from_F(r["F"])
    x = np.linspace(0, t[-1], 400)
    ax.plot(x, 100 * survival_at(x, t, S), color=color, lw=1.4)
    ax.plot(t, 100 * S, "o", color=color, ms=3, mec=WHITE, mew=0.5)
    if leader:  # crowded end point: label placed above, with a thin leader line
        ax.annotate(
            label,
            (t[-1], 100 * S[-1]),
            xytext=(t[-1] + 1.2, 100 * S[-1] + 13),
            textcoords="data",
            color=MUTED,
            fontsize=small,
            va="center",
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 2, "shrinkB": 3},
        )
    else:
        ax.annotate(label, (t[-1], 100 * S[-1]), xytext=(4, dy), textcoords="offset points", color=MUTED, fontsize=small, va="center")


def fig1_two_estimands(profile: FigureProfile) -> Any:
    small = profile.font_points - 1
    fig, (ax, right) = house_figure(profile, 1, 2, wratios=(1.15, 1))
    releases = ["2017-08-24", "2019-08-22", "2021-08-31", "2023-08-22", "2025-08-26"]
    years = [2017, 2019, 2021, 2023, 2025]
    older = {"2017-08-24": "45-50", "2019-08-22": "45-52", "2021-08-31": "45-54", "2023-08-22": "45-56", "2025-08-26": "45-54"}
    ax.axvspan(2019.15, 2020.85, color=SHADE, lw=0)
    ax.text(2020, 9, "wording changes\nfrom 'jobs' to\n'the average\nworker'", ha="center", va="center", fontsize=small - 0.5, color=MUTED)
    for g in ["18-24", "25-34", "35-44", "45+"]:
        vals = [100 * pick(rows, rel, older[rel] if g == "45+" else g)["F"][0] for rel in releases]
        col = AGE["45-54" if g == "45+" else g]
        ax.plot(years, vals, "-o", color=col, lw=1.4, ms=3.5, mec=WHITE, mew=0.5)
        ax.annotate(g, (2025, vals[-1]), xytext=(4, 0), textcoords="offset points", fontsize=small, color=MUTED, va="center")
    ax.set_xticks(years, [str(y) for y in years])
    ax.set_xlim(2016.4, 2026.6)
    ax.set_ylim(0, 78)
    ax.set_ylabel("jobs that ended within a year (%)")
    ax.set_xlabel("BLS release (same cohort, same jobs)")
    ax.set_title("First-year exit share, by release", fontsize=profile.font_points, loc="left")

    pooled_pub = [HIRE[g]["F"][0] for g in ["18-24", "25-34", "35-44", "45-52"]] + [np.nan]
    person_pub = [WORKER[g]["F"][0] for g in BANDS]
    zero_person = M["zero_person"]
    y = np.arange(len(BANDS))[::-1]
    for i, _ in enumerate(BANDS):
        p0 = 100 * (pooled_pub[i] if not np.isnan(pooled_pub[i]) else M["zero_pooled"][i])
        right.plot([100 * zero_person[i], p0], [y[i], y[i]], color=SHADE, lw=2.2, zorder=1)
        right.plot(p0, y[i], "o", ms=4.5, color=MUTED if not np.isnan(pooled_pub[i]) else "none", mec=MUTED, mew=0.9, zorder=3)
        right.plot(100 * person_pub[i], y[i], "s", ms=6, color="none", mec=INK, mew=0.9, zorder=4)
        right.plot(100 * zero_person[i], y[i], "D", ms=3, color=INK, zorder=5)
    right.set_yticks(y, BANDS)
    right.set_xlim(10, 78)
    right.set_xlabel("jobs that ended within a year (%)")
    right.set_title("Averaging per worker", fontsize=profile.font_points, loc="left")
    house_axes(right, "x")
    handles = [
        Line2D([], [], marker="o", ls="", color=MUTED, ms=4, label="pooled over jobs, published 2019"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=MUTED, ms=4, label="pooled over jobs, model (55-58)"),
        Line2D([], [], marker="s", ls="", mfc="none", mec=INK, ms=5, label="average worker, published 2025"),
        Line2D([], [], marker="D", ls="", color=INK, ms=3, label="average worker, identical workers"),
    ]
    fig.legend(handles=handles, loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig2_survival_from_hire(profile: FigureProfile) -> Any:
    small = profile.font_points - 1
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    label_dy = {("hire", "25-34"): 6, ("hire", "18-24"): 0, ("worker", "45-54"): 5}
    panels = [(axes[0], HIRE, "Hire-weighted (2019 release)", "hire"), (axes[1], WORKER, "Worker-averaged (2025 release)", "worker")]
    for ax, table, title, kind in panels:
        for g, r in table.items():
            key = "45-54" if g == "45-52" else g
            curve(ax, r, AGE[key], g, small, label_dy.get((kind, g), 0), leader=(kind == "worker" and g == "55-58"))
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        ax.set_xlim(0, 19)
        ax.set_ylim(0, 102)
        ax.set_xticks([0, 1, 2, 5, 10, 15], ["0", "1", "2", "5", "10", "15"])
        ax.set_xlabel("years since the start of the job")
    axes[0].set_ylabel("jobs still in progress (%)")
    return fig


def fig3_restricted_mean(profile: FigureProfile) -> Any:
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    hs = np.linspace(0.05, 15, 300)
    dy = {"35-44": -6, "25-34": 0, "18-24": 0}
    for g in ["18-24", "25-34", "35-44"]:
        t, S = knots_from_F(WORKER[g]["F"])
        ax.plot(hs, [rmst(H, t, S) for H in hs], color=AGE[g], lw=1.4)
        ax.annotate(g, (15, rmst(15, t, S)), xytext=(4, dy[g]), textcoords="offset points", fontsize=small, color=MUTED, va="center")
    for g, up in [("45-54", 6), ("55-58", 0)]:
        t, S = knots_from_F(WORKER[g]["F"])
        obs = hs[hs <= t[-1]]
        ax.plot(obs, [rmst(H, t, S) for H in obs], color=AGE[g], lw=1.6)
        beyond = hs[hs >= t[-1]]
        worst = np.full(beyond.size, rmst(t[-1], t, S))
        carry = [rmst(H, t, S, tail_hazard=interval_hazards(t, S)[-1]) for H in beyond]
        ax.plot(beyond, worst, color=AGE[g], lw=1.1, ls=":")
        ax.plot(beyond, carry, color=AGE[g], lw=1.2, ls="--")
        ax.plot(t[-1], rmst(t[-1], t, S), "o", color=AGE[g], ms=3.5, mec=WHITE, mew=0.5)
        ax.annotate(
            f"{g}, exit rate continues", (15, carry[-1]), xytext=(4, up), textcoords="offset points", fontsize=small, color=MUTED, va="center"
        )
        ax.annotate(f"{g}, worst case", (15, worst[-1]), xytext=(4, 0), textcoords="offset points", fontsize=small, color=MUTED, va="center")
    ax.set_xlim(0, 21.5)
    ax.set_ylim(0, 6.6)
    ax.set_xticks([0, 1, 2, 5, 10, 15], ["0", "1", "2", "5", "10", "15"])
    ax.set_xlabel("horizon H (years after the hire)")
    ax.set_ylabel("expected years with the employer within H")
    handles = [
        Line2D([], [], color=MUTED, lw=1.4, label="published cells, constant hazard between them"),
        Line2D([], [], color=MUTED, lw=1.2, ls="--", label="after the data stop: last exit rate continues"),
        Line2D([], [], color=MUTED, lw=1.1, ls=":", label="after the data stop: every remaining hire leaves"),
    ]
    ax.legend(handles=handles, loc="upper left", ncols=1, frameon=False, fontsize=small)
    return fig


def fig4_hires_per_seat(profile: FigureProfile) -> Any:
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    grid = M["seat_grid"]
    seat_dy = {"35-44": 5, "55-58": -3, "45-54": -5}
    for g in BANDS:
        c = M[f"seats_{g}"]
        ax.plot(np.concatenate([[0], grid]), np.concatenate([[1], c]), color=AGE[g], lw=1.4)
        ax.annotate(g, (grid[-1], c[-1]), xytext=(4, seat_dy.get(g, 0)), textcoords="offset points", fontsize=small, color=MUTED, va="center")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 9.8)
    ax.set_xticks([0, 1, 2, 5, 10], ["0", "1", "2", "5", "10"])
    ax.set_xlabel("years the position must stay filled")
    ax.set_ylabel("expected number of hires")
    return fig


def fig5_stock_vs_flow(profile: FigureProfile) -> Any:
    small = profile.font_points - 1
    cps = {r["age_group"]: float(r["jan2026"]) for r in read_csv("cps_median_tenure.csv")}
    age_labels = ["20-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    x = np.arange(len(age_labels))
    fig, ax = house_figure(profile)
    ax.plot(
        x,
        [cps[a] for a in age_labels],
        "-o",
        color=BLUE,
        lw=1.4,
        ms=4,
        mec=WHITE,
        mew=0.5,
        label="stock: median tenure of current jobs, CPS January 2026",
    )
    ax.plot(x, M["stock"], "-s", color=ORANGE, lw=1.3, ms=3.5, mec=WHITE, mew=0.5, label="stock: same statistic in the career model")
    ax.plot(x, M["stock_flat"], "--", color=GREY, lw=1.2, marker="^", ms=3.5, label="stock: career model, 25-34 hiring curve at every age")
    flow_x = np.array([0, 1, 2, 3, 4])  # age at start 18-24 ... 55-58 plotted under the nearest current-age group
    ax.plot(flow_x, M["flow"], "-D", color=AQUA, lw=1.3, ms=3.5, mec=WHITE, mew=0.5, label="flow: median stay of a new hire, by age at hire")
    ax.set_xticks(x, age_labels)
    ax.set_xlabel("current age (stock lines) or age at hire (flow line)")
    ax.set_ylabel("years")
    ax.set_ylim(0, 11)
    ax.legend(loc="upper left", ncols=1, frameon=False, fontsize=small)
    return fig


FIGURES: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
    "fig1_two_estimands": (fig1_two_estimands, 0.62),
    "fig2_survival_from_hire": (fig2_survival_from_hire, 0.5),
    "fig3_restricted_mean": (fig3_restricted_mean, 0.6),
    "fig4_hires_per_seat": (fig4_hires_per_seat, 0.55),
    "fig5_stock_vs_flow": (fig5_stock_vs_flow, 0.58),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (draw, ratio) in FIGURES.items():
        path = OUT / f"{name}.pdf"
        path.unlink(missing_ok=True)
        export_print(path, draw, height_ratio=ratio)
        print(f"Saved {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
