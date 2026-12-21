"""Print versions of the article's five figures, for the book, from ``data/`` and ``results/``.

    python print_figures.py      # writes figures/print/fig*.pdf

Each figure is drawn again from the same data and results as the Medium PNG in ``figures/``, 117 mm
wide (the book's text width) and without the title and source note, which the book's caption
carries. The drawing uses UltraPlot in the house style of medium-research-lab, the shared figure
module pinned in requirements.txt, so the print figures match the rest of the book. The Medium
PNGs are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from medium_research.visualisation import (
    HOUSE_PALETTE,
    HOUSE_SEQUENTIAL,
    HOUSE_TEXT,
    HOUSE_TEXT_SECONDARY,
    FigureProfile,
    export_print,
    house_axes,
    house_figure,
)

from cure import fit, fit_lognormal, km, not_recovered
from episodes import panel
from recovery_models import DEPTH_LABELS, prep, with_bands

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "figures" / "print"

BLUE, ORANGE, AQUA, YELLOW = HOUSE_PALETTE[:4]
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
SHADE, WHITE = "#eeeeee", "#ffffff"
RAMP = HOUSE_SEQUENTIAL  # ordinal: shallow -> deep
STAGE_COLORS = {"pre-accession": BLUE, "customs union": ORANGE, "single market": AQUA, "euro": YELLOW}
BAND_NAMES = {"<0.30": "under 0.30", "0.30-0.50": "0.30 to 0.50", "0.50-0.80": "0.50 to 0.80", ">0.80": "over 0.80"}


def pct(ax: Any, axis: str = "y") -> None:
    fmt = mticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def km_curve(t: np.ndarray, e: np.ndarray, grid: np.ndarray, min_at_risk: int = 10) -> np.ndarray:
    s = km(t, e, grid)
    at_risk = np.array([(t >= g).sum() for g in grid])
    return np.where(at_risk >= min_at_risk, s, np.nan)


def fig1_four_busts(profile: FigureProfile) -> Any:
    gva = panel("gva_a64_volume")
    ep = pd.read_csv(RES / "episodes_all.csv")
    ep = ep[(ep.measure == "gva") & (ep.version == "absolute")]
    cases = [
        ("DE", "C29", 2007, "Germany, motor vehicles"),
        ("PT", "C13-C15", 1997, "Portugal, textiles, clothing, leather"),
        ("ES", "F", 2007, "Spain, construction"),
        ("FI", "C26", 2008, "Finland, computers and electronics"),
    ]
    small = profile.font_points - 1
    fig, axes = house_figure(profile, 2, 2, sharey=True)
    for ax, (geo, ind, pk, title) in zip(axes, cases, strict=True):
        x = gva[(geo, ind)].dropna()
        e = ep[(ep.geo == geo) & (ep.industry == ind) & (ep.peak_year == pk)].iloc[0]
        idx = 100 * x / x.loc[pk]
        ax.axhline(100, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.plot(idx.index, idx.values, color=BLUE, lw=1.4, zorder=3)
        tr = int(e.trough_year)
        ax.plot([pk], [100], "o", ms=4.5, color=BLUE, mec=WHITE, mew=0.8, zorder=4)
        ax.plot([tr], [idx.loc[tr]], "o", ms=4.5, color=INK, mec=WHITE, mew=0.8, zorder=4)
        ax.annotate(
            f"peak {pk}", (pk, 100), xytext=(0, 6), textcoords="offset points", ha="left" if pk < 2000 else "center", fontsize=small, color=MUTED
        )
        ax.annotate(
            f"trough {tr}\n{100 * (1 - np.exp(-e.depth)):.0f}% below peak",
            (tr, idx.loc[tr]),
            xytext=(4, -18),
            textcoords="offset points",
            ha="left",
            fontsize=small,
            color=MUTED,
        )
        if e.full_recovered:
            back = tr + int(e.t_full)
            ax.plot([back], [idx.loc[back]], "o", ms=4.5, color=AQUA, mec=WHITE, mew=0.8, zorder=4)
            ax.annotate(
                f"back above peak {back}",
                (back, idx.loc[back]),
                xytext=(back + 2, 75),
                textcoords="data",
                ha="left",
                fontsize=small,
                color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
            )
        else:
            last = int(idx.index.max())
            ax.annotate(
                f"{last}: still {100 - idx.loc[last]:.0f}% below",
                (last, idx.loc[last]),
                xytext=(-3, 9),
                textcoords="offset points",
                ha="right",
                fontsize=small,
                color=MUTED,
            )
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        ax.set_xlim(1994, 2026)
        ax.set_ylim(0, 165)
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_ylabel("value added (peak = 100)")
    return fig


def fig2_still_below_by_depth(profile: FigureProfile) -> Any:
    a = prep(pd.read_csv(RES / "episodes_all.csv"))
    grid = np.arange(0, 25.01, 0.05)
    small = profile.font_points - 1
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    for ax, (m, title) in zip(axes, [("gva", "Value added, relative"), ("emp", "Employment, relative")], strict=True):
        d, _ = with_bands(a[(a.measure == m) & (a.version == "relative")])
        for lab, col in zip(DEPTH_LABELS, RAMP, strict=True):
            s = d[d.band == lab]
            y = km_curve(s.t_full.to_numpy(float), s.full_recovered.to_numpy(), grid)
            ax.plot(grid, y, drawstyle="steps-post", color=col, lw=1.4, label=BAND_NAMES[lab])
            ok = np.flatnonzero(~np.isnan(y))
            ax.annotate(f"n={len(s)}", (grid[ok[-1]], y[ok[-1]]), xytext=(3, 0), textcoords="offset points", va="center", fontsize=small, color=MUTED)
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        ax.set_xlabel("years since the trough")
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 1.02)
        ax.axvline(10, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        pct(ax)
    axes[0].set_ylabel("still below the pre-bust peak")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="depth of the bust (log points)", loc="b", ncols=4, frameon=False, fontsize=small)
    return fig


def fig3_same_fit_different_futures(profile: FigureProfile) -> Any:
    a = prep(pd.read_csv(RES / "episodes_all.csv"))
    grid = np.arange(0.5, 40.01, 0.25)
    small = profile.font_points - 1
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    for ax, (v, title) in zip(axes, [("absolute", "Own level"), ("relative", "Relative")], strict=True):
        d, bands = with_bands(a[(a.measure == "gva") & (a.version == v)])
        c = fit(d, "t_full", "full_recovered", bands + ["tradable", "euro"], bands + ["tradable"])
        ln = fit_lognormal(d, "t_full", "full_recovered", bands + ["tradable", "euro"])
        s = d[d.band == ">0.80"]
        obs = km_curve(s.t_full.to_numpy(float), s.full_recovered.to_numpy(), grid)
        last_obs = grid[np.flatnonzero(~np.isnan(obs))[-1]]
        ax.axvspan(last_obs, 40, color=SHADE, zorder=0, lw=0)
        ax.text(last_obs + 0.6, 0.97, "beyond the data:\nfewer than 10 busts\nstill observed", va="top", fontsize=small, color=MUTED)
        cure_c = np.array([not_recovered(c, s, t).mean() for t in grid])
        logn_c = np.array([not_recovered(ln, s, t).mean() for t in grid])
        ax.plot(grid, obs, drawstyle="steps-post", color=INK, lw=1.4, label="observed (Kaplan-Meier)", zorder=4)
        ax.plot(grid, cure_c, color=BLUE, lw=1.4, label="cure model: some never come back", zorder=3)
        ax.plot(grid, logn_c, color=ORANGE, lw=1.4, ls=(0, (5, 2)), label="lognormal: all come back, eventually", zorder=3)
        for y_ in (cure_c[-1], logn_c[-1]):
            ax.annotate(f"{y_:.0%}", (40, y_), xytext=(3, 0), textcoords="offset points", va="center", fontsize=small, color=INK, fontweight="bold")
        ax.set_title(f"{title} (n={len(s)})", fontsize=profile.font_points, loc="left")
        ax.set_xlabel("years since the trough")
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 1.02)
        pct(ax)
    axes[0].set_ylabel("still below the pre-bust peak")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig4_tradable_gap(profile: FigureProfile) -> Any:
    g = pd.read_csv(RES / "km_tradable_gap.csv")
    g["measure"] = g["sample"].str.split().str[1]
    g["version"] = g["sample"].str.split().str[2]
    small = profile.font_points - 1
    rows = [("single market", "absolute"), ("single market", "relative"), ("euro", "absolute"), ("euro", "relative")]
    fig, axes = house_figure(profile, 1, 2, sharex=True, sharey=True)
    for ax, (m, title) in zip(axes, [("emp", "Employment"), ("gva", "Value added")], strict=True):
        for i, (st, v) in enumerate(rows):
            r = g[(g.measure == m) & (g.version == v) & (g.stage == st)].iloc[0]
            y = len(rows) - 1 - i
            col = BLUE if v == "absolute" else ORANGE
            label = ("own level" if v == "absolute" else "relative to the same industry elsewhere") if st == "single market" else None
            ax.plot([r.gap_10_lo, r.gap_10_hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
            ax.plot([r.gap_10], [y], "o", ms=5, color=col, mec=WHITE, mew=0.8, label=label)
            ax.annotate(f"{r.gap_10:+.0%}", (r.gap_10_hi, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=small, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        house_axes(ax, "x")
        ax.set_xlim(-0.35, 0.6)
        ax.set_xlabel("tradable minus non-tradable")
        pct(ax, "x")
    axes[0].set_yticks(range(len(rows)), [f"{st}, {'own level' if v == 'absolute' else 'relative'}" for st, v in reversed(rows)])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="b", ncols=2, frameon=False, fontsize=small)
    return fig


def fig5_busts_by_stage(profile: FigureProfile) -> Any:
    L = prep(pd.read_csv(RES / "long_episodes.csv"))
    L = L[L.stage != "outside"]
    rows = [
        ("emp", "absolute", "Employment, own level"),
        ("emp", "relative", "Employment, relative"),
        ("gva", "absolute", "Value added, own level"),
        ("gva", "relative", "Value added, relative"),
    ]
    rng = np.random.default_rng(3)
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    for i, (m, v, _) in enumerate(rows):
        d = L[(L.measure == m) & (L.version == v)]
        y0 = len(rows) - 1 - i
        for st, col in STAGE_COLORS.items():
            s = d[d.stage == st]
            ax.scatter(
                s.trough_year + rng.uniform(-0.3, 0.3, len(s)),
                y0 + rng.uniform(-0.28, 0.28, len(s)),
                s=10,
                color=col,
                edgecolor=WHITE,
                linewidth=0.5,
                zorder=3,
                label=st if i == 0 else None,
            )
        before = int((d.stage.isin(["pre-accession", "customs union"])).sum())
        ax.annotate(f"{before} of {len(d)} before the single market", (1958.6, y0 + 0.34), fontsize=small, color=MUTED, va="bottom", zorder=5)
    for yr, txt, ytxt in ((1968, "customs union\ncomplete", -0.78), (1993, "single\nmarket", -0.78), (1999, "euro", len(rows) - 0.45)):
        ax.axvline(yr, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.text(yr + 0.4, ytxt, txt, fontsize=small, color=MUTED, va="bottom" if ytxt < 0 else "top")
    ax.set_yticks(range(len(rows)), [r[2] for r in reversed(rows)])
    ax.set_ylim(-0.8, len(rows) - 0.35)
    ax.set_xlim(1958, 2026)
    ax.set_xlabel("year of the trough")
    house_axes(ax, "x")
    ax.legend(title="stage of the country at the trough", loc="t", ncols=4, frameon=False, fontsize=small)
    return fig


FIGURES: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
    "fig1_four_busts": (fig1_four_busts, 0.78),
    "fig2_still_below_by_depth": (fig2_still_below_by_depth, 0.52),
    "fig3_same_fit_different_futures": (fig3_same_fit_different_futures, 0.55),
    "fig4_tradable_gap": (fig4_tradable_gap, 0.45),
    "fig5_busts_by_stage": (fig5_busts_by_stage, 0.55),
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
