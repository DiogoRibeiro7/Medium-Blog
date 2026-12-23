"""Print versions of the article's seven figures, for the book, from ``results/``.

    python print_figures.py      # writes figures/print/fig*.pdf

Each figure is drawn again from the same results as the Medium PNG in ``figures/``, 117 mm wide
(the book's text width) and without the title, subtitle and credit, which the book's caption
carries. The drawing uses UltraPlot in the house style of medium-research-lab, the shared figure
module pinned in requirements.txt, so the print figures match the rest of the book. The Medium
PNGs are unchanged.
"""

from __future__ import annotations

import textwrap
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

from models import fit, kaplan_meier, km_at
from no_cure_audit import LATENCIES, SIZES
from simulate import Q95, latency_tail, simulate_dataset

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "figures" / "print"

BLUE, ORANGE, AQUA = HOUSE_PALETTE[:3]
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
SHADE, WHITE = "#eeeeee", "#ffffff"
RAMP3 = (HOUSE_SEQUENTIAL[0], HOUSE_SEQUENTIAL[2], HOUSE_SEQUENTIAL[3])  # small -> large sample
SHORT_LAT = {"lognormal-0.5": "light lognormal", "lognormal-1.0": "heavy lognormal", "weibull-1.5": "Weibull 1.5"}
LAT_NAMES = {
    "lognormal-0.5": "lognormal, light tail",
    "lognormal-1.0": "lognormal, heavy tail",
    "weibull-1.5": "Weibull, shape 1.5",
}


def pct(ax: Any, axis: str = "y") -> None:
    fmt = mticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def log_ratio_axis(ax: Any, ticks: tuple[float, ...] = (0.25, 0.5, 1, 2, 3)) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])


def fig1_one_window_many_answers(profile: FigureProfile) -> Any:
    """One simulated dataset: what the window shows, what each model says beyond it."""
    rng = np.random.default_rng(20261106)
    pi_true, lat, ratio = 0.3, "lognormal-1.0", 0.5
    t, e = simulate_dataset(pi_true, lat, 1000, ratio, rng)
    tau = ratio * Q95
    grid = np.linspace(0.05, 4 * Q95, 400)
    ln, wb = fit(t, e, "lognormal", True), fit(t, e, "weibull", True)
    ln0 = fit(t, e, "lognormal", False)
    true_curve = pi_true + (1 - pi_true) * np.array([latency_tail(lat, g) for g in grid])
    times, surv = kaplan_meier(t, e)
    bound = float(km_at(t, e, [np.sort(t)[-10]])[0])
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    ax.axvspan(tau, grid.max(), color=SHADE, lw=0, zorder=0)
    ax.text(tau + 0.6, 0.98, "beyond the longest follow-up", va="top", fontsize=small, color=MUTED)
    ax.plot(np.r_[0, times], np.r_[1, surv], drawstyle="steps-post", color=INK, lw=1.4, label="observed (Kaplan-Meier)", zorder=5)
    ax.plot(grid, true_curve, color=MUTED, lw=1.1, ls=(0, (2, 2)), label=f"truth: {pi_true:.0%} never have the event", zorder=2)
    ax.plot(grid, ln.survival(grid), color=BLUE, lw=1.4, label=f"cure model, lognormal latency: {ln.pi:.0%}", zorder=3)
    ax.plot(grid, wb.survival(grid), color=ORANGE, lw=1.4, ls=(0, (6, 2)), label=f"cure model, Weibull latency: {wb.pi:.0%}", zorder=3)
    ax.plot(grid, ln0.survival(grid), color=AQUA, lw=1.4, ls=(0, (2, 1.5)), label="no-cure lognormal: 0%", zorder=3)
    x_br = grid.max() * 0.985
    ax.plot([x_br, x_br], [0, bound], color=INK, lw=2.2, solid_capstyle="butt", zorder=6)
    ax.annotate(
        f"what the data alone\nsay: between 0%\nand {bound:.0%}",
        (x_br, bound / 2),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=small,
        color=INK,
        bbox={"boxstyle": "square,pad=0.2", "fc": SHADE, "ec": "none"},
    )
    ax.set_xlim(0, grid.max())
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time (95th percentile of event times among those who have the event = 10)")
    ax.set_ylabel("share without the event")
    pct(ax)
    ax.legend(loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig2_failure_by_follow_up(profile: FigureProfile) -> Any:
    c = pd.read_csv(RES / "sim_cells.csv")
    c = c[c.n == 1000]
    series = [
        ("km_plateau_fail", "Kaplan-Meier plateau", INK, "-"),
        ("pi_ln_fail", "cure model, lognormal latency", BLUE, "-"),
        ("pi_wb_fail", "cure model, Weibull latency", ORANGE, (0, (5, 2))),
        ("pi_best_fail", "cure model chosen by AIC", AQUA, (0, (2, 1.5))),
    ]
    fig, axes = house_figure(profile, 2, 3, sharex=True, sharey=True)
    for ax in axes:
        log_ratio_axis(ax, (0.25, 1, 3))
    for j, lat in enumerate(LAT_NAMES):
        for i, pi in enumerate((0.2, 0.5)):
            ax = axes[i, j]
            g = c[(c.latency == lat) & (c.pi == pi)].sort_values("ratio")
            for col, lab, colr, ls in series:
                ax.plot(g.ratio, g[col], color=colr, ls=ls, lw=1.1, marker="o", ms=2.8, mec=WHITE, mew=0.5, label=lab)
            ax.set_title(f"{SHORT_LAT[lat]}\n{pi:.0%} cured", fontsize=profile.font_points - 1, loc="left")
            ax.set_ylim(-0.03, 1.03)
            pct(ax)
            house_axes(ax, "both")
    for ax in axes[1, :]:
        ax.set_xlabel("follow-up ratio")
    for ax in axes[:, 0]:
        ax.set_ylabel("error above 0.10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="b", ncols=2, order="F", frameon=False, fontsize=profile.font_points - 1)
    return fig


def fig3_coverage(profile: FigureProfile) -> Any:
    c = pd.read_csv(RES / "sim_cells.csv")
    c = c[(c.latency == "lognormal-1.0") & (c.pi == 0.2)]
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    for ax in axes:
        log_ratio_axis(ax)
    for ax, (col, title) in zip(
        axes, [("ln_cover", "Correct latency family (lognormal)"), ("wb_cover", "Wrong latency family (Weibull)")], strict=True
    ):
        ax.axhline(0.9, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        for n, colr in zip((250, 1000, 4000), RAMP3, strict=True):
            g = c[c.n == n].sort_values("ratio")
            ax.plot(g.ratio, g[col], color=colr, lw=1.2, marker="o", ms=3, mec=WHITE, mew=0.5, label=f"n = {n:,}")
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        ax.set_xlim(0.22, 4.2)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("follow-up ratio")
        pct(ax)
    axes[0].set_ylabel("90% intervals containing the truth")
    axes[1].text(0.24, 0.92, "nominal 90%", va="bottom", fontsize=profile.font_points - 1, color=MUTED)
    axes[1].legend(loc="center left", bbox_to_anchor=(0.02, 0.5), title="sample size", ncols=1, frameon=False, fontsize=profile.font_points - 1)
    return fig


def fig4_checks_by_follow_up(profile: FigureProfile) -> Any:
    c = pd.read_csv(RES / "sim_cells.csv")
    c = c[c.n == 1000]
    lat_colors = {"lognormal-0.5": BLUE, "lognormal-1.0": ORANGE, "weibull-1.5": AQUA}
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    for ax in axes:
        log_ratio_axis(ax)
    titles = [("mz_sufficient", "Maller-Zhou: follow-up is sufficient"), ("cure_preferred", "AIC prefers a cure model")]
    for ax, (col, title) in zip(axes, titles, strict=True):
        for lat, colr in lat_colors.items():
            g = c[(c.latency == lat)].groupby("ratio")[col].mean()
            ax.plot(g.index, g.values, color=colr, lw=1.2, marker="o", ms=3, mec=WHITE, mew=0.5, label=LAT_NAMES[lat])
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("follow-up ratio")
        pct(ax)
    axes[0].set_ylabel("share of datasets")
    axes[0].legend(loc="upper left", title="latency of the simulated data", ncols=1, frameon=False, fontsize=profile.font_points - 1)
    return fig


def fig5_rules(profile: FigureProfile) -> Any:
    r = pd.read_csv(RES / "sim_rules.csv")
    order = list(r.rule)
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    y = np.arange(len(order))[::-1]
    for yi, (_, row) in zip(y, r.iterrows(), strict=True):
        ax.plot([row.fail_if_pass, row.fail_if_flagged], [yi, yi], color=SHADE, lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot([row.fail_if_pass], [yi], "o", ms=5.5, color=BLUE, mec=WHITE, mew=0.8, zorder=3, label="passes the check" if yi == y[0] else None)
        ax.plot([row.fail_if_flagged], [yi], "o", ms=5.5, color=ORANGE, mec=WHITE, mew=0.8, zorder=3, label="flagged" if yi == y[0] else None)
        ax.annotate(
            f"passes {row.pass_share:.0%}\nflags {row.failures_flagged:.0%} of bad ones",
            (max(row.fail_if_pass, row.fail_if_flagged), yi),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=small,
            color=MUTED,
        )
    raw = pd.read_csv(RES / "sim_raw.csv", usecols=["pi", "pi_best"])
    overall = float(((raw.pi_best - raw.pi).abs() > 0.10).mean())
    ax.axvline(overall, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(overall + 0.005, len(order) - 0.45, "all datasets", fontsize=small, color=MUTED)
    ax.set_yticks(y, [textwrap.fill(rule, 26) for rule in order])
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.6, len(order) - 0.3)
    house_axes(ax, "x")
    ax.set_xlabel("share of estimates off by more than 0.10")
    pct(ax, "x")
    ax.legend(loc="t", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig6_eu_busts(profile: FigureProfile) -> Any:
    a = pd.read_csv(RES / "application.csv")
    panels = [("gva", "relative", "Value added, relative"), ("emp", "relative", "Employment, relative")]
    bands = ["<0.30", "0.30-0.50", "0.50-0.80", ">0.80"]
    names = {"<0.30": "under 0.30", "0.30-0.50": "0.30 to 0.50", "0.50-0.80": "0.50 to 0.80", ">0.80": "over 0.80"}
    small = profile.font_points - 1
    fig, axes = house_figure(profile, 1, 2, sharey=True)
    for ax, (m, v, title) in zip(axes, panels, strict=True):
        g = a[(a.measure == m) & (a.version == v)].set_index("band").loc[bands]
        y = np.arange(len(bands))[::-1]
        for yi, (_, r) in zip(y, g.iterrows(), strict=True):
            ax.barh(
                yi,
                r.km_bound,
                width=0.55,
                absolute_width=True,
                color=SHADE,
                edgecolor=MUTED,
                lw=0.6,
                zorder=1,
                label="what the data alone allow" if yi == y[0] else None,
            )
            intervals = [
                (r.pi_ln, r.pi_ln_lo, r.pi_ln_hi, BLUE, "cure model, lognormal latency"),
                (r.pi_wb, r.pi_wb_lo, r.pi_wb_hi, ORANGE, "cure model, Weibull latency"),
            ]
            for dy, (pi, lo, hi, colr, lab) in zip((0.12, -0.12), intervals, strict=True):
                ax.plot([lo, hi], [yi + dy, yi + dy], color=colr, lw=1.4, zorder=2, solid_capstyle="round")
                ax.plot([pi], [yi + dy], "o", ms=4.5, color=colr, mec=WHITE, mew=0.8, zorder=3, label=lab if yi == y[0] else None)
            mark = f"n = {int(r.n)}" + (", passes both checks" if r.passes_two_checks else "")
            ax.annotate(
                mark, (1.0, yi + 0.33), xytext=(-2, 0), textcoords="offset points", ha="right", va="center", fontsize=small - 0.5, color=MUTED
            )
        ax.set_yticks(y, [names[b] for b in bands])
        ax.set_xlim(0, 1.0)
        ax.set_title(title, fontsize=profile.font_points, loc="left")
        house_axes(ax, "x")
        pct(ax, "x")
    axes[0].set_ylabel("depth of the bust (log points)")
    for ax in axes:
        ax.set_xlabel("never regain their peak")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig7_no_cure_false_discovery(profile: FigureProfile) -> Any:
    cells = pd.read_csv(RES / "no_cure_cells.csv")
    colours = {250: BLUE, 1000: ORANGE}
    fig, axes = house_figure(profile, 1, 3, sharey=True)
    for ax, latency in zip(axes, LATENCIES, strict=True):
        for n in SIZES:
            group = cells[(cells["latency"] == latency) & (cells["n"] == n)].sort_values("ratio")
            if group.empty:
                raise ValueError(f"Missing cell summary for {latency}, n={n}")
            ax.fill_between(
                group["ratio"].to_numpy(dtype=float),
                100 * group["false_report_ci_low"].to_numpy(dtype=float),
                100 * group["false_report_ci_high"].to_numpy(dtype=float),
                color=colours[n],
                alpha=0.15,
                lw=0,
            )
            ax.plot(
                group["ratio"],
                100 * group["aic_prefers_cure"],
                color=colours[n],
                ls=(0, (4, 2)),
                lw=1.1,
                marker="o",
                ms=2.8,
                label=f"n = {n:,}: AIC prefers a cure model",
            )
            ax.plot(
                group["ratio"],
                100 * group["false_cure_report"],
                color=colours[n],
                ls="-",
                lw=1.1,
                marker="s",
                ms=2.8,
                label=f"n = {n:,}: false cure report",
            )
        ax.set_title(latency.replace("-", " (") + ")", fontsize=profile.font_points, loc="left")
        ax.set_ylim(0, 40)
        ax.set_xticks([0.25, 1.0, 2.0], ["0.25", "1", "2"])
        ax.set_xlabel("follow-up ratio")
        house_axes(ax, "y")
    axes[0].set_ylabel("no-cure datasets (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="b", ncols=2, order="F", frameon=False, fontsize=profile.font_points - 1)
    return fig


FIGURES: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
    "fig1_one_window_many_answers": (fig1_one_window_many_answers, 0.7),
    "fig2_failure_by_follow_up": (fig2_failure_by_follow_up, 0.82),
    "fig3_coverage": (fig3_coverage, 0.5),
    "fig4_checks_by_follow_up": (fig4_checks_by_follow_up, 0.5),
    "fig5_rules": (fig5_rules, 0.62),
    "fig6_eu_busts": (fig6_eu_busts, 0.6),
    "fig7_no_cure_false_discovery": (fig7_no_cure_false_discovery, 0.5),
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
