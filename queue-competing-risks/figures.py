"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Run ``python queue_numbers.py`` first: it writes results/results.pkl. Medium versions (PNG, with title, subtitle and
credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title, marks that survive
greyscale) go to ``figures/print/``; their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import prep  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b0"
COUNTRY = {"US": ORANGE, "GB": BLUE}
NAME = {"US": "United States, CAISO + MISO + PJM", "GB": "Great Britain, REPD"}
# Outcomes keep one colour in every figure; the order is the order of the stack in figure 1.
OUTCOME = {
    "operational": "#6a4ce2",
    "refused": "#ec4647",
    "withdrawn": "#00b894",
    "lapsed": "#f2a600",
    "revised": "#ee7fac",
    "waiting": "#e4e3dc",
}
COHORT = ["#c9dcf3", "#9cc0ec", "#6fa3e3", "#2a78d6", "#1c5aa8", "#123f7a"]
CREDIT = (
    "Data: Lawrence Berkeley National Laboratory and GridTracker, Queued Up 2026 edition (Rand et al. 2026), CC BY 4.0;"
    " DESNZ Renewable Energy\nPlanning Database, Q3 2026, Open Government Licence v3.0. US: requests to CAISO, MISO"
    " and PJM from 2000. GB: projects of 1 MW or more from 2000."
)
CODE = "Code: Medium-Blog/queue-competing-risks. Figure: Diogo Ribeiro."

BASE = {
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "legend.frameon": False,
}
MEDIUM = {**BASE, "font.size": 10, "savefig.dpi": 200}
PRINT = {**BASE, "font.size": 7.5, "savefig.dpi": 600, "axes.linewidth": 0.6, "lines.linewidth": 1.1}
NAMES = (
    "fig1_outcome_shares",
    "fig2_naive_estimate",
    "fig3_entry_cohorts",
    "fig4_technology",
    "fig5_hazard_ratios",
)
HORIZON = 15.0


def frame(fig, title: str, subtitle: str, top_in: float = 0.95, bottom_in: float = 0.95) -> None:
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.38 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.01, 0.08 / h, CREDIT + "\n" + CODE, fontsize=6.5, color=MUTED, ha="left", va="bottom", linespacing=1.4)


def save(fig, name: str, medium: bool) -> None:
    if medium:
        OUT_MEDIUM.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_MEDIUM / f"{name}.png")
    else:
        OUT_PRINT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_PRINT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def size(medium: bool, h_medium: float, h_print: float) -> tuple[float, float]:
    return (8.0, h_medium) if medium else (4.6, h_print)


def percent(ax, axis: str = "y", decimals: int = 0) -> None:
    fmt = mticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def spread(ys: list[float], gap: float) -> list[float]:
    """Move label positions apart, keeping their order, so that neighbours are at least ``gap`` apart."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for _ in range(50):
        moved = False
        for a, b in zip(order[:-1], order[1:], strict=True):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return list(out)


def panel_title(ax, text: str, medium: bool) -> None:
    ax.set_title(text, loc="left", fontsize=9.5 if medium else 7, color=INK)


# ---------------------------------------------------------------- figures


def fig1_outcome_shares(r: dict, medium: bool) -> None:
    """Stacked cumulative incidence: where the projects that entered are after t years."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.8, 3.0), sharey=True)
    fs = 8.5 if medium else 6
    for ax, key, outcomes in zip(axes, ("US", "GB"), (prep.US_OUTCOMES, prep.GB_OUTCOMES), strict=True):
        c = r[f"{key.lower()}_curves"]
        x = c["grid"]
        keep = x <= HORIZON
        layers = [c["cif"][k][keep] for k in outcomes] + [c["waiting"][keep]]
        labels = list(outcomes.values()) + ["waiting"]
        ax.stackplot(
            x[keep],
            *layers,
            colors=[OUTCOME[name] for name in labels],
            edgecolor="white",
            linewidth=0.8 if medium else 0.5,
        )
        tops = np.cumsum([layer[-1] for layer in layers])
        mids = [t - layer[-1] / 2 for t, layer in zip(tops, layers, strict=True)]
        for y, name, layer in zip(spread(mids, 0.065), labels, layers, strict=True):
            ax.annotate(
                f"{name} {layer[-1]:.0%}",
                xy=(HORIZON, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=fs,
                color=INK2,
            )
        ax.set_xlim(0, HORIZON)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 2, 5, 10, 15])
        ax.set_xlabel("years since the request or application")
        percent(ax)
        panel_title(ax, NAME[key], medium)
    axes[0].set_ylabel("share of projects")
    fig.subplots_adjust(wspace=0.55 if medium else 0.75, right=0.86)
    if medium:
        frame(
            fig,
            "Where the projects are, years after they entered the queue or the planning system",
            "Aalen-Johansen cumulative incidence of each outcome, stacked; the grey band is the share still waiting.\n"
            "US: interconnection requests, the grid gate. GB: planning applications, the planning gate.",
            top_in=0.95,
            bottom_in=1.1,
        )
    save(fig, "fig1_outcome_shares", medium)


def fig2_naive_estimate(r: dict, medium: bool) -> None:
    """Share operational: Aalen-Johansen by count and by MW against 1 - Kaplan-Meier."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.4, 2.8), sharey=True)
    fs = 8.5 if medium else 6
    for ax, key in zip(axes, ("US", "GB"), strict=True):
        col = COUNTRY[key]
        c, cw = r[f"{key.lower()}_curves"], r[f"{key.lower()}_curves_mw"]
        x = c["grid"]
        keep = x <= HORIZON
        lines = [
            ("1 - Kaplan-Meier", r["naive"][key][keep], dict(color=GREY, lw=2, ls="-")),
            ("Aalen-Johansen", c["cif"][1][keep], dict(color=col, lw=2, ls="-")),
            ("weighted by MW", cw["cif"][1][keep], dict(color=col, lw=1.6, ls=(0, (4, 2)))),
        ]
        for _, y, style in lines:
            if not medium:
                style = {**style, "lw": style["lw"] * 0.6}
            ax.plot(x[keep], y, **style)
        ends = spread([y[-1] for _, y, _ in lines], 0.13)
        for (label, y, _), pos in zip(lines, ends, strict=True):
            ax.annotate(
                f"{label}\n{y[-1]:.0%}",
                xy=(HORIZON, pos),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=fs,
                color=INK2,
                linespacing=1.1,
            )
        ax.set_xlim(0, HORIZON)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 2, 5, 10, 15])
        ax.set_xlabel("years since the request or application")
        percent(ax)
        grid(ax)
        panel_title(ax, NAME[key], medium)
    axes[0].set_ylabel("share operational")
    fig.subplots_adjust(wspace=0.6 if medium else 0.8, right=0.84)
    if medium:
        frame(
            fig,
            "Treating withdrawals as censoring turns a minority into a majority",
            "Share of projects operational, from the competing-risks estimator (Aalen-Johansen, by count and by MW)\n"
            "and from one minus Kaplan-Meier with every other outcome treated as censoring.",
            top_in=0.95,
            bottom_in=1.1,
        )
    save(fig, "fig2_naive_estimate", medium)


def fig3_entry_cohorts(r: dict, medium: bool) -> None:
    """Share operational by years since entry, one line per period of entry."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.4, 2.8), sharey=True)
    fs = 8 if medium else 5.8
    grid_x = r["us_curves"]["grid"]
    keep = grid_x <= 10
    for ax, key in zip(axes, ("US", "GB"), strict=True):
        curves = r["cohort_curves"][key]
        ends = []
        for (period, y), col in zip(curves.items(), COHORT, strict=True):
            y = y[keep]
            ax.plot(grid_x[keep], y, color=col, lw=2 if medium else 1.2)
            last = np.flatnonzero(~np.isnan(y))[-1]
            ends.append((period, grid_x[keep][last], y[last]))
        pos = spread([e[2] for e in ends], 0.045)
        for (period, xe, ye), yp in zip(ends, pos, strict=True):
            ax.annotate(
                period,
                xy=(xe, ye),
                xytext=(xe + 0.25, yp),
                textcoords="data",
                va="center",
                ha="left",
                fontsize=fs,
                color=INK2,
            )
        ax.set_xlim(0, 11.8)
        ax.set_ylim(0, 0.7)
        ax.set_xticks([0, 2, 5, 10])
        ax.set_xlabel("years since the request or application" if medium else "years since entry")
        percent(ax)
        grid(ax)
        panel_title(ax, NAME[key], medium)
    axes[0].set_ylabel("share operational")
    fig.subplots_adjust(wspace=0.15)
    if medium:
        frame(
            fig,
            "Share operational by period of entry: the cohorts since 2018 are the slowest on both sides",
            "Aalen-Johansen share operational, by period of entry. A line stops where fewer than half of that\n"
            "period's projects could have been followed that long; the cohorts from 2021 are the shortest.",
            top_in=0.95,
            bottom_in=1.1,
        )
    save(fig, "fig3_entry_cohorts", medium)


def fig4_technology(r: dict, medium: bool) -> None:
    """Operational within five years by technology, observed and standardised by the logistic model."""
    techs = ["Solar", "Wind", "Offshore wind", "Battery", "Solar+battery", "Gas", "Other"]
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.0, 2.6), sharey=True)
    ms = 7 if medium else 4
    for ax, key in zip(axes, ("US", "GB"), strict=True):
        col = COUNTRY[key]
        table = r["logits"][key]
        for i, t in enumerate(techs):
            if t not in table:
                continue
            obs, std = table[t]["observed"], table[t]["standardised"]
            ax.plot([obs, std], [i, i], color=GRID, lw=2 if medium else 1.2, zorder=1)
            ax.plot(obs, i, "o", mfc="white", mec=col, mew=1.6 if medium else 1, ms=ms, zorder=2)
            ax.plot(std, i, "o", color=col, ms=ms, zorder=3)
        ax.set_yticks(range(len(techs)), techs)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.7)
        percent(ax, "x")
        grid(ax, "x")
        ax.set_xlabel("operational within five years")
        panel_title(ax, NAME[key], medium)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, ms=ms, label="observed"),
        plt.Line2D(
            [], [], ls="", marker="o", color=INK2, ms=ms, label="standardised: period, place and size as observed"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.62 / fig.get_figheight() if medium else 0.0),
        ncol=2,
        fontsize=8 if medium else 6,
    )
    fig.subplots_adjust(wspace=0.12)
    if medium:
        frame(
            fig,
            "Technology after period, place and size are held fixed",
            "Entries 2000-2020, all followed five years. Open dot: share operational within five years. Filled dot:\n"
            "the logistic model's average prediction with every entry given that technology. US offshore wind: none.",
            top_in=0.95,
            bottom_in=1.3,
        )
    else:
        fig.subplots_adjust(bottom=0.24)
    save(fig, "fig4_technology", medium)


def fig5_hazard_ratios(r: dict, medium: bool) -> None:
    """Cause-specific Cox hazard ratios: operation against the main way out, US and GB."""
    pairs = {"US": ("operational", "withdrawn"), "GB": ("operational", "refused")}
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 5.6, 3.6))
    ms = 5.5 if medium else 3.2
    for ax, key in zip(axes, ("US", "GB"), strict=True):
        rows = {o: r["hr"][(key, o)] for o in pairs[key]}
        names = [row[0] for row in rows[pairs[key][0]]]
        for j, o in enumerate(pairs[key]):
            off = -0.17 if j == 0 else 0.17
            for i, (_, hr, lo, hi, _) in enumerate(rows[o]):
                ax.plot([lo, hi], [i + off, i + off], color=OUTCOME[o], lw=1.6 if medium else 0.9)
                ax.plot(hr, i + off, "o" if j == 0 else "s", color=OUTCOME[o], ms=ms)
        groups = [n.split(": ")[0] for n in names]
        for i in range(1, len(names)):
            if groups[i] != groups[i - 1]:
                ax.axhline(i - 0.5, color=GRID, lw=0.6)
        ax.axvline(1, color=INK2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.01, 6)
        ax.xaxis.set_major_locator(mticker.FixedLocator([0.01, 0.03, 0.1, 0.3, 1, 3]))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_yticks(range(len(names)), [n.split(": ")[-1] for n in names])
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("hazard ratio (log scale)")
        panel_title(ax, NAME[key], medium)
    handles = [
        plt.Line2D([], [], color=OUTCOME[o], marker=m, ms=ms, label=label)
        for o, m, label in (
            ("operational", "o", "operational"),
            ("withdrawn", "s", "withdrawn (US)"),
            ("refused", "s", "refused (GB)"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.62 / fig.get_figheight() if medium else 0.0),
        ncol=3,
        fontsize=8 if medium else 6,
    )
    fig.subplots_adjust(wspace=0.45)
    if medium:
        frame(
            fig,
            "What speeds or slows each outcome: cause-specific Cox models",
            "Hazard ratios with 95% intervals, entries 2000-2020. Reference: solar, 2010-2014, PJM or England.\n"
            "log MW: per unit of log capacity, so a hazard ratio of 0.78 means 0.84 for each doubling of size.",
            top_in=0.95,
            bottom_in=1.3,
        )
    else:
        fig.subplots_adjust(bottom=0.16)
    save(fig, "fig5_hazard_ratios", medium)


def main() -> int:
    r = pd.read_pickle(RES / "results.pkl")
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (
                fig1_outcome_shares,
                fig2_naive_estimate,
                fig3_entry_cohorts,
                fig4_technology,
                fig5_hazard_ratios,
            ):
                f(r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
