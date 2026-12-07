"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Run ``python outage_numbers.py`` first: it writes results/results.pkl. Medium versions (PNG, with title, subtitle
and credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title) go to ``figures/print/``;
their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREY, TEAL = "#2a78d6", "#eb6834", "#b9b8b0", "#00a888"
US, EU, EU2 = ORANGE, BLUE, "#8fb6e8"
CREDIT = (
    "Data: ORNL EAGLE-I recorded outages 2015-2025 (Brelsford et al. 2024); U.S. EIA, Form EIA-861 2013-2025;"
    " CEER Benchmarking Reports,\n6th (2016) and 7th (2022, with ECRB)."
)
CODE = "Code: Medium-Blog/outage-extreme-days. Figure: Diogo Ribeiro."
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
    "fig1_lognormal_tail",
    "fig2_tail_shape",
    "fig3_major_event_days",
    "fig4_utility_reports",
    "fig5_exceptional_events",
    "fig6_annual_tails",
    "fig7_event_peaks",
)
EVENT_LABELS = {"2017-09-11": "Irma", "2021-02-16": "Uri", "2024-09-27": "Helene", "2020-08-05": "Isaias"}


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


def survival(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.sort(np.asarray(x, float))
    return s, 1 - np.arange(len(s)) / len(s)


# ---------------------------------------------------------------- figures


def fig1_lognormal_tail(r: dict, medium: bool) -> None:
    z = r["z"]
    k = np.linspace(0, 5, 101)
    obs = np.array([(z > v).mean() for v in k])
    fig, ax = plt.subplots(figsize=size(medium, 4.6, 3.0))
    ax.plot(k, obs, color=US, lw=2.2 if medium else 1.3, label="observed, 51 states pooled")
    ax.plot(k, stats.norm.sf(k), color=GREY, lw=2 if medium else 1.1, ls=(0, (4, 2)), label="log-normal")
    ax.axvline(2.5, color=INK2, lw=0.8)
    o25 = (z > 2.5).mean()
    ax.annotate(
        f"IEEE 1366 threshold, α + 2.5β\nobserved {o25:.2%} of days, log-normal {stats.norm.sf(2.5):.2%}",
        xy=(2.5, o25),
        xytext=(2.7, 0.15),
        fontsize=8 if medium else 6,
        color=INK2,
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6),
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_xlim(0, 5)
    ax.set_xlabel("standardised log daily SAIDI, (ln SAIDI − α) / β")
    ax.set_ylabel("share of days above")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    grid(ax)
    ax.legend(loc="lower left", fontsize=8 if medium else 6)
    if medium:
        frame(
            fig,
            "Daily outage time has a heavier tail than the log-normal behind IEEE 1366",
            "Share of state-days above each multiple of β, log daily SAIDI standardised within each state,"
            " 51 states,\n2021-2025. The major-event-day rule assumes the log-normal (dashed).",
            bottom_in=1.0,
        )
    save(fig, "fig1_lognormal_tail", medium)


def fig2_tail_shape(r: dict, medium: bool) -> None:
    g = r["gpd_states"].sort_values("xi")
    ln = r["lognormal_xi"].reindex(g.index)
    fig, ax = plt.subplots(figsize=size(medium, 7.2, 5.4))
    y = np.arange(len(g))
    ax.hlines(y, g.xi - 1.96 * g.se, g.xi + 1.96 * g.se, color=GREY, lw=1.4 if medium else 0.8)
    ax.plot(
        ln.q95,
        y,
        "|",
        color=INK2,
        ms=7 if medium else 4,
        mew=1.2 if medium else 0.7,
        label="log-normal, 95th percentile",
    )
    ax.plot(g.xi, y, "o", color=US, ms=4.5 if medium else 2.6, label="fitted ξ")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5 if medium else 5.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(1, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(1.02, len(g) - 1, "above 1: no finite mean", fontsize=7.5 if medium else 5.5, color=INK2, va="top")
    ax.set_yticks(y, g.index, fontsize=6.6 if medium else 4.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("generalised Pareto shape ξ, with 95% interval")
    ax.set_ylim(-1, len(g))
    grid(ax, "x")
    if medium:
        frame(
            fig,
            "Most states' daily outage time has a tail heavier than a log-normal's",
            "Shape of a generalised Pareto distribution fitted to daily SAIDI above each state's 95th percentile,"
            " 2021-2025.\nTicks: 95th percentile of the shape fitted to 500 log-normal samples with the state's α, β.",
            bottom_in=0.95,
        )
    save(fig, "fig2_tail_shape", medium)


def fig3_major_event_days(r: dict, medium: bool) -> None:
    ins = r["in_sample"]
    fig, ax = plt.subplots(figsize=size(medium, 4.8, 3.2))
    ax.scatter(ins.med_per_year, ins.share_minutes, s=22 if medium else 8, color=US, alpha=0.85, lw=0)
    ax.axvline(stats.norm.sf(2.5) * 365, color=INK2, lw=0.8)
    ax.text(stats.norm.sf(2.5) * 365 + 0.15, 0.03, "log-normal: 2.3 days", fontsize=7.5 if medium else 5.5, color=INK2)
    for st in ("Florida", "Texas", "California", "Louisiana", "New York", "Nevada", "Maine"):
        if st in ins.index:
            ax.annotate(
                st,
                (ins.med_per_year[st], ins.share_minutes[st]),
                xytext=(4, 2),
                textcoords="offset points",
                fontsize=7.5 if medium else 5.5,
                color=INK2,
            )
    ax.set_xlim(0, max(14, ins.med_per_year.max() + 1))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("days a year above exp(α + 2.5β)")
    ax.set_ylabel("share of the five years' outage minutes")
    grid(ax)
    if medium:
        frame(
            fig,
            "The 2.5-beta rule flags far more days than it was designed to",
            "Each dot is a state, 2021-2025, with α, β and the days taken from the same five years. The rule"
            " was calibrated\nto flag 2.3 days a year if daily SAIDI were log-normal.",
            bottom_in=1.0,
        )
    save(fig, "fig3_major_event_days", medium)


def fig4_utility_reports(r: dict, medium: bool) -> None:
    yr = r["eia_years"]
    fig, ax = plt.subplots(figsize=size(medium, 4.4, 2.9))
    x = yr.index.to_numpy()
    ax.bar(x, yr.ex, color=GREY, width=0.7, label="without major event days")
    ax.bar(x, yr["all"] - yr.ex, bottom=yr.ex, color=US, width=0.7, label="on major event days")
    for xi, (a, s) in zip(x, zip(yr["all"], yr.share, strict=True), strict=True):
        ax.text(xi, a + 8, f"{s:.0%}", ha="center", fontsize=7 if medium else 4.8, color=INK2)
    ax.set_xticks(x, [str(v) for v in x], rotation=0 if medium else 90)
    ax.set_ylabel("SAIDI, minutes per customer")
    grid(ax)
    ax.legend(loc="upper left", fontsize=8 if medium else 6)
    if medium:
        frame(
            fig,
            "Utilities' own reports: most outage minutes fall on major event days",
            "Customer-weighted SAIDI of US utilities reporting under IEEE 1366, Form EIA-861. Labels: share on"
            " major event days.",
            bottom_in=0.95,
        )
    save(fig, "fig4_utility_reports", medium)


def fig5_exceptional_events(r: dict, medium: bool) -> None:
    eu = r["eu_share"].sort_values()
    us = r["us_share_states"].sort_values()
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 5.6, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    y = np.arange(len(eu))
    ax.hlines(y, 0, eu, color=GRID, lw=1.2)
    ax.plot(eu, y, "o", color=EU, ms=5 if medium else 3)
    ax.set_yticks(y, eu.index, fontsize=7.5 if medium else 5)
    ax.tick_params(axis="y", length=0)
    ax.set_title("European countries, exceptional events,\nCEER 6th report, 2002-2014", loc="left",
                 fontsize=9 if medium else 6.5, color=INK)  # fmt: skip
    ax = axes[1]
    y = np.arange(len(us))
    ax.hlines(y, 0, us, color=GRID, lw=1.0)
    ax.plot(us, y, "o", color=US, ms=3.5 if medium else 2)
    ax.set_yticks(y, us.index, fontsize=5.4 if medium else 3.4)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "US states, major event days,\nEIA-861, 2013-2025", loc="left", fontsize=9 if medium else 6.5, color=INK
    )
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_xlabel("median share of yearly minutes removed" if medium else "share removed, median year")
        grid(ax, "x")
    fig.subplots_adjust(wspace=0.35)
    if medium:
        frame(
            fig,
            "Europe removes less of the year as exceptional than the US removes as major event days",
            "Median over the years of the share of unplanned SAIDI excluded by each country's rule (left) and"
            " by IEEE 1366\n(right, customer-weighted across each state's utilities).",
            top_in=1.25,
            bottom_in=1.0,
        )
    save(fig, "fig5_exceptional_events", medium)


def fig6_annual_tails(r: dict, medium: bool) -> None:
    tails = r["annual_tails"]
    colours = [US, EU, EU2]
    fig, ax = plt.subplots(figsize=size(medium, 4.6, 3.0))
    for (name, t), c in zip(tails.items(), colours, strict=True):
        s, p = survival(t["ratio"])
        ax.step(s, p, where="post", color=c, lw=2 if medium else 1.1, label=f"{name} ({len(s)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 20)
    ax.set_ylim(1e-3, 1.05)
    ax.set_xlabel("annual unplanned SAIDI, all events, as a multiple of the unit's median year")
    ax.set_ylabel("share of unit-years above")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    grid(ax)
    ax.legend(loc="lower left", fontsize=7.5 if medium else 5.5)
    if medium:
        frame(
            fig,
            "Bad years are more frequent in US states than in European countries",
            "Survival function of each unit's yearly SAIDI over its own median year, log-log. A straight tail"
            " is a power law.",
            bottom_in=1.0,
        )
    save(fig, "fig6_annual_tails", medium)


def fig7_event_peaks(r: dict, medium: bool) -> None:
    ev = r["events"]
    f = r["event_fits"][500_000]
    s, p = survival(ev.peak.to_numpy())
    fig, ax = plt.subplots(figsize=size(medium, 4.8, 3.2))
    ax.plot(s, p, "o", color=US, ms=3 if medium else 1.6, alpha=0.8, label="events, 2015-2025")
    xs = np.geomspace(f.threshold, s.max() * 2, 100)
    ax.plot(xs, [f.survival(v) * len(ev) / f.n for v in xs], color=INK2, lw=1.4 if medium else 0.9,
            label=f"generalised Pareto above 500,000, ξ = {f.xi:.2f}")  # fmt: skip
    for row in ev.sort_values("peak", ascending=False).head(8).itertuples():
        lab = EVENT_LABELS.get(f"{row.peak_time:%Y-%m-%d}")
        if lab:
            yy = (ev.peak >= row.peak).mean()
            ax.annotate(lab, (row.peak, yy), xytext=(4, 0), textcoords="offset points", fontsize=7 if medium else 5,
                        color=INK2, va="center")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e5, 2.5e7)
    ax.set_xlabel("peak customers out, sustained for three hours")
    ax.set_ylabel("share of events above")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    grid(ax)
    ax.legend(loc="lower left", fontsize=7.5 if medium else 5.5)
    if medium:
        frame(
            fig,
            "National outage events follow a power law in their tail",
            "Events with more than 100,000 customers out across EAGLE-I, peaks sustained for three hours, 2015-2025.",
            bottom_in=1.0,
        )
    save(fig, "fig7_event_peaks", medium)


def main() -> int:
    r = pd.read_pickle(RES / "results.pkl")
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (
                fig1_lognormal_tail,
                fig2_tail_shape,
                fig3_major_event_days,
                fig4_utility_reports,
                fig5_exceptional_events,
                fig6_annual_tails,
                fig7_event_peaks,
            ):
                f(r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
