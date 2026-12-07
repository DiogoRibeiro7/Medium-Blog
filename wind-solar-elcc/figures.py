"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Run ``python elcc_numbers.py`` first: it writes results/results.pkl. Medium versions (PNG, with title, subtitle and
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b0"
COLOR = {"gb": BLUE, "tx": ORANGE}
NAME = {"gb": "Great Britain", "tx": "ERCOT"}
TECH = {"wind": "Wind", "solar": "Solar"}
MONTHS = "JFMAMJJASOND"
CREDIT = (
    "Data: Bloomfield, Brayshaw & Charlton-Perez (2020), University of Reading, doi:10.17864/1947.272; Campbell,"
    " Bracken et al. (2024), PNNL,\ndoi:10.5281/zenodo.16414713; ERCOT hourly load; ERA5 (Copernicus C3S) via"
    " Open-Meteo, CC BY 4.0. Weather years 1980-2019."
)
CODE = "Code: Medium-Blog/wind-solar-elcc. Figure: Diogo Ribeiro."
SEQ = LinearSegmentedColormap.from_list("risk", ["#ffffff", "#c9dcf3", "#6fa3e3", "#2a78d6", "#123f7a"])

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
    "fig1_risk_hours",
    "fig2_elcc_curves",
    "fig3_weather_years",
    "fig4_how_many_years",
    "fig5_event_durations",
    "fig6_shortcuts",
)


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


# ---------------------------------------------------------------- figures


def fig1_risk_hours(r: dict, medium: bool) -> None:
    """Where the loss-of-load risk sits in the year and the day, before and after today's wind and solar."""
    fig, axes = plt.subplots(2, 2, figsize=size(medium, 6.6, 4.4), sharex=True, sharey=True)
    vmax = max(float(r[f"{k}_risk_{c}"].to_numpy().max()) for k in ("gb", "tx") for c in ("base", "today"))
    for i, key in enumerate(("gb", "tx")):
        for j, case in enumerate(("base", "today")):
            ax = axes[i, j]
            t = r[f"{key}_risk_{case}"].reindex(index=range(1, 13), columns=range(24), fill_value=0.0)
            im = ax.imshow(t.to_numpy(), aspect="auto", cmap=SEQ, vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_yticks(range(12), list(MONTHS))
            ax.set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            head = "without wind and solar" if case == "base" else "with today's wind and solar"
            sep = ", " if medium else "\n"
            ax.set_title(f"{NAME[key]}{sep}{head}", loc="left", fontsize=9 if medium else 6.5, color=INK)
            if j == 0:
                ax.set_ylabel("month")
            if i == 1:
                ax.set_xlabel("local hour (start)")
    fig.subplots_adjust(right=0.86, hspace=0.28, wspace=0.08)
    cax = fig.add_axes((0.89, 0.25, 0.018, 0.5))
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    cb.set_label("share of the expected hours of shortfall", color=INK2)
    cb.outline.set_visible(False)
    if medium:
        frame(
            fig,
            "Loss-of-load risk by month and hour, Great Britain and ERCOT",
            "Each cell is the share of the loss-of-load expectation (LOLE) falling in that month and local hour.\n"
            "Right: today's installed wind and solar added, the conventional fleet cut until LOLE is back at 3 h/yr.",
            top_in=0.95,
            bottom_in=1.05,
        )
    save(fig, "fig1_risk_hours", medium)


def fig2_elcc_curves(r: dict, medium: bool) -> None:
    """Average and marginal ELCC against installed capacity."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.6, 2.7), sharey=True)
    for ax, tech in zip(axes, ("wind", "solar"), strict=True):
        for key in ("gb", "tx"):
            rows = r[f"{key}_curves"][tech]
            x = [row["share"] for row in rows]
            ax.plot(x, [row["average"] for row in rows], color=COLOR[key], lw=2, marker="o", ms=3.5)
            ax.plot(x, [row["marginal"] for row in rows], color=COLOR[key], lw=1.4, ls="--")
            fl = r[f"{key}_fleets"]
            ax.axvline(fl[f"{tech}_gw"] / fl["peak"], color=COLOR[key], lw=0.8, ls=":", alpha=0.8)
        ax.set_title(TECH[tech], loc="left", fontsize=10 if medium else 7.5, color=INK)
        ax.set_xlabel("installed, share of mean annual peak")
        ax.set_xlim(0, 1.02)
        top = max(
            row[f]
            for k in ("gb", "tx")
            for t in ("wind", "solar")
            for row in r[f"{k}_curves"][t]
            for f in ("average", "marginal")
        )
        ax.set_ylim(0, top * 1.08)
        percent(ax, "x")
        percent(ax, "y")
        grid(ax)
    axes[0].set_ylabel("ELCC as a share of installed capacity")
    handles = [
        plt.Line2D([], [], color=BLUE, lw=2, label=NAME["gb"]),
        plt.Line2D([], [], color=ORANGE, lw=2, label=NAME["tx"]),
        plt.Line2D([], [], color=INK2, lw=2, marker="o", ms=3.5, label="average, all installed"),
        plt.Line2D([], [], color=INK2, lw=1.4, ls="--", label="marginal, last step"),
        plt.Line2D([], [], color=INK2, lw=0.8, ls=":", label="installed today"),
    ]
    axes[1].legend(handles=handles, loc="upper right", fontsize=8 if medium else 6)
    if medium:
        frame(
            fig,
            "ELCC of wind and solar as installed capacity grows, Great Britain vs ERCOT",
            "Firm capacity each GW of wind or solar can replace at the same LOLE of 3 h/yr, 40 weather years.\n"
            "Average: all installed capacity together. Marginal: the last step, on a system re-sized to the standard.",
        )
    save(fig, "fig2_elcc_curves", medium)


def fig3_weather_years(r: dict, medium: bool) -> None:
    """Where the expected shortfall falls among the weather years, and the ELCC one year at a time."""
    fig, axes = plt.subplots(
        3, 1, figsize=size(medium, 8.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.1, 1.1]}
    )
    ax = axes[0]
    for j, key in enumerate(("gb", "tx")):
        ly = r[f"{key}_lole_by_year_base"]
        off = -0.2 if j == 0 else 0.2
        ax.bar(ly.index + off, ly.to_numpy(), width=0.4, color=COLOR[key], lw=0)
    ax.axhline(3.0, color=INK2, lw=0.8, ls=":")
    ax.text(2019.6, 3.0, "3 h/yr", fontsize=7.5 if medium else 5.5, color=INK2, va="bottom", ha="right")
    ax.set_ylabel("LOLE, hours")
    ax.set_title(
        "Expected hours of shortfall in each year, without wind and solar",
        loc="left",
        fontsize=10 if medium else 7.5,
        color=INK,
    )
    grid(ax)
    for ax, tech in zip(axes[1:], ("wind", "solar"), strict=True):
        for j, key in enumerate(("gb", "tx")):
            py = r[f"{key}_peryear_{tech}"]
            bs = r[f"{key}_boot_{tech}"]
            off = -0.17 if j == 0 else 0.17
            ax.vlines(py.index + off, 0, py.to_numpy(), color=COLOR[key], lw=1.3 if medium else 0.9, alpha=0.85)
            ax.scatter(py.index + off, py.to_numpy(), color=COLOR[key], s=12 if medium else 5, zorder=3)
            ax.axhspan(bs["lo"], bs["hi"], color=COLOR[key], alpha=0.12, lw=0)
            ax.axhline(bs["point"], color=COLOR[key], lw=1.2, ls="--")
        ax.set_title(
            f"{TECH[tech]}: ELCC of today's fleet with the standard met in that year alone",
            loc="left",
            fontsize=10 if medium else 7.5,
            color=INK,
        )
        ax.set_ylabel("share of installed")
        top = max(float(r[f"{k}_peryear_{tech}"].max()) for k in ("gb", "tx"))
        ax.set_ylim(0, top * 1.35)
        percent(ax)
        grid(ax)
    axes[2].set_xlabel("weather year")
    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", ls="", label=NAME["gb"]),
        plt.Line2D([], [], color=ORANGE, marker="o", ls="", label=NAME["tx"]),
        plt.Line2D([], [], color=INK2, ls="--", label="all 40 years, 95% resampling band"),
    ]
    axes[1].legend(handles=handles, loc="upper left", ncols=3, fontsize=8 if medium else 5.5)
    if medium:
        frame(
            fig,
            "Forty weather years: where the shortfall risk falls and what one year says about the ELCC",
            "Top: loss-of-load expectation by year, conventional fleet sized to 3 h/yr over all forty years.\n"
            "Below: ELCC of today's fleets if a single weather year were all a planner had, the fleet re-sized to it.",
        )
    save(fig, "fig3_weather_years", medium)


def fig4_how_many_years(r: dict, medium: bool) -> None:
    """Spread of the ELCC estimate with n weather years."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.3, 2.6), sharey=False)
    for ax, tech in zip(axes, ("wind", "solar"), strict=True):
        for j, key in enumerate(("gb", "tx")):
            sp = r[f"{key}_subsample_{tech}"]
            ns = sorted(sp)
            x = np.arange(len(ns)) + (-0.12 if j == 0 else 0.12)
            lo = [sp[n]["p5"] for n in ns]
            hi = [sp[n]["p95"] for n in ns]
            mid = [sp[n]["p50"] for n in ns]
            ax.vlines(x, lo, hi, color=COLOR[key], lw=4 if medium else 2.5, alpha=0.8)
            ax.scatter(x, mid, color="white", edgecolor=COLOR[key], s=18 if medium else 8, zorder=3, lw=1)
            ax.axhline(r[f"{key}_boot_{tech}"]["point"], color=COLOR[key], lw=0.8, ls=":")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("weather years available")
        ax.set_title(TECH[tech], loc="left", fontsize=10 if medium else 7.5, color=INK)
        ax.set_ylim(bottom=0)
        percent(ax)
        grid(ax)
    axes[0].set_ylabel("ELCC of today's fleet")
    handles = [
        plt.Line2D([], [], color=BLUE, lw=4, label=NAME["gb"]),
        plt.Line2D([], [], color=ORANGE, lw=4, label=NAME["tx"]),
        plt.Line2D([], [], color=INK2, lw=0.8, ls=":", label="all 40 years"),
    ]
    axes[1].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=8 if medium else 6)
    if medium:
        frame(
            fig,
            "How many weather years an ELCC study of wind and solar needs",
            "500 draws of n years from 1980-2019 without replacement, the fleet re-sized to 3 h/yr in each draw.\n"
            "Bars: 5th to 95th percentile of the ELCC of today's installed fleets. Circles: median.",
        )
    save(fig, "fig4_how_many_years", medium)


def fig5_event_durations(r: dict, medium: bool) -> None:
    """Length of shortfall events in the sequential simulation, before and after today's fleets."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.2, 2.6), sharey=True)
    bins = list(range(1, 9))
    labels = [str(b) for b in bins[:-1]] + ["8+"]
    for ax, key in zip(axes, ("gb", "tx"), strict=True):
        for j, case in enumerate(("base", "today")):
            d = np.asarray(r[f"{key}_events_{case}"])
            share = [(d == b).mean() for b in bins[:-1]] + [(d >= bins[-1]).mean()]
            x = np.arange(len(bins)) + (-0.2 if j == 0 else 0.2)
            kw = (
                {"color": GREY, "edgecolor": "white"}
                if case == "base"
                else {"color": COLOR[key], "edgecolor": "white", "hatch": None if medium else "////"}
            )
            ax.bar(x, share, width=0.4, lw=0.6, **kw)
        ax.set_xticks(range(len(bins)), labels)
        ax.set_xlabel("event length, hours")
        ax.set_title(NAME[key], loc="left", fontsize=10 if medium else 7.5, color=INK)
        percent(ax)
        grid(ax)
    axes[0].set_ylabel("share of shortfall events")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label="without wind and solar"),
        plt.Rectangle((0, 0), 1, 1, color=INK2, label="with today's fleets, re-sized"),
    ]
    axes[1].legend(handles=handles, loc="upper right", fontsize=8 if medium else 6)
    if medium:
        frame(
            fig,
            "Length of loss-of-load events in a sequential Monte Carlo simulation",
            "Units fail and are repaired (mean repair 50 hours), 50 passes over the 40 weather years, LOLE 3 h/yr.\n"
            "Grey: conventional fleet alone. Colour: today's wind and solar, conventional fleet cut to the same LOLE.",
        )
    save(fig, "fig5_event_durations", medium)


def fig6_shortcuts(r: dict, medium: bool) -> None:
    """Capacity factor rules of thumb against the ELCC."""
    fig, ax = plt.subplots(figsize=size(medium, 5.4, 3.4))
    rows = [(k, t) for k in ("gb", "tx") for t in ("wind", "solar")]
    marks = [
        ("cf_mean", "mean capacity factor (CF)", "o", False),
        ("cf_demand_peak", "CF in the 100 highest-demand hours a year", "s", False),
        ("cf_net_peak", "CF in the 100 highest net-load hours, today's fleets", "^", False),
        ("elcc_first", "ELCC of the first 1% of peak", "o", True),
        ("elcc_today", "ELCC of today's fleet, average", "D", True),
        ("marginal_today", "ELCC of the next 1% after today's fleets", "v", True),
    ]
    for i, (key, tech) in enumerate(rows):
        s = r[f"{key}_shortcuts"][tech]
        y = len(rows) - 1 - i
        for filled, dy in ((False, 0.16), (True, -0.16)):
            vals = [s[f] for f, _, _, fl in marks if fl is filled]
            ax.hlines(y + dy, min(vals), max(vals), color=GRID, lw=2.5 if medium else 1.5, zorder=1)
        for field, _, mk, filled in marks:
            ax.scatter(
                s[field],
                y + (-0.16 if filled else 0.16),
                marker=mk,
                s=40 if medium else 14,
                facecolor=COLOR[key] if filled else "white",
                edgecolor=COLOR[key],
                lw=1.1,
                zorder=3,
            )
    ax.set_yticks(range(len(rows)), [f"{NAME[k]}, {t}" for k, t in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(left=0)
    percent(ax, "x")
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D(
            [], [], marker=mk, ls="", markerfacecolor=INK2 if filled else "white", markeredgecolor=INK2, label=lab
        )
        for _, lab, mk, filled in marks
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncols=2, fontsize=8 if medium else 5.5)
    ax.set_xlabel("share of installed capacity")
    if medium:
        frame(
            fig,
            "Capacity factor shortcuts against the ELCC of wind and solar",
            "Upper row of each pair, hollow: capacity factors in chosen hours, the shortcuts.\n"
            "Lower row, filled: ELCC from the reliability model. Today's fleets: installed now, as a share of peak.",
            bottom_in=1.75,
        )
    save(fig, "fig6_shortcuts", medium)


def main() -> int:
    r = pd.read_pickle(RES / "results.pkl")
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (
                fig1_risk_hours,
                fig2_elcc_curves,
                fig3_weather_years,
                fig4_how_many_years,
                fig5_event_durations,
                fig6_shortcuts,
            ):
                f(r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
