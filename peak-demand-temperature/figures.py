"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Run ``python peak_numbers.py`` first: it writes results/results.pkl. Medium versions (PNG, with title, subtitle and
credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title) go to ``figures/print/``;
their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import prep  # noqa: E402
from models import hinges  # noqa: E402
from peak_numbers import design  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b0"
EU, US = BLUE, ORANGE
# a fixed colour for each system, the same in every figure
COLOR = {
    "France": "#1f5fa8",
    "Spain": "#5b9bd5",
    "Italy": "#00a3a3",
    "Germany": "#7b6fd0",
    "ERCOT": "#eb6834",
    "PJM": "#b8461b",
    "CAISO": "#e0a100",
    "NYISO": "#c2477c",
    "ISO-NE": "#8a5a44",
}
CREDIT = (
    "Data: Energy-Charts (Fraunhofer ISE) load; U.S. EIA, Form EIA-930 hourly demand; ERA5 (Copernicus) 2 m"
    " temperature via Open-Meteo;\nGeoNames populations. 2016-2025."
)
CODE = "Code: Medium-Blog/peak-demand-temperature. Figure: Diogo Ribeiro."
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
    "fig1_peak_and_temperature",
    "fig2_breakpoints",
    "fig3_slopes",
    "fig4_quantile_slopes",
    "fig5_hour_by_hour",
    "fig6_change",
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


def grid(ax, axis: str = "both") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def size(medium: bool, h_medium: float, h_print: float) -> tuple[float, float]:
    return (8.0, h_medium) if medium else (4.6, h_print)


def fs(medium: bool, big: float = 8.0, small: float = 6.0) -> float:
    return big if medium else small


# ---------------------------------------------------------------- figures


def fig1_peak_and_temperature(r: dict, medium: bool) -> None:
    """Daily peak against temperature, with the calendar effects taken out, and the two fitted curves."""
    d = r["daily"]
    fig, axes = plt.subplots(3, 3, figsize=size(medium, 8.4, 5.6), sharex=False)
    for ax, system in zip(axes.flat, prep.SYSTEMS, strict=True):
        g = d[d.system == system].reset_index(drop=True)
        f = r["segmented"][system]["fit"]
        X, t, y = design(g), g.t_mean.to_numpy(), g.peak.to_numpy()
        k = X.shape[1]
        calendar = X[:, 1:] @ f.coef[1:k]
        adj = (y - calendar + calendar.mean()) / 1e3
        ax.scatter(t, adj, s=2 if medium else 0.8, color=GREY, alpha=0.5, lw=0, rasterized=True)
        tt = np.linspace(np.quantile(t, 0.002), np.quantile(t, 0.998), 200)
        base = f.coef[0] + calendar.mean()
        ax.plot(
            tt, (base + hinges(tt, f.tau_h, f.tau_c) @ f.coef[-2:]) / 1e3, color=COLOR[system], lw=1.8 if medium else 1
        )
        q9 = r["quantile"][system]["fit90"]
        base9 = q9[0] + (X[:, 1:] @ q9[1:k]).mean()
        ax.plot(
            tt, (base9 + hinges(tt, f.tau_h, f.tau_c) @ q9[-2:]) / 1e3, color=COLOR[system], lw=1 if medium else 0.6,
            ls=(0, (3, 2)),
        )  # fmt: skip
        for v in (f.tau_h, f.tau_c):
            ax.axvline(v, color=INK2, lw=0.5, ls=(0, (1, 2)))
        ax.set_title(system, fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.tick_params(labelsize=fs(medium, 7.5, 5.5))
        grid(ax)
    for ax in axes[-1]:
        ax.set_xlabel("daily mean temperature, °C", fontsize=fs(medium, 8, 6))
    for ax in axes[:, 0]:
        ax.set_ylabel("daily peak, GW", fontsize=fs(medium, 8, 6))
    fig.subplots_adjust(hspace=0.45, wspace=0.28)
    if medium:
        frame(
            fig,
            "Peak demand bends at two temperatures, and the bends differ by system",
            "Daily peak load against population-weighted daily mean temperature, 2016-2025, calendar effects removed."
            "\nSolid: segmented least squares. Dashed: 0.9 quantile at the same breakpoints (dotted lines).",
            top_in=0.95,
            bottom_in=1.05,
        )
    save(fig, "fig1_peak_and_temperature", medium)


def fig2_breakpoints(r: dict, medium: bool) -> None:
    """The band of temperatures in which the peak does not respond, with bootstrap intervals."""
    fig, ax = plt.subplots(figsize=size(medium, 4.4, 2.9))
    systems = prep.SYSTEMS[::-1]
    for i, system in enumerate(systems):
        s = r["segmented"][system]
        f, lo, hi = s["fit"], s["lo"], s["hi"]
        ax.plot([f.tau_h, f.tau_c], [i, i], color=COLOR[system], lw=6 if medium else 3.5, solid_capstyle="butt")
        ax.plot([lo[0], hi[0]], [i, i], color=INK2, lw=1 if medium else 0.6)
        ax.plot([lo[1], hi[1]], [i, i], color=INK2, lw=1 if medium else 0.6)
        label = f"{f.tau_h:g} to {f.tau_c:g} °C"
        ax.text(24.2, i, label, va="center", fontsize=fs(medium, 7.5, 5.5), color=INK2)
    ax.axvline(18, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.text(18.15, -0.75, "18 °C, the usual degree-day base", fontsize=fs(medium, 7, 5), color=MUTED, va="bottom")
    ax.set_yticks(range(len(systems)), systems)
    ax.set_ylim(-0.85, len(systems) - 0.4)
    ax.set_xlim(8, 27.5)
    ax.set_xlabel("daily mean temperature, °C")
    grid(ax, "x")
    if medium:
        frame(
            fig,
            "American peaks start rising at lower temperatures, in the cold and in the heat",
            "Breakpoints of segmented least squares: heating below the left end, cooling above the right end."
            "\nThin lines: 95% moving-block bootstrap intervals of each breakpoint.",
        )
    save(fig, "fig2_breakpoints", medium)


def fig3_slopes(r: dict, medium: bool) -> None:
    """Heating and cooling slopes as a share of the median peak per degree, with bootstrap intervals."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.2, 2.8), sharey=True)
    systems = prep.SYSTEMS[::-1]
    for ax, j, label in ((axes[0], 0, "heating, per °C colder"), (axes[1], 1, "cooling, per °C warmer")):
        for i, system in enumerate(systems):
            s = r["segmented"][system]
            m = s["median_peak"]
            v = (s["fit"].b_h, s["fit"].b_c)[j] / m * 100
            lo, hi = s["lo"][2 + j] / m * 100, s["hi"][2 + j] / m * 100
            ax.plot([lo, hi], [i, i], color=INK2, lw=1 if medium else 0.6)
            ax.plot(v, i, "o", color=COLOR[system], ms=7 if medium else 3.5)
        ax.set_title(label, fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlim(0, 7.2)
        ax.set_xlabel("% of the median daily peak")
        grid(ax, "x")
    axes[0].set_yticks(range(len(systems)), systems)
    if medium:
        frame(
            fig,
            "Europe's peaks answer the cold, America's the heat",
            "Slopes of segmented least squares, daily peak on daily mean temperature, 2016-2025, as a share of each"
            "\nsystem's median daily peak. Lines: 95% moving-block bootstrap intervals.",
        )
    save(fig, "fig3_slopes", medium)


def fig4_quantile_slopes(r: dict, medium: bool) -> None:
    """Slopes by quantile of the daily peak, relative to the median's."""
    from peak_numbers import QUANTILES

    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.4, 2.9), sharey=True)
    qs = np.array(QUANTILES)
    for ax, j, label in ((axes[0], 0, "heating slope"), (axes[1], 1, "cooling slope")):
        for system in prep.SYSTEMS:
            if j == 1 and system == "Germany":
                continue  # too few hot days: the cooling slope is not estimated with any precision
            sl = r["quantile"][system]["slopes"]
            v = np.array([sl[q][j] for q in QUANTILES]) / sl[0.5][j]
            ls = "-" if system in prep.EUROPE else (0, (3, 1.5))
            ax.plot(qs, v, color=COLOR[system], lw=1.6 if medium else 0.9, ls=ls, marker="o", ms=3 if medium else 1.5,
                    label=system)  # fmt: skip
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_title(label, fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlabel("quantile of the daily peak")
        ax.set_xticks([0.1, 0.25, 0.5, 0.75, 0.95], ["0.1", "0.25", "0.5", "0.75", "0.95"])
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(0.6, 1.4)
        grid(ax)
    v = r["quantile"]["Italy"]["slopes"]
    low = v[0.1][1] / v[0.5][1]
    axes[1].annotate(
        f"Italy, 0.1: {low:.2f}", xy=(0.1, 0.6), xytext=(0.14, 0.64), fontsize=fs(medium, 7, 5), color=COLOR["Italy"],
        arrowprops=dict(arrowstyle="-|>", color=COLOR["Italy"], lw=0.6),
    )  # fmt: skip
    axes[0].set_ylabel("slope relative to the median's")
    axes[0].legend(fontsize=fs(medium, 6.5, 4.6), ncol=2, loc="lower right")
    if medium:
        frame(
            fig,
            "Quantile regression: Italy's and Spain's hottest peaks climb faster, Texas's slower",
            "Heating and cooling slopes of quantile regressions at the least-squares breakpoints, divided by the slope"
            "\nat the median. Solid: Europe. Dashed: US. Germany's cooling slope is left out (too few hot days).",
        )
    save(fig, "fig4_quantile_slopes", medium)


def fig5_hour_by_hour(r: dict, medium: bool) -> None:
    """Heating and cooling slopes of the load at each local hour, as a share of that hour's mean load."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.2, 2.8), sharey=True)
    hours = np.arange(24)
    picks = (("France", "Germany", "PJM", "ISO-NE"), ("Italy", "Spain", "ERCOT", "CAISO", "PJM"))
    for ax, j, label, chosen in ((axes[0], 0, "heating", picks[0]), (axes[1], 1, "cooling", picks[1])):
        for system in chosen:
            sl = r["by_hour"][system]
            v = np.array([sl[h][j] / sl[h][2] * 100 for h in hours])
            ls = "-" if system in prep.EUROPE else (0, (3, 1.5))
            ax.plot(hours, v, color=COLOR[system], lw=1.6 if medium else 0.9, ls=ls, label=system)
        ax.set_title(label + ", per °C", fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlabel("local hour of the day")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 23)
        ax.legend(fontsize=fs(medium, 7, 5), loc="upper left")
        grid(ax)
    axes[0].set_ylabel("% of the hour's mean load")
    if medium:
        frame(
            fig,
            "Hour by hour, the cold weighs most at night, the heat in the late afternoon",
            "Slope of the load at each local hour on the day's mean temperature, at each system's daily breakpoints,"
            "\n2016-2025, as a share of that hour's mean load. Solid: Europe. Dashed: US.",
        )
    save(fig, "fig5_hour_by_hour", medium)


def fig6_change(r: dict, medium: bool) -> None:
    """Change in the slopes between 2016-2020 and 2021-2025 at the same breakpoints."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.2, 2.8), sharey=True)
    systems = prep.SYSTEMS[::-1]
    for ax, j, label in ((axes[0], 0, "heating slope"), (axes[1], 1, "cooling slope")):
        for i, system in enumerate(systems):
            v, lo, hi = (100 * x for x in r["change"][system]["rel"][j])
            ax.plot([max(lo, -60), min(hi, 60)], [i, i], color=INK2, lw=1 if medium else 0.6)
            ax.plot(v, i, "o", color=COLOR[system], ms=7 if medium else 3.5)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(label, fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlim(-60, 60)
        ax.set_xlabel("change, 2016-2020 to 2021-2025, %")
        grid(ax, "x")
    axes[0].set_yticks(range(len(systems)), systems)
    if medium:
        frame(
            fig,
            "Five years later, three US grids answer the heat more, Germany and the US Northeast the cold",
            "Change in the heating and cooling slopes of segmented least squares, 2021-2025 against 2016-2020, at the"
            "\nfull-period breakpoints. Lines: 95% moving-block bootstrap intervals, cut at ±60%.",
        )
    save(fig, "fig6_change", medium)


def main() -> int:
    r = pd.read_pickle(RES / "results.pkl")
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for name in NAMES:
                globals()[name](r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
