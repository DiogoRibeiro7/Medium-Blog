"""Render reproducible descriptive figures for Medium and print.

Read the validated baseline CSVs. Never retrieve data from upstream here.
Set BOOKFIG_MEDIA=print for 117-mm-wide PDF figures.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import analysis as a

HERE = Path(__file__).resolve().parent
PRINT = os.environ.get("BOOKFIG_MEDIA") == "print"
OUTPUT = Path(os.environ.get("BOOKFIG_OUTPUT_ROOT", str(HERE))) / (
    "print_figures" if PRINT else "publication_figures"
)
YEARS = tuple(range(1995, 2026))
NAMES: Final = {
    "PT": "Portugal", "PL": "Poland", "CZ": "Czechia", "ES": "Spain",
    "DE": "Germany", "PRT": "Portugal", "POL": "Poland", "JPN": "Japan",
    "USA": "United States", "EU27_2020": "EU27",
}
COLOURS: Final = {
    "PT": "#007F86", "PL": "#C44355", "CZ": "#707070", "ES": "#A97B34",
    "DE": "#5D6A9A", "PRT": "#007F86", "POL": "#C44355", "JPN": "#A97B34",
    "USA": "#5D6A9A", "EU27_2020": "#6B7280",
}
SECTORS: Final = {
    "TOTAL": "Total", "C": "Manufacturing", "F": "Construction",
    "G": "Trade", "I": "Hospitality", "J": "Information / comms",
    "M": "Professional / scientific", "N": "Administrative support",
}


def configure() -> None:
    """Apply consistent styling with independently sized print text."""
    plt.rcParams.update({
        "font.size": 7 if PRINT else 10,
        "axes.titlesize": 8 if PRINT else 12,
        "axes.labelsize": 7 if PRINT else 10,
        "legend.fontsize": 6.5 if PRINT else 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)


def numeric(values: list[float | None]) -> list[float]:
    """Plot missing cells as gaps, not zeros."""
    return [math.nan if v is None else v for v in values]


def style(ax: Axes) -> None:
    """Use a light horizontal grid and real calendar-year spacing."""
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)


def save(fig: Figure, name: str) -> None:
    """Save a Medium PNG or print PDF and release plotting resources."""
    extension = "pdf" if PRINT else "png"
    fig.savefig(OUTPUT / f"{name}.{extension}", dpi=200)
    plt.close(fig)


def convergence(eu: a.Panel) -> None:
    """Compare EU-relative GDP per person and GDP per hour."""
    fig, axes = plt.subplots(
        2 if PRINT else 1, 1 if PRINT else 2,
        figsize=(117 / 25.4, 5.7) if PRINT else (10.4, 4.3),
        layout="constrained",
    )
    for ax, column, title in zip(
        axes, (a.GDP, a.HOUR), ("GDP per person", "GDP per hour"), strict=True
    ):
        for geo in ("PT", "PL", "CZ", "ES", "DE"):
            ax.plot(
                YEARS, numeric(a.series(eu, geo, column, YEARS)),
                label=NAMES[geo], color=COLOURS[geo],
                linewidth=2.2 if geo in ("PT", "PL") else 1.0,
            )
        ax.axhline(100, color="0.5", linestyle="--", linewidth=0.8, label="EU27")
        ax.set(title=title, ylabel="PPS, EU27 = 100", xlabel="Year")
        ax.set_xticks((1995, 2005, 2015, 2025))
        style(ax)
    axes[0].legend(loc="best", ncol=2, frameon=False)
    fig.suptitle("Convergence in Europe, 1995–2025")
    save(fig, "fig1_eu_convergence")


def international(world: a.Panel) -> None:
    """Separate real growth from same-year purchasing-power comparisons."""
    fig, axes = plt.subplots(
        2 if PRINT else 1, 1 if PRINT else 2,
        figsize=(117 / 25.4, 5.7) if PRINT else (10.4, 4.3),
        layout="constrained",
    )
    for country in ("PRT", "POL", "JPN", "USA"):
        y1 = a.series(world, country, a.REAL, YEARS)
        y2 = [
            a.percent(a.value(world[(country, str(y))], a.PPP),
                      a.value(world[("USA", str(y))], a.PPP))
            for y in YEARS
        ]
        for ax, series in zip(axes, (y1, y2), strict=True):
            ax.plot(
                YEARS, numeric(series), label=NAMES[country], color=COLOURS[country],
                linewidth=2.2 if country in ("PRT", "POL") else 1.3,
            )
    axes[0].set(title="Real GDP per person", ylabel="1995 = 100")
    axes[1].set(title="Relative GDP per person", ylabel="Current PPP, US = 100")
    for ax in axes:
        ax.set_xlabel("Year")
        ax.set_xticks((1995, 2005, 2015, 2025))
        style(ax)
    axes[0].legend(loc="best", ncol=2, frameon=False)
    fig.suptitle("Four development trajectories")
    save(fig, "fig2_international_trajectories")


def industries(sectors: a.Panel) -> None:
    """Contrast real compensation and hourly value-added growth by industry."""
    fig, axes = plt.subplots(
        2 if PRINT else 1, 1 if PRINT else 2,
        figsize=(117 / 25.4, 6.8) if PRINT else (11.4, 5.6),
        layout="constrained",
    )
    positions = list(range(len(a.INDUSTRIES)))
    for ax, geo in zip(axes, ("PT", "PL"), strict=True):
        for offset, column, label, colour in (
            (-0.19, a.PAY, "Real compensation", "#007F86"),
            (0.19, a.PROD, "Real GVA per hour", "#C44355"),
        ):
            values = [
                a.growth(
                    a.value(sectors[(geo, "2000", industry)], column),
                    a.value(sectors[(geo, "2024", industry)], column),
                )
                for industry in a.INDUSTRIES
            ]
            ax.barh([p + offset for p in positions], numeric(values), height=0.34,
                    label=label, color=colour)
        ax.axvline(0, color="0.4", linewidth=0.7)
        ax.set_yticks(positions, [SECTORS[i] for i in a.INDUSTRIES])
        ax.invert_yaxis()
        ax.set(title=NAMES[geo], xlabel="Cumulative change, %")
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        # Place the legend outside the bars, including the long Polish support bar.
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    # Use the same horizontal scale to preserve the cross-country contrast.
    xmin = min(ax.get_xlim()[0] for ax in axes)
    xmax = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(xmin, xmax)
    fig.suptitle("Pay and productivity by industry, 2000–2024")
    save(fig, "fig3_matched_industries")


def compensation(sectors: a.Panel) -> None:
    """Show nominal euro compensation relative to Germany in one year."""
    fig, ax = plt.subplots(
        figsize=(117 / 25.4, 3.7) if PRINT else (8.5, 4.8),
        layout="constrained",
    )
    positions = list(range(len(a.INDUSTRIES)))
    for offset, geo in ((-0.19, "PT"), (0.19, "PL")):
        values = [
            a.percent(a.value(sectors[(geo, "2024", i)], a.NOM),
                      a.value(sectors[("DE", "2024", i)], a.NOM))
            for i in a.INDUSTRIES
        ]
        ax.barh([p + offset for p in positions], numeric(values), height=0.34,
                color=COLOURS[geo], label=NAMES[geo])
    ax.axvline(100, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_yticks(positions, [SECTORS[i] for i in a.INDUSTRIES])
    ax.invert_yaxis()
    ax.set(xlim=(0, 105), xlabel="Nominal compensation per employee-hour, Germany = 100",
           title="Compensation within the same industry, 2024")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, "fig4_nominal_compensation")


def main() -> None:
    """Render the four figures from the same baseline panels as output.txt."""
    configure()
    convergence(a.load_panel("eu", ("geo", "year")))
    international(a.load_panel("world", ("country", "year")))
    sectors = a.load_panel("sectors", ("geo", "year", "nace"))
    industries(sectors)
    compensation(sectors)


if __name__ == "__main__":
    main()
