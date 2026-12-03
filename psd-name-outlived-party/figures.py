"""Draw the three publication figures from the analysis results and timeline.

Run ``python psd_positions.py`` first; it writes ``.cache/results.json``.
Figures go to ``publication_figures/``. Colours are the first and fifth
slots of a validated categorical palette (blue, orange, aqua, yellow,
magenta); every series is also labelled directly, so colour never carries
identity alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

import timeline
from ches import CACHE

HERE: Final[Path] = Path(__file__).resolve().parent
OUT: Final[Path] = HERE / "publication_figures"
INK: Final[str] = "#191919"
MUTED: Final[str] = "#666666"
GRID: Final[str] = "#e4e4e4"
BAR: Final[str] = "#33475b"
SERIES: Final[dict[str, str]] = {
    "PSD": "#257de0",
    "PS": "#f47230",
    "CDS-PP": "#00b894",
    "IL": "#f2a600",
    "Chega": "#ee7fac",
}
CENTRE_RIGHT_COLOUR: Final[str] = SERIES["PSD"]
RADICAL_RIGHT_COLOUR: Final[str] = SERIES["Chega"]
DISPLAY: Final[dict[str, str]] = {"FPO": "FPÖ"}
SOURCE: Final[str] = "Source: Chapel Hill Expert Survey trend file 1999–2024 (Jolly et al.; Rovny et al. 2025)."
DPI: Final[int] = 200

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load() -> dict[str, Any]:
    """Read the analysis output written by psd_positions.py."""
    value = json.loads((CACHE / "results.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("results.json must hold an object")
    return value


def lanes(ax: Axes, names: tuple[str, ...]) -> dict[str, float]:
    """Lay out horizontal lanes top to bottom and return their y positions."""
    positions = {name: float(len(names) - i) for i, name in enumerate(names)}
    ax.set_yticks(list(positions.values()), list(positions), fontsize=10)
    ax.set_ylim(0.35, len(names) + 0.75)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return positions


# Where each short label goes, as (x, y offset from the lane, horizontal alignment).
# Labels of spans wider than WIDE years sit inside the bar.
WIDE: Final[float] = 6.0
SPAN_LABELS: Final[dict[str, tuple[float, float, str]]] = {
    "PPD": (1974.4, 0.28, "left"),
    "provisional govts\nwith PS, PCP": (1974.4, 0.24, "left"),
    "AD: with\nCDS, PPM": (1980.0, -0.24, "left"),
    "with PS": (1983.5, 0.24, "left"),
    "with CDS": (0.0, 0.24, "left"),  # x taken from the span start
    "AD: with CDS": (-1.0, 0.24, "right"),  # x taken from the span end
}
RECENT_LABELS: Final[dict[str, tuple[float, str]]] = {
    # label -> (y offset from the lane, vertical alignment)
    "foreigners law": (0.15, "bottom"),
    "local executive\n(Sintra)": (-0.15, "top"),
    "nationality law": (0.15, "bottom"),
    "social benefit,\nrevision timetable": (-0.15, "top"),
    "rental law": (0.15, "bottom"),
    "labour reform\ndefeated": (-0.15, "top"),
    "2027 budget\n(PS abstains)": (0.15, "bottom"),
    '"não é não"': (0.15, "bottom"),
    "no endorsement in\nSeguro v. Ventura": (-0.15, "top"),
    '"não é não" kept\nfor government': (0.15, "bottom"),
    "rejects a pact\nwith Chega and IL": (-0.15, "top"),
}


def figure_timeline() -> Path:
    """Fifty-two years of name, international family and government partners."""
    timeline.validate()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 9.6), gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.3})
    y = lanes(top, timeline.LANES)
    for span in timeline.SPANS:
        top.barh(
            y[span.lane], span.end - span.start, left=span.start, height=0.3, color=BAR, edgecolor="white", linewidth=2
        )
        if span.end - span.start > WIDE:
            top.text(span.start + 0.35, y[span.lane], span.label, va="center", ha="left", color="white", fontsize=8.8)
            continue
        x, dy, align = SPAN_LABELS[span.label]
        if span.label == "with CDS":
            x = span.start
        elif span.label == "AD: with CDS":
            x = span.end
        top.text(
            x, y[span.lane] + dy, span.label, ha=align, va="bottom" if dy > 0 else "top", fontsize=8.6, linespacing=0.95
        )
    texts = {"Party": [1979.5, 1993.0, 2007.5], "International family": [1976.4]}
    for event in timeline.MILESTONES:
        lane_y = y[event.lane]
        marker_y = lane_y + 0.17
        top.plot(
            event.when,
            marker_y + 0.05,
            marker="v",
            markersize=7.5,
            color=SERIES["PS"],
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=4,
        )
        text_x = texts[event.lane].pop(0)
        text_y = lane_y + 0.47
        top.annotate(
            event.label,
            xy=(event.when, marker_y + 0.12),
            xytext=(text_x, text_y),
            ha="left",
            va="center",
            fontsize=8.4,
            arrowprops={"arrowstyle": "-", "color": "#9e9e9e", "linewidth": 0.8, "shrinkA": 2, "shrinkB": 2},
        )
    top.set_xlim(1973.5, timeline.NOW + 0.5)
    top.set_xticks(range(1975, 2030, 5))
    top.set_title(
        "The PPD/PSD, 1974–2026: name, international family and partners in government",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    y2 = lanes(bottom, timeline.RECENT_LANES)
    colours = {timeline.RECENT_LANES[0]: RADICAL_RIGHT_COLOUR, timeline.RECENT_LANES[1]: SERIES["PS"]}
    for event in timeline.RECENT:
        bottom.plot(
            event.when,
            y2[event.lane],
            marker="o",
            markersize=9,
            color=colours.get(event.lane, MUTED),
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=3,
        )
        dy, va = RECENT_LABELS[event.label]
        bottom.text(event.when, y2[event.lane] + dy, event.label, ha="center", va=va, fontsize=8.4, linespacing=0.95)
    bottom.set_xlim(2023.4, timeline.NOW + 0.25)
    bottom.set_xticks([2024, 2025, 2026], ["2024", "2025", "2026"])
    bottom.set_title(
        "Since 2023: what passed with Chega, what passed or failed without it, and the leadership's line",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    fig.text(
        0.01,
        0.006,
        "Sources: government archives, Wikipedia, CVCE, Observador, RTP, DN, ECO, Renascença, "
        "idealista, Sábado, Forbes Portugal; one source per entry in timeline.py.",
        fontsize=8,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.06)
    return save(fig, "fig1_psd_timeline.png")


def figure_portugal(results: dict[str, Any]) -> Path:
    """PSD against the other parties on economics and immigration."""
    rows = results["portugal"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    panels = (
        ("lrecon", "Economic left–right (0 = left, 10 = right)", 1999),
        ("immigration", "Immigration policy (0 = against restriction, 10 = for)", 2006),
    )
    for ax, (field, title, first) in zip(axes, panels, strict=True):
        last: dict[tuple[float, float], list[str]] = {}
        for party, colour in SERIES.items():
            points = [
                (r["year"], r[field])
                for r in rows
                if r["party"] == party and r[field] is not None and r["year"] >= first
            ]
            if not points:
                continue
            xs, ys = zip(*points, strict=True)
            end = (xs[-1], round(ys[-1], 2))
            # A point that coincides with an earlier series' last point is drawn
            # smaller on top, so both colours stay visible as a ring.
            size = 7 if len(xs) > 1 else (7 if end in last else 11)
            ax.plot(
                xs,
                ys,
                color=colour,
                linewidth=2,
                marker="o",
                markersize=size,
                markeredgecolor="white",
                markeredgewidth=1.2,
                label=party,
                zorder=3 + len(last),
            )
            last.setdefault(end, []).append(party)
        for (x_end, y_end), parties in last.items():
            ax.annotate(
                ", ".join(parties),
                (x_end, y_end),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.5,
                color=INK,
                fontweight="bold" if parties == ["PSD"] else "normal",
            )
        ax.axhline(5, color="#9e9e9e", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xticks([1999, 2002, 2006, 2010, 2014, 2019, 2024])
        ax.set_xlim(1997.5 if first == 1999 else 2004.5, 2028.6)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 10)
    axes[0].set_ylabel("Mean expert placement")
    axes[0].text(1997.7, 5.15, "midpoint of the scale", fontsize=8.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Where experts place Portugal's parties, 1999–2024", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(
        0.01,
        0.005,
        SOURCE + " Seven survey waves, not annual data. IL and Chega first appear in 2024.",
        fontsize=8,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.07, right=0.98)
    return save(fig, "fig2_portugal_positions.png")


NOTES: Final[dict[str, str]] = {
    "Portugal": "laws passed with Chega, 2025–26",
    "Spain": "regional coalitions 2022–24, again 2026",
    "Sweden": "Tidö pact with SD, 2022–26",
    "Netherlands": "cabinet with PVV 2024–25",
    "Germany": "January 2025 motion passed with AfD votes",
    "Austria": "coalitions with FPÖ 2000, 2017; talks fail 2025",
}


def figure_europe(results: dict[str, Any]) -> Path:
    """Centre-right against the largest radical-right party on immigration."""
    pairs = results["pairs"]
    countries = list(dict.fromkeys(p["country"] for p in pairs))
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 6.8), sharex=True, sharey=True, gridspec_kw={"hspace": 0.38, "wspace": 0.08}
    )
    for ax, country in zip(axes.flat, countries, strict=True):
        rows = [p for p in pairs if p["country"] == country]
        xs = [p["year"] for p in rows]
        centre = [p["centre_right_immigration"] for p in rows]
        ax.plot(
            xs,
            centre,
            color=CENTRE_RIGHT_COLOUR,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.2,
            zorder=3,
            label="Main centre-right party",
        )
        ax.annotate(
            rows[-1]["centre_right"],
            (xs[-1], centre[-1]),
            xytext=(7, -2),
            textcoords="offset points",
            va="top",
            fontsize=9,
            color=INK,
        )
        radical = [
            (p["year"], p["radical_right_immigration"], p["radical_right"])
            for p in rows
            if p["radical_right_immigration"] is not None
        ]
        if radical:
            rx, ry, raw_names = zip(*radical, strict=True)
            names = tuple(DISPLAY.get(n, n) for n in raw_names)
            ax.plot(
                rx,
                ry,
                color=RADICAL_RIGHT_COLOUR,
                linewidth=2,
                marker="o",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.2,
                zorder=3,
                label="Largest radical-right party",
            )
            shown = {names[-1]}
            ax.annotate(
                names[-1],
                (rx[-1], ry[-1]),
                xytext=(7, 3),
                textcoords="offset points",
                va="bottom",
                fontsize=9,
                color=INK,
            )
            for x_, y_, name in zip(rx, ry, names, strict=True):
                if name not in shown:
                    ax.annotate(
                        name,
                        (x_, y_),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=MUTED,
                    )
                    shown.add(name)
        ax.set_title(country, loc="left", fontsize=10.5, fontweight="bold")
        ax.text(2005.2, 0.5, NOTES[country], fontsize=8.2, color=MUTED)
        ax.set_ylim(0, 11)
        ax.set_xlim(2004.5, 2029.5)
        ax.set_xticks([2006, 2010, 2014, 2019, 2024])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Immigration policy\n(10 = most restrictive)")
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(
        "The centre-right and the radical right on immigration, 2006–2024",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.005,
        SOURCE + " Radical right = the largest party CHES codes as radical right in that wave (Germany 2014: NPD).",
        fontsize=8,
        color=MUTED,
    )
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.09, right=0.98)
    return save(fig, "fig3_centre_right_radical_right.png")


def save(fig: plt.Figure, name: str) -> Path:
    """Write a PNG with fixed metadata so repeated runs give the same bytes."""
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return path


def main() -> None:
    """Draw every figure and list the files written."""
    results = load()
    for path in (figure_timeline(), figure_portugal(results), figure_europe(results)):
        print(path.relative_to(HERE))


if __name__ == "__main__":
    main()
