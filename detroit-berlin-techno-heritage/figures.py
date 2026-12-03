"""Draw the three publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Two categorical colours in fixed order, blue for Germany and Berlin and orange for Detroit, the same in every
figure, plus grey for anything else; validated for colour-vision deficiency as a pair. Every coloured mark also
carries a direct label or a legend entry, and the recognition figure separates its two kinds of act by fill,
not by colour.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
BERLIN, DETROIT, OTHER = "#257de0", "#f47230", "#9a9a9a"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)

# Short labels for the recognition timeline, keyed by the date column of recognition_timeline.csv.
LABELS = {
    "2005": "VAT 7%, techno event",
    "2016-09-06": "Berghain VAT 7%",
    "2017-12": "€1m noise fund",
    "2019-02": "club study",
    "2020-04": "€30m grants*",
    "2020-10-29": "VAT 7%, club nights",
    "2021-05": "Bundestag motion",
    "2024-03-13": "heritage list",
    "2026-08-07": "club study",
    "2016": "honour",
    "2016-05-23": "Techno Week",
    "2017-05": "Techno Week",
    "2017-07": "honours",
    "2023-02": "313 Day",
    "2025-02-04": "MSU exhibition",
    "2025-05": "web page",
    "2026-05-18": "Techno Week",
}


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def decimal_year(date: str) -> float:
    parts = [int(p) for p in date.split("-")]
    if len(parts) == 1:
        return parts[0] + 0.5
    if len(parts) == 2:
        return parts[0] + (parts[1] - 0.5) / 12
    return parts[0] + (parts[1] - 1) / 12 + (parts[2] - 1) / 365


def fig1(res: dict) -> None:
    """Love Parade attendance as listed, with Detroit's population at the latest census."""
    lp = res["love_parade"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    for y, city, a in zip(lp["years"], lp["city"], lp["attendance"], strict=True):
        if a is None:
            ax.text(y, 0.03, "cancelled", rotation=90, ha="center", va="bottom", fontsize=8, color=MUTED)
            continue
        ax.bar(y, a / 1e6, width=0.72, color=BERLIN if city == "Berlin" else OTHER, edgecolor=SURFACE, linewidth=1.0, zorder=2)
    # Detroit's population at the last census on or before each year: a step line in people, the bars' unit.
    xs, ys = [], []
    for y, p in zip(lp["years"], lp["detroit_latest_census"], strict=True):
        xs += [y - 0.5, y + 0.5]
        ys += [p / 1e6, p / 1e6]
    ax.plot(xs, ys, color=DETROIT, lw=2, zorder=3)
    ax.text(1988.75, 0.04, "150 people\n(1989)", ha="left", va="bottom", fontsize=8.5, color=TEXT)
    peak = lp["years"].index(1999)
    ax.text(1999, lp["attendance"][peak] / 1e6 + 0.04, "1.5 million\n(1999)", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.text(2008.5, 1.72, "Ruhr area", ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.set_xlim(1988.3, 2010.7)
    ax.set_ylim(0, 1.95)
    ax.set_xticks(range(1989, 2011, 3))
    ax.set_ylabel("people, millions")
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            Patch(color=BERLIN, label="Love Parade in Berlin"),
            Patch(color=OTHER, label="Love Parade in the Ruhr area"),
            Line2D([], [], color=DETROIT, lw=2, label="Detroit's population at the latest census"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.86),
        frameon=False,
        fontsize=9,
    )
    title(
        fig,
        "Love Parade attendance as listed, 1989-2010, against Detroit's population",
        "Crowd per edition, mostly organisers' figures for a free event without gates, and the population of Detroit",
    )
    source(
        fig,
        "Sources: Love Parade attendance as listed by Wikipedia (1989 and 1999 cross-checked with German History in Documents and Images);\nDetroit: US census, city limits. Compilation: DiogoRibeiro7/data, detroit-berlin-techno-heritage-2026-12-02.",
        gap=0.72,
    )
    fig.savefig(OUT / "fig1_love_parade.png", facecolor=SURFACE)
    plt.close(fig)


def fig2(res: dict) -> None:
    """Guests in Berlin accommodation, with the gaps of the published table left visible."""
    g = res["berlin_guests"]
    years, guests = g["years"], [v / 1e6 for v in g["guests"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    run = [i for i, y in enumerate(years) if y >= 2016]
    early = [i for i, y in enumerate(years) if y < 2016]
    ax.plot([years[i] for i in early + run[:1]], [guests[i] for i in early + run[:1]], color=BERLIN, lw=1.5, ls=(0, (2, 3)), zorder=2)
    ax.plot([years[i] for i in run], [guests[i] for i in run], color=BERLIN, lw=2, zorder=3)
    ax.scatter(years, guests, s=36, color=BERLIN, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.text(1996, guests[0] + 0.6, "1996\n3.3 million", ha="center", va="bottom", fontsize=9, color=TEXT)
    i19, i20, i24 = years.index(2019), years.index(2020), years.index(2024)
    ax.text(2018.6, guests[i19] + 0.5, "2019\n14.0 million", ha="right", va="bottom", fontsize=9, color=TEXT)
    ax.text(2020.4, guests[i20] - 0.2, "2020: pandemic,\n-65% on 2019", ha="left", va="top", fontsize=9, color=TEXT)
    ax.plot([2024, 2024], [guests[i24] + 0.35, 14.55], color=MUTED, lw=0.8, zorder=1)
    ax.text(2024, 14.7, "2024: techno culture\non the heritage list", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.text(2009, 4.6, "dotted: no figures published\nfor the years in between", ha="center", va="top", fontsize=8.5, color=MUTED)
    ax.set_xlim(1994, 2027)
    ax.set_ylim(0, 16.5)
    ax.set_ylabel("guests, millions")
    ax.grid(axis="x", visible=False)
    title(fig, "Guests in Berlin accommodation, 1996-2025", "Millions a year; the Senate's table gives 1996, 2006 and every year from 2016")
    source(
        fig,
        "Source: Senate of Berlin, Tourismus in Zahlen, from Amt für Statistik Berlin-Brandenburg.\nCompilation: DiogoRibeiro7/data, detroit-berlin-techno-heritage-2026-12-02.",
        gap=0.72,
    )
    fig.savefig(OUT / "fig2_berlin_guests.png", facecolor=SURFACE)
    plt.close(fig)


def fig3(res: dict) -> None:
    """Public acts recognising or funding techno, by year, filled when they cut a tax rate or committed money."""
    acts = res["recognition"]
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(top=0.83, bottom=0.17)
    rows = {"Germany/Berlin": 1.2, "Detroit": 0.0}
    colours = {"Germany/Berlin": BERLIN, "Detroit": DETROIT}
    levels = [0.17, -0.17, 0.31, -0.31, 0.45, -0.45]
    ax.set_ylim(-0.62, 1.82)
    ax.set_xlim(2003.5, 2027.8)
    renderer = fig.canvas.get_renderer()
    placed = []
    for side, base in rows.items():
        side_acts = sorted((a for a in acts if a["side"] == side), key=lambda a: decimal_year(a["date"]))
        ax.axhline(base, color=GRID, lw=1.2, zorder=1)
        for a in side_acts:
            x = decimal_year(a["date"])
            col = colours[side]
            ax.scatter(x, base, s=90, color=col if a["binding"] else SURFACE, edgecolor=col, linewidth=2, zorder=3)
            # First level whose label box clears every label already drawn.
            for dy in levels:
                t = ax.text(x, base + dy, LABELS[a["date"]], ha="center", va="bottom" if dy > 0 else "top", fontsize=8.6, color=TEXT)
                box = t.get_window_extent(renderer).expanded(1.06, 1.15)
                if not any(box.overlaps(b) for b in placed):
                    placed.append(box)
                    ax.plot([x, x], [base, base + dy * 0.85], color=GRID, lw=0.8, zorder=2)
                    break
                t.remove()
    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.tick_params(axis="y", length=0, labelsize=10.5, colors=TEXT)
    ax.set_xticks(range(2005, 2027, 3))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markersize=9,
                markerfacecolor=MUTED,
                markeredgecolor=MUTED,
                label="cut a tax rate by ruling, or committed public money",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markersize=9,
                markerfacecolor=SURFACE,
                markeredgecolor=MUTED,
                markeredgewidth=2,
                label="proclamation, honour, study, exhibition, motion or listing",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    title(
        fig,
        "Public acts recognising techno: Germany and Berlin against Detroit, 2005-2026",
        "Each dot is one documented act. Germany: 5 of 9 changed a tax rate or committed money. Detroit: 0 of 8",
    )
    source(
        fig,
        "* Open to all private cultural businesses, clubs included. Acts by courts, parliaments, governments, a city council, mayors and a state university.\nSource: author's documented list (not a census), DiogoRibeiro7/data, detroit-berlin-techno-heritage-2026-12-02, with a URL for every act.",
        gap=0.98,
    )
    fig.savefig(OUT / "fig3_recognition.png", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)


if __name__ == "__main__":
    main()
