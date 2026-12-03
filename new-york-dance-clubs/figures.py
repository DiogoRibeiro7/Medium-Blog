"""Draw the three publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours follow the entity: orange for megaclubs, blue for DJ clubs and for the New York series, gold (hatched) for
parties that move between venues, grey for the U.S. comparison and for the Giuliani years (1994-2001) as a band.
The cause of each closing is a marker shape, so it never rests on colour alone. No dual axes: the closings sit in
their own strip under the murder and rent panels.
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
BLUE, ORANGE, GOLD, GREY, PALE = "#257de0", "#f47230", "#f2a600", "#9a9a9a", "#bcd7f5"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
KIND = {"megaclub": ORANGE, "dj_club": BLUE, "party": GOLD}
KIND_LABEL = {"megaclub": "megaclub", "dj_club": "DJ club", "party": "party (moves between venues)"}
CAUSE_MARKER = {"policing_licensing": "X", "real_estate": "s", "business_other": "o"}
CAUSE_LABEL = {
    "policing_licensing": "policing or licensing",
    "real_estate": "lease, sale or conversion",
    "business_other": "rent arrears, business or not given",
}
GIULIANI = (1994, 2001)
CLUBS = "Compilation: DiogoRibeiro7/data, new-york-dance-clubs-1977-2018-2026-12-03, one source per row."
NYPD = "Source: NYPD historical murder table (press release, 5 January 2018), transcribed in DiogoRibeiro7/data."
BLS = "Source: BLS CPI-U, rent of primary residence (New York-Newark-Jersey City and U.S.) and all items, via DiogoRibeiro7/data."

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
        "hatch.color": "#8a6400",
        "hatch.linewidth": 0.8,
    }
)


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def giuliani(ax, label_y: float | None = None) -> None:
    ax.axvspan(GIULIANI[0] - 0.5, GIULIANI[1] + 0.5, color=GREY, alpha=0.16, lw=0, zorder=0)
    if label_y is not None:
        ax.text(sum(GIULIANI) / 2, label_y, "Giuliani years\n1994-2001", ha="center", va="top", fontsize=9, color=TEXT)


def fig1(res: dict) -> None:
    """Venue and party lifetimes, one bar per run, with the cause of each closing as the end marker."""
    rows = sorted(res["venues"], key=lambda r: (r["opened"], r["name"]))
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.02)
    giuliani(ax)
    ax.text(sum(GIULIANI) / 2, -1.05, "Giuliani years", ha="center", va="center", fontsize=9, color=TEXT)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        end = r["closed"] if r["closed"] is not None else r["last_documented"]
        hatch = "////" if r["kind"] == "party" else None
        ax.barh(
            y,
            end - r["opened"] + 0.6,
            left=r["opened"] - 0.3,
            height=0.62,
            color=KIND[r["kind"]],
            edgecolor=SURFACE,
            linewidth=0,
            hatch=hatch,
            zorder=2,
        )
        if r["kind"] == "party":
            tail = 2026 if r["closed"] is None else r["last_documented"]
            start = r["last_documented"] if r["closed"] is None else r["closed"]
            ax.plot([start + 0.3, tail], [y, y], color="#8a6400", lw=1.6, ls=(0, (2, 2)), zorder=2)
            note = "documented to 2009, later reunions" if r["closed"] is None else "weekly to 2002, periodic to 2016"
            ax.text(tail + 0.5, y, note, va="center", ha="left", fontsize=8.5, color=MUTED)
        if r["closed"] is not None and r["cause_primary"] in CAUSE_MARKER:
            ax.plot(r["closed"] + 0.3, y, marker=CAUSE_MARKER[r["cause_primary"]], ms=9, color=TEXT, mec=SURFACE, mew=1.2, zorder=4)
        name = f"{r['name']} {r['opened']}-{r['closed'] if r['closed'] is not None else ''}".rstrip("-")
        if r["kind"] == "party":
            name = f"{r['name']} {r['opened']}-"
        ax.text(r["opened"] - 0.8, y, name, va="center", ha="right", fontsize=9, color=TEXT)
    ax.set_yticks([])
    ax.set_xlim(1960, 2034)
    ax.set_ylim(-1.6, len(rows) - 0.4)
    ax.set_xticks(range(1975, 2030, 5))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=KIND[k], hatch="////" if k == "party" else None, label=KIND_LABEL[k]) for k in KIND]
    handles += [Line2D([], [], marker=CAUSE_MARKER[c], ls="", color=TEXT, ms=8, label=f"closed: {CAUSE_LABEL[c]}") for c in CAUSE_MARKER]
    ax.legend(handles=handles, loc="upper right", fontsize=8.5, frameon=False, ncol=1, bbox_to_anchor=(1.0, 1.0))
    title(
        fig,
        "Sixteen New York venues and parties, 1977-2018",
        "Most of the megaclubs closed by 2001. The parties that moved from room to room outlasted the rooms",
    )
    source(fig, CLUBS + " A selection named in the essay, not a census.", gap=0.5)
    fig.savefig(OUT / "fig1_venues.png")
    plt.close(fig)


def closings_strip(ax, res: dict, causes: tuple[str, ...], note: str, x0: float) -> None:
    """A staircase of closing years, one row per closing whose primary or secondary cause is in `causes`."""
    giuliani(ax)
    rows = []
    for r in res["venues"]:
        if r["closed"] is None:
            continue
        cause = r["cause_primary"] if r["cause_primary"] in causes else (r["cause_secondary"] if r["cause_secondary"] in causes else None)
        if cause is not None:
            rows.append((r["closed"], r["name"], r["kind"], cause))
    rows.sort()
    for y, (year, name, kind, cause) in enumerate(rows):
        ax.plot(year, y, marker=CAUSE_MARKER[cause], ms=8, color=KIND[kind], mec=TEXT, mew=0.8, ls="", zorder=3)
        ax.text(year + 0.6, y, f"{name} ({year})", va="center", ha="left", fontsize=8.5, color=TEXT)
    ax.text(x0, len(rows) - 0.6, note, fontsize=8.5, color=MUTED, ha="left", va="center")
    ax.set_ylim(-0.8, len(rows) - 0.1)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def fig2(res: dict) -> None:
    """Murders in New York City, 1980-2017, with the closings that involved policing or licensing underneath."""
    m = res["murders"]
    years, vals = m["years"], m["values"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.4], "hspace": 0.08})
    fig.subplots_adjust(top=0.86, bottom=0.11)
    giuliani(a1, label_y=2480)
    a1.plot(years, vals, color=BLUE, lw=2, zorder=3)
    for y, dx, ha, va, dy in (
        (1990, 0.6, "left", "bottom", 30),
        (1993, 0.4, "left", "bottom", 40),
        (1997, 0.6, "left", "bottom", 30),
        (2001, 0.6, "left", "bottom", 30),
    ):
        v = vals[years.index(y)]
        a1.plot(y, v, "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
        a1.text(y + dx, v + dy, f"{v:,} ({y})", ha=ha, va=va, fontsize=9, color=TEXT)
    a1.plot([1997, 1997], [0, 2150], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    a1.text(1997.3, 1650, "1997: Nightclub\nEnforcement\nTask Force", ha="left", va="top", fontsize=8.5, color=MUTED)
    a1.set_ylim(0, 2550)
    a1.set_ylabel("murders a year")
    a1.grid(axis="x", visible=False)
    closings_strip(a2, res, ("policing_licensing",), "closings that involved policing or licensing", 1979.5)
    a2.set_xlim(1979, 2018)
    title(
        fig,
        "Murders in New York City, 1980-2017, and the club closings that involved the police",
        "Murders had fallen by two thirds from their 1990 peak before the city set up its nightclub task force",
    )
    source(fig, NYPD, gap=0.5)
    fig.savefig(OUT / "fig2_murders.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Real rent of primary residence, New York metro and U.S., 1984-2025, with the closings tied to real estate."""
    r = res["rents"]
    years = r["years"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.4], "hspace": 0.08})
    fig.subplots_adjust(top=0.86, bottom=0.11)
    giuliani(a1, label_y=146)
    a1.axhline(100, color=MUTED, lw=0.8, zorder=1)
    a1.plot(years, r["real_ny"], color=BLUE, lw=2.2, zorder=3)
    a1.plot(years, r["real_us"], color=GREY, lw=2, zorder=3)
    a1.text(years[-1] + 0.5, r["real_ny"][-1] + 1.5, "New York\nmetro area", ha="left", va="bottom", fontsize=9, color=TEXT)
    a1.text(years[-1] + 0.5, r["real_us"][-1] - 1.5, "U.S.", ha="left", va="top", fontsize=9, color=TEXT)
    for y, label, dx, ha in ((2005, "2005: West Chelsea\nrezoning", -0.3, "right"), (2009, "2009: High Line\nopens", 0.3, "left")):
        a1.axvline(y, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        a1.text(y + dx, 87, label, ha=ha, va="bottom", fontsize=8.5, color=MUTED)
    i01, i09 = years.index(2001), years.index(2009)
    a1.plot([2001, 2009], [r["real_ny"][i01], r["real_ny"][i09]], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
    a1.text(2001 - 0.5, r["real_ny"][i01] + 2, f"{r['real_ny'][i01]:.0f}", ha="right", va="bottom", fontsize=9, color=TEXT)
    a1.text(2009 + 0.6, r["real_ny"][i09] - 1, f"{r['real_ny'][i09]:.0f}", ha="left", va="top", fontsize=9, color=TEXT)
    a1.set_ylim(84, 148)
    a1.set_ylabel(f"real rent index, {r['base_year']} = 100")
    a1.grid(axis="x", visible=False)
    closings_strip(a2, res, ("real_estate",), "closings tied to a lease, a sale or a conversion", 1983.5)
    a2.set_xlim(1983, 2029)
    title(
        fig,
        "Rent of primary residence in real terms, New York metro area and U.S., 1984-2025",
        "Flat through the 1990s, New York rents rose 19% in real terms between 2001 and 2009, almost three times the U.S. rise",
    )
    source(fig, BLS + " Annual means, deflated by the all-items CPI-U.", gap=0.5)
    fig.savefig(OUT / "fig3_rents.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)


if __name__ == "__main__":
    main()
