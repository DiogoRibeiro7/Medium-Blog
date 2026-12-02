"""Draw the five publication figures from results/results.json and data/timeline.csv (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours follow the entity in every figure: blue for hotels and for the island's population, orange for the
Matutes group (its hotel company Fiesta and the clubs it owns or co-owns), gold for apartments, grey for
other or combined groups. Every coloured mark carries a direct label or a legend entry. No dual axes: where
two measures share a figure they sit in separate panels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
BLUE, ORANGE, GOLD, GREY, PALE = "#257de0", "#f47230", "#f2a600", "#9a9a9a", "#bcd7f5"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SOURCE = "Compilation: DiogoRibeiro7/data, ibiza-tourism-clubs-history-2026-12-02."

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


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def fig1(res: dict) -> None:
    """Island population: implied census counts 1900-1978 and official points 1981-2025, marker by source type."""
    p = res["population"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    ax.plot(p["implied_years"], [v / 1e3 for v in p["implied"]], color=BLUE, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, zorder=3)
    marks = {"census_de_derecho": "s", "padron": "^", "ine_annual_census": "D"}
    for pt in p["points"]:
        ax.plot(pt["year"], pt["population"] / 1e3, ls="none", marker=marks[pt["type"]], ms=8, color=BLUE, mec=SURFACE, mew=1.5, zorder=4)
    ax.axvline(1966.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1967.3, 150, "July 1966: the airport\nopens to international flights", fontsize=9, color=TEXT, va="top")
    first = p["implied"][0]
    ax.text(1900, first / 1e3 + 9, f"{first:,}\n(1900)", ha="center", va="bottom", fontsize=9, color=TEXT)
    i60 = p["implied_years"].index(1960)
    ax.text(1960, p["implied"][i60] / 1e3 - 10, f"{p['implied'][i60]:,}\n(1960)", ha="center", va="top", fontsize=9, color=TEXT)
    last = p["points"][-1]
    ax.text(
        last["year"] - 1.5, last["population"] / 1e3 + 4, f"{last['population']:,}\n({last['year']})", ha="right", va="bottom", fontsize=9, color=TEXT
    )
    ax.set_xlim(1893, 2031)
    ax.set_ylim(0, 185)
    ax.set_ylabel("residents, thousands")
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, lw=2, marker="o", ms=6, mec=SURFACE, label="census or register, implied from Ibiza town's share"),
            Line2D([], [], color=BLUE, ls="none", marker="s", ms=7, mec=SURFACE, label="census, resident population"),
            Line2D([], [], color=BLUE, ls="none", marker="^", ms=7, mec=SURFACE, label="municipal register"),
            Line2D([], [], color=BLUE, ls="none", marker="D", ms=7, mec=SURFACE, label="INE annual census"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    title(
        fig,
        "Population of the island of Ibiza, 1900-2025",
        "Flat for sixty years, then almost five times larger. Marker shape shows the kind of count, which changes over time",
    )
    source(
        fig,
        "Sources: 1900-1978 Ibiza town and its share of the island, table by Rosa Vallès in Vilà Valentí and Vallès (1979); 1981 and 2001 INE census\n"
        "via Cardona (2017); 2016 and 2023 municipal register; 2023-2025 INE via the island press. " + SOURCE,
        gap=0.72,
    )
    fig.savefig(OUT / "fig1_population.png", facecolor=SURFACE)
    plt.close(fig)


def fig2(res: dict) -> None:
    """Tourist beds by type (left) and the share of hotel beds held by Fiesta and by the five largest firms (right)."""
    b, c = res["beds"], res["concentration"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.28})
    fig.subplots_adjust(top=0.82, bottom=0.14)
    years = b["years"]
    bottom = [0.0] * len(years)
    for key, colour, label in (
        ("hotels", BLUE, "hotels"),
        ("apartments", GOLD, "apartments"),
        ("inns_and_guest_houses", GREY, "inns and guest houses"),
    ):
        vals = [v / 1e3 for v in b[key]]
        ax.bar(years, vals, width=3.6, bottom=bottom, color=colour, edgecolor=SURFACE, linewidth=1.0, label=label, zorder=2)
        bottom = [x + y for x, y in zip(bottom, vals, strict=True)]
    for y, tot in zip(years, bottom, strict=True):
        ax.text(y, tot + 1.2, f"{tot * 1e3:,.0f}", ha="center", va="bottom", fontsize=8.2, color=TEXT)
    ax.set_xticks(years)
    ax.set_ylim(0, 98)
    ax.set_ylabel("beds, thousands")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Beds in tourist lodgings", loc="left", fontsize=10.5, color=TEXT)

    bx.plot(c["years"], c["c5"], color=GREY, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5)
    bx.plot(c["years"], c["fiesta"], color=ORANGE, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5)
    bx.text(2001, c["c5"][-1], "five largest\nfirms", fontsize=9, color=TEXT, va="center")
    bx.text(2001, c["fiesta"][-1], "Fiesta\n(Matutes)", fontsize=9, color=TEXT, va="center")
    bx.set_xlim(1967, 2011)
    bx.set_xticks(c["years"][::2])
    bx.set_ylim(0, 50)
    bx.set_ylabel("share of hotel beds, %")
    bx.grid(axis="x", visible=False)
    bx.set_title("Who held the hotel beds", loc="left", fontsize=10.5, color=TEXT)
    title(
        fig,
        "Tourist lodgings in Ibiza and Formentera, 1960-2000",
        "From one hotel and 604 beds in 1960 to 85,880 beds in 2000, with the Matutes group first in every year",
    )
    source(
        fig,
        "Source: Cirer Costa (2010), Cuadernos de Turismo 26, Tables 1 and 2. Beds are computed as the paper's lodgings times its average beds\n"
        "per lodging. Shares are of hotel beds. Fiesta is the Matutes group's hotel company, now Palladium Hotel Group. " + SOURCE,
        gap=0.72,
    )
    fig.savefig(OUT / "fig2_beds_and_owners.png", facecolor=SURFACE)
    plt.close(fig)


def fig3(res: dict) -> None:
    """Airport passengers, 2000-2025."""
    a = res["airport"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    colours = [PALE if y in (2020, 2021) else BLUE for y in a["years"]]
    ax.bar(a["years"], [v / 1e6 for v in a["passengers"]], width=0.72, color=colours, edgecolor=SURFACE, linewidth=1.0, zorder=2)
    v = dict(zip(a["years"], a["passengers"], strict=True))
    for y, dx in ((2000, 0.0), (2009, -0.15), (2020, -0.15), (2025, 0.0)):
        ax.text(y + dx, v[y] / 1e6 + 0.15, f"{v[y] / 1e6:.2f}m", ha="center", va="bottom", fontsize=8.2, color=TEXT)
    ax.text(2020.5, v[2021] / 1e6 + 0.15, "pandemic", ha="center", va="bottom", fontsize=8.6, color=MUTED)
    ax.annotate(
        "2016: +14.5%, Space's last season,\ntourist tax from 1 July",
        xy=(2016, v[2016] / 1e6 + 0.1),
        xytext=(2009.6, 9.4),
        fontsize=8.6,
        color=TEXT,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax.set_xlim(1999.2, 2025.8)
    ax.set_ylim(0, 11.2)
    ax.set_xticks(range(2000, 2026, 5))
    ax.set_ylabel("passengers, millions")
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "Passengers at Ibiza airport, 2000-2025",
        "Flat through the 2000s, up 78% from 2009 to 2019, back to the 2019 level in 2022 and a record 9.14 million in 2025",
    )
    source(
        fig,
        "Source: Aena, 2000-2024 as tabulated by es.wikipedia, 2025 from Aena's annual press release. Arrivals and departures, residents included.\n"
        + SOURCE,
        gap=0.72,
    )
    fig.savefig(OUT / "fig3_airport.png", facecolor=SURFACE)
    plt.close(fig)


def fig4() -> None:
    """Lifelines of the big rooms, coloured by whether the Matutes group owns or co-owns them."""
    tl = pd.read_csv(HERE / "data" / "timeline.csv")

    def year(subject: str, event: str) -> int:
        return int(tl.loc[(tl.subject == subject) & (tl.event == event), "year"].iloc[0])

    end = 2026
    rows = [
        ("Pacha", [(year("Pacha Ibiza", "opened"), end, BLUE, "Pacha")], [(year("Pacha Group", "sold"), "sold")]),
        ("Amnesia", [(year("Amnesia", "opened"), end, BLUE, "Amnesia")], [(1987, "1987: the London DJs")]),
        (
            "Ku site",
            [
                (year("Ku", "opened"), year("Privilege", "renamed"), BLUE, "Ku"),
                (year("Privilege", "renamed"), year("Privilege", "closed") + 1, BLUE, "Privilege"),
                (year("[UNVRS]", "opened"), end, ORANGE, "[UNVRS]"),
            ],
            [],
        ),
        (
            "Space site",
            [
                (year("Space", "opened"), year("Space", "closed") + 1, BLUE, "Space"),
                (year("Hi Ibiza", "opened"), end, ORANGE, "Hï"),
            ],
            [],
        ),
        ("DC10", [(year("DC10", "residency"), end, BLUE, "Circoloco")], [(year("DC10", "closed"), "licence closure")]),
        ("Ushuaïa", [(year("Ushuaia Ibiza Beach Hotel", "opened"), end, ORANGE, "Ushuaïa")], []),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 4.9))
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.13)
    for i, (name, segs, marks) in enumerate(rows):
        yy = len(rows) - i
        for start, stop, colour, label in segs:
            ax.barh(yy, stop - start, left=start, height=0.5, color=colour, edgecolor=SURFACE, linewidth=1.0, zorder=2)
            if stop - start >= 4:
                ax.text(start + 0.5, yy, label, va="center", ha="left", fontsize=8.8, color=SURFACE, fontweight="bold", zorder=3)
            else:
                ax.text(stop + 0.4, yy, label, va="center", ha="left", fontsize=8.8, color=TEXT, zorder=3)
        if name == "Ku site":
            ax.barh(yy, 5, left=2020, height=0.5, color=SURFACE, edgecolor=GREY, hatch="////", linewidth=0.8, zorder=2)
            ax.text(2022.5, yy + 0.42, "dark", ha="center", va="bottom", fontsize=8, color=MUTED)
        for x, label in marks:
            ax.plot(x + 0.5, yy, marker="v", ms=7, color=TEXT, zorder=4, ls="none")
            ax.text(x + 0.5, yy + 0.36, label, ha="center", va="bottom", fontsize=8, color=TEXT)
    pacha_sales = tl.loc[(tl.subject == "Pacha Group") & (tl.event == "sold"), "year"].tolist()
    for x in pacha_sales[1:]:
        ax.plot(x + 0.5, len(rows), marker="v", ms=7, color=TEXT, zorder=4, ls="none")
        ax.text(x + 0.5, len(rows) + 0.36, "sold", ha="center", va="bottom", fontsize=8, color=TEXT)
    policy = tl.loc[tl.event == "policy"]
    for _, r in policy.loc[policy.year >= 1990].iterrows():
        ax.plot(r.year + 0.5, 0, marker="D", ms=6, color=GREY, ls="none", zorder=3)
    labels = {1999: "UNESCO\nlisting", 2016: "tourist\ntax", 2020: "West End\ndecree"}
    for x, lab in labels.items():
        ax.text(x + 0.5, -0.32, lab, ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_yticks(list(range(len(rows), 0, -1)) + [0])
    ax.set_yticklabels([r[0] for r in rows] + ["public measures"])
    ax.set_xlim(1971, 2030)
    ax.set_ylim(-1.1, len(rows) + 0.9)
    ax.set_xticks(range(1975, 2030, 5))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Patch(color=BLUE, label="other owners and operators"),
            Patch(color=ORANGE, label="owned or co-owned by the Matutes family"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, -0.08),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    title(
        fig,
        "The big rooms of Ibiza, 1973-2025",
        "Two of the oldest sites changed hands after closing and reopened under the Ushuaïa group of the Matutes family",
    )
    source(
        fig,
        "Sources: one per event in timeline.csv (Wikipedia, DJ Mag, Resident Advisor, Ibiza Spotlight, venue pages, Balearic government). " + SOURCE,
        gap=1.05,
    )
    fig.savefig(OUT / "fig4_rooms_and_owners.png", facecolor=SURFACE)
    plt.close(fig)


def fig5(res: dict) -> None:
    """Club ticket revenue in current and 2025 euros (left) and events per venue (right)."""
    t = res["tickets"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    fig.subplots_adjust(top=0.82, bottom=0.14)
    xs = list(range(len(t["years"])))
    ax.bar([x - 0.19 for x in xs], t["nominal"], width=0.36, color=PALE, edgecolor=SURFACE, linewidth=1.0, label="euros of each year", zorder=2)
    ax.bar([x + 0.19 for x in xs], t["real_2025"], width=0.36, color=BLUE, edgecolor=SURFACE, linewidth=1.0, label="2025 euros", zorder=2)
    for x, n, r in zip(xs, t["nominal"], t["real_2025"], strict=True):
        ax.text(x - 0.19, n + 2, f"{n:.0f}", ha="center", va="bottom", fontsize=8.2, color=TEXT)
        ax.text(x + 0.19, r + 2, f"{r:.0f}", ha="center", va="bottom", fontsize=8.2, color=TEXT)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(y) for y in t["years"]])
    ax.set_ylim(0, 185)
    ax.set_ylabel("ticket revenue, EUR million")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Ticket revenue, all clubs", loc="left", fontsize=10.5, color=TEXT)

    bx.plot(t["events_years"], t["events"], color=GREY, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5)
    for y, e in zip(t["events_years"], t["events"], strict=True):
        bx.text(y, e + 2.2, str(e), ha="center", va="bottom", fontsize=8.6, color=TEXT)
    bx.set_xlim(2018.4, 2025.6)
    bx.set_xticks(t["events_years"])
    bx.set_ylim(100, 160)
    bx.set_ylabel("events per venue, season average")
    bx.grid(axis="x", visible=False)
    bx.text(2021, 104, "2020-2022 not reported", ha="center", fontsize=8.5, color=MUTED)
    bx.set_title("Nights on sale per club", loc="left", fontsize=10.5, color=TEXT)
    title(
        fig,
        "Ibiza club ticketing, 2019-2025",
        "Revenue doubled in euros and rose 65% after inflation, while the average club sold fewer nights each year after 2023",
    )
    source(
        fig,
        "Sources: IMS Business Reports 2023-2026 (MIDiA Research), tickets only, VIP and drinks excluded, via press coverage. Deflator: Eurostat\n"
        "HICP all items, Spain, annual average (registry snapshot eurostat-services-relative-prices). " + SOURCE,
        gap=0.72,
    )
    fig.savefig(OUT / "fig5_club_tickets.png", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)
    fig4()
    fig5(res)


if __name__ == "__main__":
    main()
