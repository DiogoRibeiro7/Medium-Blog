"""Draw the two publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Figure 1 is one series, AIDS deaths in San Francisco by year, so it has no legend and its milestones are written on
the chart. Figure 2 stacks three panels on one time axis (real rents, Ellis Act eviction notices, the population of
Burning Man) instead of putting measures of different scale on a second y-axis. Blue is San Francisco throughout,
grey the U.S. comparison, and gold the desert.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
BLUE, ORANGE, GOLD, GREY, PALE = "#257de0", "#f47230", "#f2a600", "#9a9a9a", "#bcd7f5"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BOOMS = ((1995, 2001, "dot-com boom"), (2010, 2019, "2010s tech boom"))
SFDPH = (
    "Source: San Francisco Department of Public Health, preliminary HIV surveillance annual report 2025, Table 10, "
    "via DiogoRibeiro7/data. Deaths from any cause\namong residents diagnosed with AIDS, by year of death. 2025 is incomplete."
)
FIG2_SOURCE = (
    "Sources: BLS CPI-U, rent of primary residence (San Francisco-Oakland-Hayward and U.S.) and all items, annual means, "
    "deflated by the all-items CPI-U.\nSan Francisco Rent Board annual eviction reports and Budget and Legislative Analyst "
    "(2013), Ellis Act notices by Rent Board year (March to February).\n2017-18 and 2018-19 not available. Burning Man "
    "population from the event table of the Wikipedia article, estimates before the late 1990s. All via DiogoRibeiro7/data."
)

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
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", va="top", transform=fig.transFigure)


def fig1(res: dict) -> None:
    """AIDS deaths in San Francisco by year, 1980-2025, with four milestones."""
    a = res["aids"]
    years, deaths = a["years"], a["deaths"]
    d = dict(zip(years, deaths, strict=True))
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    fig.subplots_adjust(top=0.84, bottom=0.17)
    ax.bar(years, deaths, width=0.8, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    notes = (
        # year, label x, label y, text, horizontal alignment
        (1982, 1979.4, 1100, "1982: Patrick\nCowley dies, one\nof 32 that year", "left"),
        (1988, 1979.4, 1720, "1988: Sylvester dies,\none of 1,038 deaths", "left"),
        (1992, 1993.0, 1720, "1992: the peak, 1,639\ndeaths, about 31 a week", "left"),
        (1996, 1996.7, 1150, "1996: protease inhibitors,\ndeaths fall 71% from 1995 to 1997", "left"),
    )
    for y, tx, ty, label, ha in notes:
        top = ty - 25 if abs(tx - y) < 1 or y in (1982, 1988) else ty + 60
        ax.plot([y, y], [d[y] + 25, top], color=MUTED, lw=0.9, zorder=2)
        if y in (1992, 1996):
            ax.plot([y, tx - 0.15], [top, top], color=MUTED, lw=0.9, zorder=2)
        ax.text(tx, ty, label, ha=ha, va="bottom", fontsize=9, color=TEXT)
    ax.set_xlim(1979, 2026)
    ax.set_ylim(0, 2050)
    ax.set_ylabel("deaths per year")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "Deaths among San Franciscans diagnosed with AIDS, 1980-2025",
        "15,153 deaths between 1981 and 1996, two thirds of all the deaths the city has recorded since",
    )
    source(fig, SFDPH, gap=0.45)
    fig.savefig(OUT / "fig1_aids_deaths.png")
    plt.close(fig)


def booms(ax, label_y: float | None = None) -> None:
    for a, z, label in BOOMS:
        ax.axvspan(a - 0.5, z + 0.5, color=GREY, alpha=0.13, lw=0, zorder=0)
        if label_y is not None:
            ax.text((a + z) / 2, label_y, label, ha="center", va="top", fontsize=9, color=TEXT)


def fig2(res: dict) -> None:
    """Real rents, Ellis Act notices and the Burning Man population on one time axis, 1984-2025."""
    r, e, b = res["rents"], res["ellis"], res["burning_man"]
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(9.5, 9.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.5, 1.5], "hspace": 0.22})
    fig.subplots_adjust(top=0.90, bottom=0.12)
    years = r["years"]

    booms(a1, label_y=171)
    a1.axhline(100, color=MUTED, lw=0.8, zorder=1)
    a1.plot(years, r["real_sf"], color=BLUE, lw=2.2, zorder=3)
    a1.plot(years, r["real_us"], color=GREY, lw=2, zorder=3)
    a1.text(years[-1] + 0.6, r["real_sf"][-1] + 1, "San Francisco-\nOakland-Hayward", ha="left", va="bottom", fontsize=9, color=TEXT)
    a1.text(years[-1] + 0.6, r["real_us"][-1] - 1, "U.S.", ha="left", va="top", fontsize=9, color=TEXT)
    for y, dy, va in ((2001, 2.5, "bottom"), (2019, 2.5, "bottom")):
        i = years.index(y)
        a1.plot([y], [r["real_sf"][i]], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
        a1.text(y, r["real_sf"][i] + dy, f"{r['real_sf'][i]:.0f}", ha="center", va=va, fontsize=9, color=TEXT)
    a1.set_ylim(85, 175)
    a1.set_ylabel(f"real rent, {r['base_year']} = 100")
    a1.set_title("Rent of primary residence in real terms", loc="left", fontsize=10.5, color=TEXT, pad=4)
    a1.grid(axis="x", visible=False)

    booms(a2)
    xs = [y - 0.5 for y, v in zip(e["end_years"], e["notices"], strict=True) if v is not None]
    vs = [v for v in e["notices"] if v is not None]
    a2.bar(xs, vs, width=0.8, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    for y, v in zip(e["end_years"], e["notices"], strict=True):
        if v is None:
            a2.text(y - 0.5, 8, "n/a", ha="center", va="bottom", fontsize=7.5, color=MUTED, rotation=90)
    i_peak = vs.index(max(vs))
    a2.text(xs[i_peak], vs[i_peak] + 12, f"{vs[i_peak]} in 1999-2000", ha="center", va="bottom", fontsize=9, color=TEXT)
    i_7 = e["labels"].index("1997-98")
    a2.text(xs[0] - 0.6, 22, f"{e['notices'][i_7]} in\n1997-98", ha="right", va="bottom", fontsize=8.5, color=TEXT)
    i_216 = e["labels"].index("2013-14")
    a2.text(e["end_years"][i_216] - 0.5, 228, "216 in 2013-14", ha="center", va="bottom", fontsize=9, color=TEXT)
    a2.set_ylim(0, 450)
    a2.set_ylabel("notices per year")
    a2.set_title("Ellis Act eviction notices, San Francisco Rent Board", loc="left", fontsize=10.5, color=TEXT, pad=4)
    a2.grid(axis="x", visible=False)

    booms(a3)
    a3.bar(b["years"], [p / 1000 for p in b["population"]], width=0.8, color=GOLD, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    pop = dict(zip(b["years"], b["population"], strict=True))
    for y, label, ha in (
        (1991, "250 in 1991,\nfirst year in\nthe desert only", "right"),
        (1996, "8,000\nin 1996", "right"),
        (2019, "78,850\nin 2019", "center"),
    ):
        dx = -0.7 if ha == "right" else 0
        a3.text(y + dx, pop[y] / 1000 + (3 if ha == "center" else 1.5), label, ha=ha, va="bottom", fontsize=8.5, color=TEXT)
    a3.set_ylim(0, 100)
    a3.set_ylabel("thousand people")
    a3.set_title("Population of Burning Man (Baker Beach until 1989, then the Nevada desert)", loc="left", fontsize=10.5, color=TEXT, pad=4)
    a3.grid(axis="x", visible=False)
    a3.set_xlim(1983, 2030)
    a3.set_xticks(range(1985, 2030, 5))

    title(
        fig,
        "The two technology booms in San Francisco, and where the dancing went, 1984-2025",
        "Real rents rose 28% in 1995-2001 against 5% for the U.S., and Ellis Act notices went from 7 to 384 a year",
    )
    source(fig, FIG2_SOURCE, gap=0.45)
    fig.savefig(OUT / "fig2_rents_evictions_desert.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)


if __name__ == "__main__":
    main()
