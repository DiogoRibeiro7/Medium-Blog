"""Draw the four publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours follow the entity in every figure: blue for the measured series and the dated events, orange for the
rave decade (1993-2001) and for the people who were in their twenties during it, grey for the revival
(2016-2025) and for the people in their twenties during it. Every coloured mark or band carries a direct label.
No dual axes: the level and the share of the population aged 20-29 sit in separate panels.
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
EUROSTAT = (
    "Source: Eurostat, demo_gind and demo_pjangroup (Portugal), snapshot in DiogoRibeiro7/data, eurostat-portugal-births-age-groups-2026-12-02."
)
MUSIC = "Compilation: DiogoRibeiro7/data, portugal-electronic-music-1990s-2026-12-02, one source per row."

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
    """Live births 1960-2025 with the two birth cohorts the article compares and their yearly averages."""
    b = res["births"]
    years, vals = b["years"], [v / 1e3 for v in b["values"]]
    rave, rev = b["cohorts"]["rave"], b["cohorts"]["revival"]
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    ax.axvspan(rave["from"] - 0.5, rave["to"] + 0.5, color=ORANGE, alpha=0.13, lw=0, zorder=0)
    ax.axvspan(rev["from"] - 0.5, rev["to"] + 0.5, color=GREY, alpha=0.18, lw=0, zorder=0)
    ax.plot(years, vals, color=BLUE, lw=2, zorder=3)
    ax.hlines(rave["mean"] / 1e3, rave["from"] - 0.5, rave["to"] + 0.5, color=ORANGE, lw=2, ls=(0, (4, 2)), zorder=2)
    ax.hlines(rev["mean"] / 1e3, rev["from"] - 0.5, rev["to"] + 0.5, color=GREY, lw=2, ls=(0, (4, 2)), zorder=2)
    ax.text(
        (rave["from"] + rave["to"]) / 2,
        125,
        f"born {rave['from']}-{rave['to']}\nin their twenties in the rave decade\n{rave['mean']:,.0f} births a year",
        ha="center",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    ax.text(
        (rev["from"] + rev["to"]) / 2,
        170,
        f"born {rev['from']}-{rev['to']}\nin their twenties in the revival\n{rev['mean']:,.0f} births a year",
        ha="center",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    peak = max(range(len(vals)), key=vals.__getitem__)
    ax.plot(years[peak], vals[peak], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
    ax.text(years[peak] - 0.8, vals[peak] + 3, f"{b['values'][peak]:,}\n({years[peak]})", ha="right", va="bottom", fontsize=9, color=TEXT)
    low = min(range(len(vals)), key=vals.__getitem__)
    ax.plot(years[low], vals[low], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
    ax.text(years[low], vals[low] - 6, f"{b['values'][low]:,} ({years[low]})", ha="center", va="top", fontsize=9, color=TEXT)
    ax.set_xlim(1958, 2027)
    ax.set_ylim(55, 240)
    ax.set_ylabel("live births, thousands")
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "Live births in Portugal, 1960-2025",
        "The people who were in their twenties during the rave decade came from cohorts 60% larger than the revival's",
    )
    source(fig, EUROSTAT)
    fig.savefig(OUT / "fig1_births.png")
    plt.close(fig)


def fig2(res: dict) -> None:
    """Population aged 20-29: level (top) and share of the population (bottom), with the 2022 break marked."""
    t = res["twenties"]
    years, level, share = t["years"], [v / 1e3 for v in t["level"]], t["share"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
    fig.subplots_adjust(top=0.87, bottom=0.10)
    for ax in (a1, a2):
        ax.axvspan(1992.5, 2001.5, color=ORANGE, alpha=0.13, lw=0, zorder=0)
        ax.axvspan(2015.5, 2025.5, color=GREY, alpha=0.18, lw=0, zorder=0)
        ax.axvline(t["break_year"] - 0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.grid(axis="x", visible=False)
    pre = [i for i, y in enumerate(years) if y < t["break_year"]]
    post = [i for i, y in enumerate(years) if y >= t["break_year"]]
    for ax, s in ((a1, level), (a2, share)):
        ax.plot([years[i] for i in pre], [s[i] for i in pre], color=BLUE, lw=2, zorder=3)
        ax.plot([years[i] for i in post], [s[i] for i in post], color=BLUE, lw=2, zorder=3, marker="o", ms=4, mec=SURFACE, mew=1)
    a1.text(1997, 1720, "rave decade\n1993-2001", ha="center", va="top", fontsize=9, color=TEXT)
    a1.text(2021.2, 1720, "revival\n2016-2025", ha="right", va="top", fontsize=9, color=TEXT)
    a1.text(t["break_year"] - 0.2, 1500, "break in\nseries,\n2022", ha="left", va="center", fontsize=8.5, color=MUTED)
    ip = years.index(t["peak_year"])
    a1.plot(years[ip], level[ip], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
    a1.text(years[ip] + 1.2, level[ip] + 10, f"{t['level'][ip]:,} ({years[ip]})", ha="left", va="bottom", fontsize=9, color=TEXT)
    il = years.index(t["low_year"])
    a1.plot(years[il], level[il], "o", color=BLUE, ms=6, mec=SURFACE, mew=1.5, zorder=4)
    a1.text(years[il] - 0.6, level[il] - 22, f"{t['level'][il]:,} ({years[il]})", ha="right", va="top", fontsize=9, color=TEXT)
    a1.set_ylim(950, 1740)
    a1.set_ylabel("people aged 20-29,\nthousands")
    smax = max(range(len(share)), key=share.__getitem__)
    a2.text(years[smax], share[smax] + 0.25, f"{share[smax]:.1f}% ({years[smax]})", ha="center", va="bottom", fontsize=9, color=TEXT)
    a2.text(years[il] - 0.6, share[il] - 0.3, f"{share[il]:.1f}% ({years[il]})", ha="right", va="top", fontsize=9, color=TEXT)
    a2.text(years[-1] + 0.6, share[-1], f"{share[-1]:.1f}%", ha="left", va="center", fontsize=9, color=TEXT)
    a2.set_ylim(9, 17.2)
    a2.set_ylabel("share of the\npopulation, %")
    a2.set_xlim(1958, 2028)
    title(
        fig,
        "Portugal's population aged 20-29 on 1 January, 1960-2025",
        "The rave decade fell on the plateau of the largest generation of young adults the country has counted",
    )
    source(fig, EUROSTAT + " Dots from 2022 are after the break.", gap=0.55)
    fig.savefig(OUT / "fig2_population_20_29.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Population by five-year age band, 1995 and 2025, with the birth years 1960-1974 picked out in both."""
    p = res["profile"]
    bands = [b.replace("Y", "") for b in p["bands"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(top=0.84, bottom=0.12)
    for ax, key, cohort, year in ((axes[0], "y1995", p["cohort_1995"], 1995), (axes[1], "y2025", p["cohort_2025"], 2025)):
        vals = [v / 1e3 for v in p[key]]
        colours = [ORANGE if b in cohort else PALE for b in p["bands"]]
        ax.barh(range(len(bands)), vals, color=colours, height=0.78, edgecolor=SURFACE, linewidth=2)
        for i, (b, v) in enumerate(zip(p["bands"], p[key], strict=True)):
            ax.text(v / 1e3 + 10, i, f"{v / 1e3:,.0f}", va="center", ha="left", fontsize=8.5, color=TEXT if b in cohort else MUTED)
        total = sum(v for b, v in zip(p["bands"], p[key], strict=True) if b in cohort)
        ax.set_title(f"1 January {year}", loc="left", fontsize=11, color=TEXT, fontweight="bold")
        mid = sum(p["bands"].index(b) for b in cohort) / len(cohort)
        ax.text(15, mid, f"born 1960-1974: {total:,} people", va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold")
        ax.set_xlim(0, 960)
        ax.set_xlabel("people, thousands")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(bands)), bands)
    axes[0].set_ylabel("age band")
    title(
        fig,
        "Population of Portugal by age band, 1995 and 2025",
        "The birth years that filled the raves (orange) are as numerous at 50-64 as they were at 20-34",
    )
    source(fig, EUROSTAT + " The comparison crosses the 2022 break.")
    fig.savefig(OUT / "fig3_age_profile.png")
    plt.close(fig)


ROWS = {
    "club": 3,
    "policy": 3,
    "rave": 2,
    "festival": 2,
    "label": 1,
    "record": 1,
    "chart": 1,
    "press": 1,
    "dj": 1,
    "revival": 0,
}
ROW_NAMES = ["revival: label,\ncompilations, film", "label, records,\npress, charts", "raves and\nfestivals", "clubs"]
# (subject, year) -> (label, dx in years, dy in rows, ha)
LABELS = {
    ("Frágil", 1982): ("Frágil", 0, 0.22, "center"),
    ("Alcântara-Mar", 1987): ("Alcântara-Mar", -0.4, -0.24, "right"),
    ("Kremlin", 1988): ("Kremlin", 0, 0.22, "center"),
    ("Lux Frágil", 1998): ("Lux", 0, 0.22, "center"),
    ("Amnésia (Francelos)", 2003): ("Amnésia\ndemolished", 0, -0.24, "center"),
    ("Kremlin", 2011): ("Kremlin\ncloses", 0, 0.22, "center"),
    ("Planeta Manas", 2025): ("Planeta Manas\ncloses", 0, -0.24, "center"),
    ("Rave On", 1993): ("Rave On,\nCoimbra", -0.4, 0.22, "right"),
    ("Castelo de Santa Maria da Feira", 1994): ("Santa Maria\nda Feira", 0, 0.55, "center"),
    ("Castelo de Montemor-o-Velho", 1995): ("Montemor", 0.3, 0.22, "left"),
    ("Boom Festival", 1997): ("Boom", 0.3, 0.55, "left"),
    ("DJ Vibe", 1983): ("DJ Vibe's\nfirst gig", 0, -0.24, "center"),
    ("Kaos Records", 1992): ("Kaos\nfounded", -0.4, -0.24, "right"),
    ("So Get Up", 1994): ("So Get Up,\nNew York", 0, -0.62, "center"),
    ("Muzik", 1995): ("Muzik: a new\nparadise", 0.4, -0.24, "left"),
    ("Touch Me", 2001): ("Touch Me,\nUK No. 1", 0, -0.62, "center"),
    ("Paraíso", 2016): ("Paraíso\nlabel", 0, 0.22, "center"),
    ("Rave Tuga Vol. I", 2019): ("Rave Tuga", 0, -0.24, "center"),
    ("Paraíso (film)", 2025): ("Paraíso film:\npremiere, cinemas,\nAmsterdam", 0, 0.22, "center"),
}


def fig4(res: dict) -> None:
    """Dated timeline of the scene and its revival, one row per kind of event, with the two periods shaded."""
    tl = res["timeline"]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.16)
    ax.axvspan(1992.5, 2001.5, color=ORANGE, alpha=0.13, lw=0, zorder=0)
    ax.axvspan(2015.5, 2026.5, color=GREY, alpha=0.18, lw=0, zorder=0)
    ax.text(1997, 3.78, "rave decade, 1993-2001", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.text(2021, 3.78, "revival, 2016-2026", ha="center", va="bottom", fontsize=9, color=TEXT)
    labelled: set[tuple[str, int]] = set()
    for e in tl:
        y = ROWS[e["category"]]
        x = e["year"] + (int(e["date"][5:7]) - 0.5) / 12 if e["date"] else e["year"] + 0.5
        ax.plot(x, y, "o", color=BLUE, ms=7, mec=SURFACE, mew=1.5, zorder=3)
        lab = LABELS.get((e["subject"], e["year"]))
        if lab and (e["subject"], e["year"]) not in labelled:
            labelled.add((e["subject"], e["year"]))
            text, dx, dy, ha = lab
            ax.text(x + dx, y + dy, text, ha=ha, va="bottom" if dy > 0 else "top", fontsize=8.5, color=TEXT, linespacing=1.05)
    ax.set_yticks(range(4), ROW_NAMES)
    ax.set_ylim(-0.6, 4.05)
    ax.set_xlim(1980, 2028)
    ax.set_xticks(range(1980, 2030, 5))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    title(
        fig,
        "Portuguese electronic dance music: the dated record, 1982-2026",
        "A dense decade of clubs, raves and records, fifteen quiet years, then a revival that documents the decade",
    )
    source(fig, MUSIC + " A documented list, not a census of events.", gap=0.55)
    fig.savefig(OUT / "fig4_timeline.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)
    fig4(res)


if __name__ == "__main__":
    main()
