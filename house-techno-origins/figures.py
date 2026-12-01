"""Draw the three publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Categorical colours in a fixed order (blue, orange, aqua, yellow, magenta) plus grey for 'other', validated for
colour-vision deficiency on adjacent pairs; every coloured mark also carries a direct label or a legend entry.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
OTHER = "#9a9a9a"
INK, TEXT, MUTED, GRID, SURFACE = "#4d4d4d", "#191919", "#666666", "#e6e6e6", "#ffffff"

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
# One colour per country group, the same in every panel: the colour follows the country, never its rank.
GROUPS = [("USA", "United States", SLOTS[0]), ("NLD", "Netherlands", SLOTS[1]), ("GBR", "United Kingdom", SLOTS[2]), ("FRA", "France", SLOTS[3])]
OTHER_LABEL = "Other (Sweden, Germany, Belgium, Canada)"


def colour(code: str) -> str:
    for c, _, col in GROUPS:
        if c == code:
            return col
    return OTHER


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def fig1(res: dict) -> None:
    """Population of Detroit and Chicago, indexed to 1950, with the years the music was made."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    ax.axvspan(1977, 1988, color="#f3f3f3", zorder=0, lw=0)
    ax.text(1982.5, 103, "1977-1988: Warehouse and Paradise Garage\nopen, house and techno named", ha="center", va="top", fontsize=9, color=MUTED)
    for i, city in enumerate(["Chicago", "Detroit"]):
        d = res["cities"][city]
        ax.plot(d["years"], d["index_1950"], color=SLOTS[i], lw=2, marker="o", ms=5, zorder=3)
        ax.text(d["years"][-1] + 1.2, d["index_1950"][-1], f"{city}\n{d['population'][-1]:,} in 2020", va="center", fontsize=9.5, color=TEXT)
    ax.set_xlim(1946, 2034)
    ax.set_ylim(20, 106)
    ax.set_xticks(range(1950, 2021, 10))
    ax.set_ylabel("Population, 1950 = 100")
    title(fig, "The cities emptied out while the music was being made", "Census population within city limits, indexed to 1950")
    source(fig, "Source: US Census Bureau decennial counts as compiled in DiogoRibeiro7/data, house-techno-origins-and-earnings-2026-12-01.")
    fig.savefig(OUT / "fig1_cities.png")
    plt.close(fig)


def fig2(res: dict) -> None:
    """Production windows of the three Roland machines and the records that made them famous."""
    m = res["machines"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.03)
    rows = list(reversed(m["rows"]))
    rec_y = len(rows) + 0.2
    for rec in m["records"]:
        x = rec["year"] + 0.5
        ax.plot([x, x], [-0.5, rec_y - 0.4], color=SLOTS[1], lw=1.2, ls=(0, (3, 2)), zorder=1)
    for y, r in enumerate(rows):
        ax.barh(y, r["end"] - r["start"] + 1, left=r["start"], height=0.5, color=SLOTS[0], edgecolor=SURFACE, lw=2, zorder=3)
        ax.text(r["start"] - 0.15, y, r["model"], ha="right", va="center", fontsize=10, fontweight="bold", color=TEXT)
        ax.text(r["start"] + 0.12, y, f"${r['price']:,} new, ~{r['units'] / 1000:.0f}k made", va="center", fontsize=8.5, color=SURFACE, zorder=4)
    ax.text(1979.85, rec_y + 0.5, "Records", ha="right", va="center", fontsize=10, fontweight="bold", color=TEXT)
    levels = {
        "Model 500, No UFO's": 0.0,
        "Phuture, Acid Tracks": 0.0,
        "Rhythim Is Rhythim, Strings of Life": 0.55,
        "Techno! The New Dance Sound of Detroit": 1.1,
    }
    left_labels = {"Model 500, No UFO's"}
    for rec in m["records"]:
        x = rec["year"] + 0.5
        yy = rec_y + levels[rec["name"]]
        ax.plot([x], [yy], marker="D", ms=7, color=SLOTS[1], mec=SURFACE, mew=1.5, zorder=5)
        left = rec["name"] in left_labels
        ax.text(
            x - 0.2 if left else x + 0.2, yy, f"{rec['name']} ({rec['year']})", va="center", ha="right" if left else "left", fontsize=8.5, color=TEXT
        )
    ax.set_yticks([])
    ax.set_xlim(1978.0, 1993.2)
    ax.set_ylim(-0.7, rec_y + 1.5)
    ax.set_xticks(range(1980, 1991))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    title(
        fig,
        "Roland had stopped making them before the records that made them famous",
        "Years in production of three Roland machines (bars) and release years of four landmark records (diamonds)",
    )
    source(
        fig,
        "Source: Roland; Wikipedia (TR-808, TB-303, TR-909); release years as cited in the article. Data: DiogoRibeiro7/data, house-techno-origins-and-earnings-2026-12-01.",
    )
    fig.savefig(OUT / "fig2_machines.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Forbes' top ten by country of the act, and the DJ Mag number one by country."""
    f, d = res["forbes"], res["djmag"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.18})
    fig.subplots_adjust(top=0.82, bottom=0.2)
    years = f["years"]
    bottom = [0.0] * len(years)
    order = [g[0] for g in GROUPS] + ["OTHER"]
    stacks: dict[str, list[float]] = {k: [0.0] * len(years) for k in order}
    for c, vals in f["by_country"].items():
        key = c if c in {g[0] for g in GROUPS} else "OTHER"
        stacks[key] = [s + v for s, v in zip(stacks[key], vals, strict=True)]
    for key in order:
        col = OTHER if key == "OTHER" else colour(key)
        a.bar(years, stacks[key], bottom=bottom, width=0.72, color=col, edgecolor=SURFACE, lw=1.5, zorder=3)
        bottom = [x + y for x, y in zip(bottom, stacks[key], strict=True)]
    for yr, t in zip(years, f["totals"], strict=True):
        a.text(yr, t + 4, f"{t:g}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    a.set_ylabel("Top-ten earnings, USD million (pre-tax)")
    a.set_ylim(0, 330)
    a.set_xticks(years)
    a.set_title("Forbes' ten highest-paid DJs, 2012-2019", loc="left", fontsize=10.5, color=TEXT)

    b.grid(False)
    for i, (yr, c) in enumerate(zip(d["years"], d["countries"], strict=True)):
        row, col = divmod(i, 10)
        b.add_patch(plt.Rectangle((col, -row), 0.92, 0.86, color=colour(c), lw=0))
        b.text(col + 0.46, -row + 0.58, str(yr), ha="center", va="center", fontsize=7.5, color=TEXT)
        b.text(col + 0.46, -row + 0.26, c, ha="center", va="center", fontsize=7.5, fontweight="bold", color=TEXT)
    b.set_xlim(-0.1, 10)
    b.set_ylim(-2.25, 1.0)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("DJ Mag Top 100 number one, 1997-2026", loc="left", fontsize=10.5, color=TEXT)

    handles = [Patch(color=col, label=lab) for _, lab, col in GROUPS] + [Patch(color=OTHER, label=OTHER_LABEL)]
    fig.legend(handles=handles, loc="lower left", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.0, 0.03))
    title(
        fig,
        "The money and the votes went elsewhere",
        "No founding-generation figure from Chicago, New York or Detroit appears in either list; no American has topped the DJ Mag poll",
    )
    source(
        fig,
        "Source: Forbes 'Electronic Cash Kings' as reproduced in the press; DJ Mag. Data: DiogoRibeiro7/data, house-techno-origins-and-earnings-2026-12-01.",
        gap=0.95,
    )
    fig.savefig(OUT / "fig3_who_earns.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)


if __name__ == "__main__":
    main()
