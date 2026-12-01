"""Draw the seven publication figures into publication_figures/.

    python figures.py     # reads the pinned inputs again through analysis.py

Colours: three steps of blue for the three programme periods (lighter = older), orange for the five southern
countries in the scatter plots, grey for the other member states.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analysis as a
import panel as p

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SRC_COH = "European Commission, Cohesion Open Data Platform"

INK = "#1f2933"
SUB = "#52606d"
GREY = "#9aa5b1"
LIGHT = "#cbd2d9"
PALE = "#e4e7eb"
ORANGE = "#c76f1c"
PERIOD_COLOUR = {"2007-13": "#a9c4e8", "2014-20": "#5b8fd1", "2021-27": "#1f4e8c"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.dpi": 150,
    }
)


def finish(fig, name: str, title: str, subtitle: str, source: str, top: float = 0.945) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, top, subtitle, ha="left", va="top", fontsize=9.5, color=SUB)
    fig.text(0.01, -0.02, f"Source: {source}. Calculations: Diogo Ribeiro.", ha="left", va="top", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALE, lw=0.8)
    ax.set_axisbelow(True)


def curve(code: str, period: str):
    ab = p.absorption(period)[code]
    start = p.PERIODS[period]
    years = [y for y in ab.index if y <= p.LAST_FULL_YEAR and y - start <= 9]
    return np.array([y - start for y in years]), ab.loc[years].to_numpy()


# Figure 1 ------------------------------------------------------------------------------------------------------------
def fig1() -> None:
    fig, ax = plt.subplots(figsize=(9, 5.6))
    nudge = {"2007-13": 2.2, "2014-20": -2.2, "2021-27": 0.0}
    for period, col in PERIOD_COLOUR.items():
        x, y = curve("EU", period)
        ax.plot(x, y, color=col, lw=2.4, marker="o", ms=4.5, solid_capstyle="round")
        ax.text(x[-1] + 0.15, y[-1] + nudge[period], f"{period}: {y[-1]:.0f}%", va="center", fontsize=9, color=INK)
    ytd = p.absorption("2021-27")["EU"][2026]
    ax.scatter([5], [ytd], s=40, facecolor="white", edgecolor=PERIOD_COLOUR["2021-27"], linewidth=1.8, zorder=3)
    ax.text(5.15, ytd, f"2026 to date: {ytd:.0f}%", va="center", fontsize=8.5, color=SUB)
    ax.axvline(a.AGE, color=GREY, lw=0.8, ls=(0, (2, 2)))
    ax.text(a.AGE + 0.05, 92, "age 4: end of 2011, 2018, 2025", fontsize=8, color=SUB)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 10))
    ax.set_xlabel("Years since the first year of the programme period")
    ax.set_ylabel("EU interim payments, % of the planned EU amount")
    grid(ax)
    finish(fig, "fig1_three_periods", "Cohesion funds paid out, by year of the programme period, EU27",
           "Each period started slower than the one before. The 2021-27 programmes had 10% paid after five years, half the pace\nof 2014-20, although the fiscal rules were suspended from 2020 to 2023.", SRC_COH)  # fmt: skip


# Figure 2 ------------------------------------------------------------------------------------------------------------
def fig2() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    for ax, code in zip(axes.ravel(), [*p.SOUTH, "EU"], strict=True):
        for period, col in PERIOD_COLOUR.items():
            if code == "HR" and period == "2007-13":
                continue
            x, y = curve(code, period)
            ax.plot(x, y, color=col, lw=2, solid_capstyle="round")
        ytd = p.absorption("2021-27")[code][2026]
        ax.scatter([5], [ytd], s=26, facecolor="white", edgecolor=PERIOD_COLOUR["2021-27"], linewidth=1.5, zorder=3)
        ax.axvline(a.AGE, color=GREY, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(a.name(code) + (" (all 27)" if code == "EU" else ""), fontsize=10, color=INK, loc="left")
        grid(ax)
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].set_xticks(range(0, 10, 2))
    for period, col in PERIOD_COLOUR.items():
        axes[0, 0].plot([], [], color=col, lw=2, label=period)
    axes[0, 0].scatter([], [], s=26, facecolor="white", edgecolor=PERIOD_COLOUR["2021-27"], linewidth=1.5, label="2021-27, 2026 to date")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.supxlabel("Years since the first year of the programme period", fontsize=9, color=SUB, y=0.0)
    fig.supylabel("EU interim payments, % of planned", fontsize=9, color=SUB, x=0.0)
    fig.subplots_adjust(top=0.85)
    finish(fig, "fig2_southern_five", "Cohesion funds paid out in the five southern recipients, three programme periods",
           "Ranked by the share paid after five years, Portugal fell from 6th to 22nd of 27 between 2014-20 and 2021-27 and Spain\nfrom 21st to last, while Greece and Croatia moved up. Croatia joined in 2013 and has no 2007-13 curve.", SRC_COH)  # fmt: skip


# Figure 3 ------------------------------------------------------------------------------------------------------------
# Label offsets (dx, dy, alignment) per panel, placed by hand so labels do not cover points.
OFF3 = [
    {"LU": (0.5, 0.3, "left"), "FI": (0.5, -0.9, "left"), "RO": (0.6, -0.3, "left"), "CZ": (0.5, 0.4, "left"), "IE": (0.5, 0.3, "left"),
     "SE": (0.5, -0.9, "left"), "BG": (0.5, 0.3, "left"), "IT": (0.5, 0.3, "left"), "PT": (0.5, 0.3, "left"), "EL": (0.5, 0.3, "left"),
     "ES": (0.5, 0.3, "left")},
    {"LU": (0.0, -1.3, "center"), "FI": (0.0, 0.7, "center"), "RO": (0.5, -0.9, "left"), "CZ": (0.5, 0.3, "left"), "IE": (0.5, 0.3, "left"),
     "SE": (0.5, -0.9, "left"), "IT": (-0.5, -1.0, "right"), "PT": (0.5, 0.3, "left"), "EL": (0.0, 0.9, "center"), "ES": (0.5, 0.3, "left"),
     "HR": (0.5, 0.3, "left")},
]  # fmt: skip


def fig3() -> None:
    w = a.wide(a.positions())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    for k, (ax, (xa, ya)) in enumerate(zip(axes, (("2007-13", "2014-20"), ("2014-20", "2021-27")), strict=True)):
        d = w[[xa, ya]].dropna()
        lim = (-23, 17)
        ax.plot(lim, lim, color=LIGHT, lw=1, zorder=1)
        ax.axhline(0, color=GREY, lw=0.7)
        ax.axvline(0, color=GREY, lw=0.7)
        for c, r in d.iterrows():
            south = c in p.SOUTH
            ax.scatter(r[xa], r[ya], s=46 if south else 30, color=ORANGE if south else GREY, edgecolor="white", linewidth=1, zorder=3)
            if c in OFF3[k]:
                dx, dy, ha = OFF3[k][c]
                ax.text(r[xa] + dx, r[ya] + dy, a.name(c), fontsize=8, color=INK, ha=ha)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel(f"{xa}: points from the country mean")
        ax.set_ylabel(f"{ya}: points from the country mean")
        ax.set_title(f"r = {d[xa].corr(d[ya]):.2f}, {len(d)} countries", fontsize=9.5, color=INK, loc="left")
        ax.set_aspect("equal")
        grid(ax, "both")
    finish(fig, "fig3_persistence", "The same countries tend to be slow in consecutive programme periods",
           "Distance from the unweighted mean of the member states in the share paid at age 4. Points above the grey diagonal\nimproved their position.", SRC_COH)  # fmt: skip


# Figure 4 ------------------------------------------------------------------------------------------------------------
def fig4() -> None:
    d = a.panel_frame()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True)
    for ax, (x, others, label) in zip(axes, (("ge", ["debt", "pressure"], "Government effectiveness (WGI), net of debt,\nrules pressure and period"),
                                             ("debt", ["ge", "pressure"], "Government debt, % of GDP, net of effectiveness,\nrules pressure and period")), strict=True):  # fmt: skip
        xr, yr = a.partial_residuals(d, x, others)
        south = np.array([k.split()[0] in p.SOUTH for k in xr.index])
        ax.scatter(xr[~south], yr[~south], s=26, color=GREY, edgecolor="white", linewidth=0.8, zorder=2)
        ax.scatter(xr[south], yr[south], s=40, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
        slope = (xr * yr).sum() / (xr * xr).sum()
        xs = np.array([xr.min(), xr.max()])
        ax.plot(xs, slope * xs, color=INK, lw=1.4)
        ax.axhline(0, color=GREY, lw=0.7)
        ax.set_xlabel(label, fontsize=9)
        grid(ax, "both")
    axes[0].set_ylabel("Share paid at age 4, points from the mean,\nnet of the other variables")
    axes[0].scatter([], [], s=40, color=ORANGE, label="Italy, Spain, Portugal, Greece, Croatia")
    axes[0].scatter([], [], s=26, color=GREY, label="Other member states")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    finish(fig, "fig4_capacity_or_fiscal_space", "Absorption against administrative capacity and against debt, 80 country-periods",
           "Each point is a member state in one programme period, with the other variables held fixed. Effectiveness has a clear slope,\ndebt a weak one that its uncertainty cannot tell from zero.", SRC_COH + ", World Bank WGI, AMECO")  # fmt: skip


# Figure 5 ------------------------------------------------------------------------------------------------------------
def fig5() -> None:
    s14 = p.selection_spending("2014-20").loc[2018]
    s21 = p.selection_spending("2021-27").loc[202512]
    order = [*p.SOUTH, "EU"]
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, col, label in zip(axes, ["selected", "spent"], ["Cost of projects selected", "Expenditure declared"], strict=True):
        for off, (period, s) in zip((0.19, -0.19), (("2014-20", s14), ("2021-27", s21)), strict=True):
            vals = s.loc[order, col].to_numpy()
            ax.barh(y + off, vals, height=0.36, color=PERIOD_COLOUR[period], label=f"{period}, end of {2018 if period == '2014-20' else 2025}")
            for yi, v in zip(y + off, vals, strict=True):
                ax.text(v + 1, yi, f"{v:.0f}", va="center", fontsize=7.5, color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 100)
        grid(ax, "x")
    axes[0].set_yticks(y, [a.name(c) + (" (all 27)" if c == "EU" else "") for c in order])
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.subplots_adjust(top=0.86)
    fig.supxlabel("% of the planned total, EU and national money, at age 4 of the period", fontsize=9, color=SUB, y=0.0)
    finish(fig, "fig5_selection_and_spending", "Projects selected and expenditure declared at the same age, 2014-20 and 2021-27",
           "Selecting projects needs no cash. Portugal and Italy fell behind on selection as well as on spending.", SRC_COH)  # fmt: skip


# Figure 6 ------------------------------------------------------------------------------------------------------------
LAB6 = {"HU", "PL", "DK", "FR", "RO", "BG"}
BELOW6 = {("ge", "PT"), ("ge", "HU"), ("size", "HU")}


def fig6() -> None:
    r = a.rrf_frame()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), sharey=True)
    for ax, x, label in zip(
        axes, ["size", "ge"], ["RRF grant allocation, % of 2021 GDP", "Government effectiveness (WGI), 2019-2021 average"], strict=True
    ):
        for c, row in r.iterrows():
            south = c in p.SOUTH
            ax.scatter(row[x], row["used"], s=46 if south else 30, color=ORANGE if south else GREY, edgecolor="white", linewidth=1, zorder=3)
            if south or c in LAB6:
                below = (x, c) in BELOW6
                ax.text(row[x], row["used"] + (-4.2 if below else 2.2), a.name(c), fontsize=7.5, color=INK, ha="center")
        ax.set_xlabel(label)
        grid(ax, "both")
    axes[0].set_ylabel("RRF grant expenditure to end-2025, % of allocation")
    axes[0].set_ylim(20, 102)
    finish(fig, "fig6_rrf_spending", "RRF grant money spent by the end of 2025, against plan size and against administrative capacity",
           "The countries with the largest plans relative to their economy are also those with weaker administrations, so the two\ncannot be told apart. Debt does not predict RRF spending.", "Eurostat (gov_rrf_fa, gov_rrf_use), World Bank WGI, AMECO")  # fmt: skip


# Figure 7 ------------------------------------------------------------------------------------------------------------
LAB7 = {"RO", "LV", "BG", "SK", "CZ", "LU", "PL"}


def fig7() -> None:
    r = a.rrf_frame()
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.axhline(0, color=GREY, lw=0.8)
    for c, row in r.iterrows():
        south = c in p.SOUTH
        ax.scatter(row["size"], row["change"], s=50 if south else 32, color=ORANGE if south else GREY, edgecolor="white", linewidth=1, zorder=3)
        if south or c in LAB7:
            dy = -1.1 if c == "IT" else 0.5
            ax.text(row["size"] + 0.15, row["change"] + dy, a.name(c), fontsize=8, color=INK)
    ax.set_xlabel("RRF grant allocation, % of 2021 GDP")
    ax.set_ylabel("Change in cohesion position at age 4,\n2021-27 minus 2014-20, points")
    grid(ax, "both")
    finish(fig, "fig7_crowding", "Did large recovery plans slow cohesion spending?",
           "Change in each country's distance from the mean share paid at age 4. Spain and Portugal fell back, but Greece, Croatia,\nRomania and Latvia, with plans as large, moved forward.", "Eurostat, European Commission Cohesion Open Data Platform, AMECO")  # fmt: skip


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
        print(f"drew {f.__name__}")


if __name__ == "__main__":
    main()
