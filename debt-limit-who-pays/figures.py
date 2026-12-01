"""Draw the eight publication figures into publication_figures/.

    python figures.py     # reads the pinned inputs again through analysis.py

Colours: orange for the euro programme countries (and every country without a currency of its own), blue for the
countries with their own currency, greys for context. Every country is also named on the chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as a
import panel as p

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SRC_AMECO = "European Commission, AMECO (autumn 2026)"
SRC_SILC = "Eurostat, EU-SILC (ilc_di01, ilc_di03, ilc_li22b) and HICP"
SRC_LFS = "Eurostat, EU-LFS (lfsa_urgaed)"

INK = "#1f2933"
SUB = "#52606d"
GREY = "#9aa5b1"
LIGHT = "#cbd2d9"
PALE = "#e4e7eb"
BLUE = "#2f6db3"
ORANGE = "#c76f1c"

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


def colour(geo: str) -> str:
    return ORANGE if geo in p.EURO_GROUP else BLUE


def finish(fig, name: str, title: str, subtitle: str, source: str, top: float = 0.945) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, top, subtitle, ha="left", va="top", fontsize=9.5, color=SUB)
    fig.text(0.01, -0.02, f"Source: {source}. Calculations: Diogo Ribeiro.", ha="left", va="top", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALE, lw=0.8)
    ax.set_axisbelow(True)


def spread(values: list[float], gap: float) -> list[float]:
    """Move label positions apart so that neighbours are at least ``gap`` apart, keeping their order."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (np.array(values)[order] - pos).mean()
    pos = pos + shift
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def group_legend(ax, loc="lower left"):
    ax.plot([], [], color=ORANGE, lw=2, label="Euro programme country")
    ax.plot([], [], color=BLUE, lw=2, label="Own currency")
    ax.legend(loc=loc, frameon=False, fontsize=8.5)


def lines(ax, frame, years, gap):
    last = years[-1]
    series = {g: frame.loc[years[0] : last, g].dropna() for g in p.EIGHT}
    ends = {g: s.iloc[-1] for g, s in series.items()}
    pos = dict(zip(ends, spread(list(ends.values()), gap), strict=True))
    for g, s in series.items():
        ax.plot(s.index, s.values, color=colour(g), lw=2, solid_capstyle="round")
        note = "" if s.index[-1] == last else f" ({s.index[-1]})"
        ax.text(last + 0.3, pos[g], f"{a.name(g)} {ends[g]:.0f}{note}", va="center", fontsize=8.5, color=INK)
    ax.axhline(100, color=GREY, lw=0.8)
    ax.set_xlim(years[0], last + 4.2)
    ax.set_xticks(range(years[0], last + 1, 2))
    ax.spines["bottom"].set_bounds(years[0], last)
    grid(ax)


# Figure 1 ------------------------------------------------------------------------------------------------------------
def fig1() -> None:
    frame = {g: 100 * p.ameco(a.iso(g), "gdp_real") / p.ameco(a.iso(g), "gdp_real")[a.BASE] for g in p.EIGHT}
    frame = pd.DataFrame(frame)
    frame.loc[2015:, "IE"] = np.nan
    fig, ax = plt.subplots(figsize=(9, 5.6))
    lines(ax, frame, list(range(2005, 2020)), gap=2.6)
    ax.set_ylabel("Real GDP, 2007 = 100")
    group_legend(ax)
    finish(fig, "fig1_output", "Real GDP, 2007 = 100", "Euro programme countries fell further and took longer to regain their 2007 level, which Greece had not done by 2019.\nIrish GDP after 2014 is inflated by multinational accounting and is cut at 2014 here.", SRC_AMECO)  # fmt: skip


# Figure 2 ------------------------------------------------------------------------------------------------------------
def fig2() -> None:
    frame = a.pay_index("eur")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    lines(ax, frame, list(range(2005, 2017)), gap=3.2)
    ax.set_ylabel("Compensation per employee in euros, 2007 = 100")
    group_legend(ax)
    finish(fig, "fig2_pay_in_euros", "Compensation per employee measured in euros, 2007 = 100",
           "A falling currency cut pay in euros within a year. Inside the euro, only Greek pay fell below its 2007 level, from 2012.", SRC_AMECO)  # fmt: skip


# Figure 3 ------------------------------------------------------------------------------------------------------------
def fig3() -> None:
    w = a.wage_bill_table()
    order = p.EURO_GROUP + p.OWN_GROUP
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(10, 5), sharey=True)
    for ax, col, label in zip(axes, ["pay", "jobs", "total"], ["Real pay per employee", "Number of employees", "Real wage bill"], strict=True):
        vals = w.loc[order, col].to_numpy()
        ax.barh(y, vals, color=[colour(g) for g in order], height=0.62)
        for yi, v in zip(y, vals, strict=True):
            ax.text(v + (1 if v >= 0 else -1), yi, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlim(-38, 22)
        grid(ax, "x")
    axes[0].set_yticks(y, [a.name(g) for g in order])
    axes[0].axhline(len(p.OWN_GROUP) - 0.5, color=GREY, lw=0.8, ls=(0, (2, 2)))
    for ax in axes[1:]:
        ax.axhline(len(p.OWN_GROUP) - 0.5, color=GREY, lw=0.8, ls=(0, (2, 2)))
    fig.supxlabel("Change 2007-2013, log points (the first two panels add up to the third)", fontsize=9, color=SUB, y=0.0)
    finish(fig, "fig3_price_or_quantity", "Who absorbed the fall in labour income: pay or jobs",
           "Change in the real wage bill, 2007-2013, split into what each employee was paid and how many were employed.", SRC_AMECO)  # fmt: skip


# Figure 4 ------------------------------------------------------------------------------------------------------------
# Label positions (x, y, horizontal alignment), placed by hand so that no label covers a point or a line.
LABEL4 = {
    "CYP": (-27.6, 12.7, "left"), "BGR": (-24.2, 6.5, "center"), "ISL": (-22.0, 5.3, "left"), "LVA": (-21.4, 13.9, "left"),
    "LTU": (-15.9, 13.5, "right"), "EST": (-15.4, 12.0, "right"), "GRC": (-14.4, 19.2, "left"), "ROM": (-12.6, 1.3, "left"),
    "PRT": (-12.7, 7.7, "right"), "HRV": (-10.6, 6.7, "center"), "ESP": (-8.9, 17.9, "left"), "HUN": (-8.5, 4.2, "center"),
    "POL": (-6.3, 0.3, "left"), "IRL": (-6.0, 10.5, "left"), "GBR": (-3.4, 3.35, "left"), "ITA": (-2.2, 6.7, "left"),
    "SWE": (7.0, 3.0, "center"), "DEU": (5.9, -0.8, "left"), "NOR": (12.4, 2.8, "center"),
}  # fmt: skip


def fig4() -> None:
    t = a.cross_section().dropna(subset=["u_rise", "ca_low"])
    gs = a.group_slopes(t)
    fig, ax = plt.subplots(figsize=(9, 6))
    for peg, col in ((True, ORANGE), (False, BLUE)):
        sub = t[t["peg"] == peg]
        ax.scatter(sub["ca_low"], sub["u_rise"], s=46, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        lo, hi = sub["ca_low"].min(), sub["ca_low"].max()
        b0, b1 = gs["peg" if peg else "own"]
        ax.plot([lo, hi], [b0 + b1 * lo, b0 + b1 * hi], color=col, lw=1.6, zorder=2)
    for c, (x, yy, ha) in LABEL4.items():
        ax.text(x, yy, p.NAMES3[c], fontsize=8, color=INK, ha=ha, va="center")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Lowest current-account balance, 2006-2008, % of GDP (left: borrowing more from abroad)")
    ax.set_ylabel("Rise in unemployment, peak 2008-2015 minus 2007, points")
    ax.scatter([], [], s=46, color=ORANGE, label="No currency of its own (euro, currency board or peg)")
    ax.scatter([], [], s=46, color=BLUE, label="Own currency")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    grid(ax, "both")
    finish(fig, "fig4_deficit_and_unemployment", "Unemployment rise against the pre-crisis external deficit, 37 countries",
           "Every EU member and OECD country in AMECO, with a separate line for each group. For the same deficit, countries\nwithout a currency of their own saw unemployment rise more.", SRC_AMECO)  # fmt: skip


# Figure 5 ------------------------------------------------------------------------------------------------------------
def fig5() -> None:
    j = a.jobs_table()
    order = p.EURO_GROUP + p.OWN_GROUP
    y = np.arange(len(order))[::-1]
    panels = [("youth", "Aged 15-24"), ("low_ed", "Aged 25-64, at most lower secondary"), ("high_ed", "Aged 25-64, tertiary")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 5), sharey=True, sharex=True)
    for ax, (k, label) in zip(axes, panels, strict=True):
        for yi, g in zip(y, order, strict=True):
            x0, x1 = j.loc[g, f"{k}_2008"], j.loc[g, f"{k}_{a.END}"]
            ax.plot([x0, x1], [yi, yi], color=LIGHT, lw=2.4, solid_capstyle="round", zorder=1)
            ax.scatter([x0], [yi], s=34, color=GREY, zorder=2, edgecolor="white", linewidth=1)
            ax.scatter([x1], [yi], s=46, color=colour(g), zorder=3, edgecolor="white", linewidth=1)
            ax.text(x1 + 1.5, yi, f"{x1:.0f}", va="center", fontsize=8, color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.axhline(len(p.OWN_GROUP) - 0.5, color=GREY, lw=0.8, ls=(0, (2, 2)))
        grid(ax, "x")
    axes[0].set_yticks(y, [a.name(g) for g in order])
    axes[0].set_xlim(0, 66)
    axes[2].scatter([], [], s=34, color=GREY, label="2008")
    axes[2].scatter([], [], s=46, color=ORANGE, label=f"{a.END}, euro programme")
    axes[2].scatter([], [], s=46, color=BLUE, label=f"{a.END}, own currency")
    axes[2].legend(loc="lower right", frameon=False, fontsize=8)
    fig.supxlabel("Unemployment rate, %", fontsize=9, color=SUB, y=0.0)
    finish(fig, "fig5_who_lost_jobs", f"Unemployment rate in 2008 and {a.END}, by age and education",
           "Inside the euro, joblessness rose most for the young and the least educated.", SRC_LFS)  # fmt: skip


# Figure 6 ------------------------------------------------------------------------------------------------------------
def fig6() -> None:
    order = p.EURO_GROUP + p.OWN_GROUP
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.2), sharex=True, sharey=True)
    x = np.arange(1, 11)
    for ax, g in zip(axes.ravel(), order, strict=True):
        end, ch = a.decile_change(g)
        vals = ch[[f"D{i}" for i in x]].to_numpy()
        ax.bar(x, vals, color=colour(g), width=0.72)
        ax.axhline(ch["mean"], color=INK, lw=1, ls=(0, (3, 2)))
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(f"{a.name(g)}, 2008 to {end}\nmean {ch['mean']:+.0f}% (dashed line)", fontsize=9, color=INK, loc="left")
        ax.text(
            1,
            vals[0] - 2.5 if vals[0] < 0 else vals[0] + 1,
            f"{vals[0]:+.0f}",
            fontsize=7.5,
            ha="center",
            va="top" if vals[0] < 0 else "bottom",
            color=INK,
        )
        ax.text(10, vals[-1] - 2.5 if vals[-1] < 0 else vals[-1] + 1, f"{vals[-1]:+.0f}", fontsize=7.5, ha="center", va="top" if vals[-1] < 0 else "bottom",
                color=INK)  # fmt: skip
        grid(ax)
    for ax in axes[1]:
        ax.set_xticks(x, [f"D{i}" for i in x], fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Real change, %")
    axes[0, 0].set_ylim(-60, 12)
    fig.subplots_adjust(top=0.82, hspace=0.42)
    finish(fig, "fig6_income_by_decile", "Real change in mean income by decile, from the 2008 survey to each country's low point",
           "Equivalised disposable income (the survey asks about the previous year), deflated by the HICP. Inside the euro the\npoorest tenth lost most. In Iceland and the UK the richest tenth did. UK compared up to 2011, before a break in series.", SRC_SILC, top=0.955)  # fmt: skip


# Figure 7 ------------------------------------------------------------------------------------------------------------
def fig7() -> None:
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ends = {}
    for g in p.EIGHT:
        s = p.anchored_poverty(g).loc[2008:2018]
        breaks = [b for b in p.silc_breaks(g, "ilc_li22b") if 2008 < b <= 2018]
        cut = [2008, *breaks, 2019]
        for lo, hi in zip(cut[:-1], cut[1:], strict=True):
            seg = s.loc[lo : hi - 1]
            ax.plot(seg.index, seg.values, color=colour(g), lw=2, solid_capstyle="round")
        ends[g] = (s.index[-1], s.iloc[-1])
    pos = dict(zip(ends, spread([v for _, v in ends.values()], 1.9), strict=True))
    for g, (yr, v) in ends.items():
        ax.text(yr + 0.25, pos[g], f"{a.name(g)} {v:.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(2008, 2020.6)
    ax.set_xticks(range(2008, 2019, 2))
    ax.spines["bottom"].set_bounds(2008, 2018)
    ax.set_ylabel("% of people below the 2008 line")
    grid(ax)
    group_legend(ax, "upper left")
    finish(fig, "fig7_anchored_poverty", "Poverty rate against the 2008 line held fixed in real terms",
           "Share of people with equivalised income under 60% of the 2008 median, uprated only for inflation. The UK line breaks where\nEurostat flags a break in series (2012 and 2017).", SRC_SILC)  # fmt: skip


# Figure 8 ------------------------------------------------------------------------------------------------------------
def fig8() -> None:
    dt = a.debt_table()
    order = p.EURO_GROUP + p.OWN_GROUP
    y = np.arange(len(order))[::-1]
    panels = [("change", "Change in debt ratio"), ("primary_deficit", "Primary deficits"), ("interest", "Interest"),
              ("real_growth", "Real growth (or fall)"), ("inflation", "Inflation"), ("stock_flow", "Stock-flow adjustment")]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharey=True, sharex=True)
    for ax, (col, label) in zip(axes.ravel(), panels, strict=True):
        vals = dt.loc[order, col].to_numpy()
        ax.barh(y, vals, color=[colour(g) for g in order], height=0.62)
        for yi, v in zip(y, vals, strict=True):
            ax.text(v + (2 if v >= 0 else -2), yi, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.axhline(len(p.OWN_GROUP) - 0.5, color=GREY, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        grid(ax, "x")
    axes[0, 0].set_xlim(-72, 105)
    for ax in axes[:, 0]:
        ax.set_yticks(y, [a.name(g) for g in order])
    fig.supxlabel(f"Points of GDP, {a.BASE}-{a.DEBT_END}. The five parts add up to the change.", fontsize=9, color=SUB, y=0.0)
    finish(fig, "fig8_debt_arithmetic", f"Change in government debt, {a.BASE}-{a.DEBT_END}, and what made it",
           "Greece's stock-flow adjustment is the 2012 bond exchange. Iceland's interest includes the indexation of CPI-linked debt,\nwhich offsets most of its inflation term.", SRC_AMECO)  # fmt: skip


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
        print(f"drew {f.__name__}")


if __name__ == "__main__":
    main()
