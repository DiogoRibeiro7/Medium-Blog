"""Draw the nine publication figures into publication_figures/.

    python figures.py     # reads the pinned inputs again through analysis.py

Colours: blue for the main estimate or for increases, orange for cuts, grey for alternative specifications and for
other countries. The six spending lines are named on the axis, not coded by colour.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import analysis as a
import measures as m
import panel as p

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SRC_Q = "Eurostat, gov_10q_ggnfa and namq_10_gdp"
SRC_F = "European Commission, AMECO archived autumn releases 2011-2018 and autumn 2026"
SRC_A = "Eurostat, gov_10a_exp, gov_10a_main, nama_10_gdp and namq_10_gdp"

INK = "#1f2933"
SUB = "#52606d"
GREY = "#9aa5b1"
LIGHT = "#cbd2d9"
PALE = "#e4e7eb"
ORANGE = "#c76f1c"
BLUE = "#2f6db3"
BLUE_LIGHT = "#5b8fd1"
BLUE_DARK = "#23528e"
ORDER = ["D1PAY", "D62PAY", "D632PAY", "P2", "D3PAY", "P51G"]
LABEL = {"D1PAY": "Compensation of employees", "D62PAY": "Social benefits in cash", "D632PAY": "Social transfers in kind\n(bought from market producers)",
         "P2": "Intermediate consumption", "D3PAY": "Subsidies", "P51G": "Gross fixed capital formation", "OTHER": "Other primary"}  # fmt: skip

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


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=PALE, lw=0.8)
    ax.set_axisbelow(True)


def zero(ax, axis: str = "x") -> None:
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK, lw=0.8)


# Figure 1 ------------------------------------------------------------------------------------------------------------
def fig1() -> None:
    w = a.what_was_cut()
    w = w[w["primary"] < 0]
    cols = [*ORDER, "OTHER"]
    vals = w[cols].to_numpy()
    cmap = LinearSegmentedColormap.from_list("cut", [ORANGE, "#f7f7f7", BLUE])
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(top=0.8)
    ax.imshow(np.clip(vals, -3.5, 3.5), cmap=cmap, vmin=-3.5, vmax=3.5, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 2.2 else INK)
    names = [f"{p.name(g)} ({w.loc[g, 'primary']:+.1f})" for g in w.index]
    ax.set_yticks(range(len(w)), names)
    short = {"D1PAY": "Compensation\nof employees", "D62PAY": "Social benefits\nin cash", "D632PAY": "Transfers in\nkind (market)",
             "P2": "Intermediate\nconsumption", "D3PAY": "Subsidies", "P51G": "Gross fixed\ncapital formation", "OTHER": "Other\nprimary"}  # fmt: skip
    ax.set_xticks(range(len(cols)), [short[c] for c in cols], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    n_wage, n_ben = int((w["D1PAY"] < 0).sum()), int((w["D62PAY"] < 0).sum())
    finish(fig, "fig1_what_was_cut", "Real change in each spending line, 2009 to 2013, % of 2009 GDP",
           f"The {len(w)} member states whose real primary spending fell (total in brackets). The wage bill fell in {n_wage} of them, cash benefits in {n_ben}.\n'Other' holds capital transfers, which in Greece include the bank recapitalisations of 2013.",
           SRC_Q, top=0.955)  # fmt: skip


# Figure 2 ------------------------------------------------------------------------------------------------------------
def fig2() -> None:
    raw = p.quarterly_raw_line("ES", "D1PAY")
    adj = m.seasonal_adjust(raw)
    sel = slice(pd.Period("2007Q1", "Q"), pd.Period("2016Q4", "Q"))
    raw, adj = raw.loc[sel] / 1000, adj.loc[sel] / 1000
    x = np.arange(len(raw))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(x, raw.to_numpy(), color=GREY, lw=1.4, marker="o", ms=3)
    ax.plot(x, adj.to_numpy(), color=BLUE, lw=2.4)
    ax.text(x[-1] + 0.4, raw.iloc[-1], "as published", color=SUB, va="center", fontsize=9)
    ax.text(x[-1] + 0.4, adj.iloc[-1], "seasonally adjusted", color=BLUE, va="center", fontsize=9)
    k = list(raw.index).index(pd.Period("2012Q4", "Q"))
    ax.annotate("Dec 2012: extra month's pay\nsuspended for public employees", xy=(k, adj.iloc[k]), xytext=(k - 16, 23.6),
                fontsize=8.5, color=INK, arrowprops={"arrowstyle": "-", "color": SUB, "lw": 0.8})  # fmt: skip
    ticks = [i for i, q in enumerate(raw.index) if q.quarter == 1]
    ax.set_xticks(ticks, [str(raw.index[i].year) for i in ticks])
    ax.set_xlim(-0.5, x[-1] + 7)
    ax.set_ylim(22.5, 36.5)
    ax.set_ylabel("Billion euro per quarter")
    grid(ax)
    finish(fig, "fig2_seasonal_adjustment", "Spain: compensation of government employees, quarterly",
           "Extra months' pay in June and December make the raw series jump. The adjustment takes the regular pattern out\nand leaves the one-off cut of 2012 in, because each quarter's factor is a median over five years.", SRC_Q)  # fmt: skip


# Figure 3 ------------------------------------------------------------------------------------------------------------
def fig3() -> None:
    hp = a.horizon_paths()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for ax, line in zip(axes.flat, ORDER, strict=True):
        x = hp[hp["line"] == line]
        q = x["h"].to_numpy() + 1
        b, se = x["b"].to_numpy(), x["se"].to_numpy()
        ax.fill_between(q, b - a.Z90 * se, b + a.Z90 * se, color=BLUE, alpha=0.15, lw=0)
        ax.plot(q, b, color=BLUE, lw=2.2)
        zero(ax, "y")
        ax.axhline(1, color=GREY, lw=0.8, ls=(0, (2, 2)))
        two = x[x["h"] == a.H2].iloc[0]
        ax.scatter([a.H2 + 1], [two["b"]], color=BLUE, s=28, zorder=3)
        ax.text(a.H2 + 1.4, two["b"] - 0.32, f"{two['b']:.2f}", fontsize=9, color=INK)
        ax.set_title(LABEL[line].replace("\n", " "), fontsize=9.5, loc="left", color=INK)
        grid(ax)
    for ax in axes[1]:
        ax.set_xlabel("Quarters since the change")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative euro of GDP\nper euro of spending")
    axes[0, 0].set_ylim(-1.6, 2.4)
    axes[0, 0].set_xticks([1, 4, 8, 12])
    finish(fig, "fig3_horizon_paths", "Cumulative output multiplier of each spending line, 26 EU countries, 1995-2026",
           "One euro more (or less) in a line, and the GDP that follows, summed quarter by quarter. Bands: 90% intervals, clustered by country.\nDot: two years. Dashed line: one euro of GDP per euro of spending.", SRC_Q, top=0.955)  # fmt: skip


# Figure 4 ------------------------------------------------------------------------------------------------------------
def fig4() -> None:
    led = a.ledger()
    loo = a.leave_one_out()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, line in enumerate(ORDER[::-1]):
        x = led[led["line"] == line].set_index("spec")
        alt = x.drop(index="main")
        ax.scatter(alt["b"], np.full(len(alt), i) + np.linspace(-0.18, 0.18, len(alt)), s=16, color=GREY, zorder=2)
        lo = loo[loo["line"] == line]["b"]
        ax.plot([lo.min(), lo.max()], [i - 0.32, i - 0.32], color=LIGHT, lw=3, solid_capstyle="round")
        b, se = x.loc["main", "b"], x.loc["main", "se"]
        ax.plot([b - 1.96 * se, b + 1.96 * se], [i, i], color=BLUE, lw=1.6)
        ax.scatter([b], [i], s=60, color=BLUE, zorder=3)
        ax.text(b, i + 0.3, f"{b:.2f}", ha="center", fontsize=8.5, color=BLUE)
    ax.set_yticks(range(len(ORDER)), [LABEL[k].replace("\n", " ") if k != "D632PAY" else "Social transfers in kind (market)" for k in ORDER[::-1]])
    zero(ax)
    ax.axvline(1, color=GREY, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("Two-year cumulative output multiplier")
    ax.set_xlim(-1.3, 2.1)
    grid(ax, "x")
    ax.text(1.03, len(ORDER) - 0.55, "1 euro of GDP per euro", fontsize=8, color=SUB)
    finish(fig, "fig4_two_year_ledger", "The two-year output multiplier, main estimate and eleven alternatives",
           "Blue: main estimate with 95% interval. Grey dots: ten alternative specifications and all six lines estimated together.\nPale bar: range when each country is left out in turn. Only intermediate consumption stays clear of zero.", SRC_Q)  # fmt: skip


# Figure 5 ------------------------------------------------------------------------------------------------------------
def fig5() -> None:
    cg = a.cut_grid()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    offs = np.linspace(-0.16, 0.16, len(a.CUT_RULES))
    for i, line in enumerate(ORDER[::-1]):
        x = cg[cg["line"] == line].reset_index(drop=True)
        ax.scatter(x["rise"], i - 0.2 + offs, s=22, color=BLUE, zorder=3)
        ax.scatter(x["cut"], i + 0.2 + offs, s=22, color=ORANGE, zorder=3)
        ax.plot([x["rise"].min(), x["rise"].max()], [i - 0.2, i - 0.2], color=BLUE, lw=1, alpha=0.5)
        ax.plot([x["cut"].min(), x["cut"].max()], [i + 0.2, i + 0.2], color=ORANGE, lw=1, alpha=0.5)
    ax.set_yticks(range(len(ORDER)), [LABEL[k].replace("\n", " ") if k != "D632PAY" else "Social transfers in kind (market)" for k in ORDER[::-1]])
    zero(ax)
    ax.axvline(1, color=GREY, lw=0.8, ls=(0, (2, 2)))
    top = len(ORDER) - 1
    ax.text(2.25, top + 0.2, "cuts", color=ORANGE, fontsize=9, va="center")
    ax.text(2.25, top - 0.2, "increases", color=BLUE, fontsize=9, va="center")
    ax.set_xlim(-1.2, 2.7)
    ax.set_xlabel("Two-year cumulative output multiplier")
    grid(ax, "x")
    finish(fig, "fig5_cuts_and_increases", "Cuts and increases measured apart, five definitions of a cut",
           "Each dot is one definition: a real or a nominal fall after adjustment (two seasonal methods), or a level below the same quarter a year\nearlier, adjusted or raw. Wages and cash benefits show a gap between cuts and increases; how wide depends on the definition.", SRC_Q)  # fmt: skip


# Figure 6 ------------------------------------------------------------------------------------------------------------
def fig6() -> None:
    hc = a.horizon_paths("consumption")
    cc = a.cut_grid("consumption")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, line in enumerate(ORDER[::-1]):
        x = hc[(hc["line"] == line) & (hc["h"] == a.H2)].iloc[0]
        ax.plot([x["b"] - 1.96 * x["se"], x["b"] + 1.96 * x["se"]], [i, i], color=BLUE, lw=1.6)
        ax.scatter([x["b"]], [i], s=55, color=BLUE, zorder=3)
        c = cc[cc["line"] == line]["cut"]
        ax.plot([c.min(), c.max()], [i + 0.28, i + 0.28], color=ORANGE, lw=4, solid_capstyle="round", alpha=0.85)
    ax.set_yticks(range(len(ORDER)), [LABEL[k].replace("\n", " ") if k != "D632PAY" else "Social transfers in kind (market)" for k in ORDER[::-1]])
    zero(ax)
    ax.set_xlim(-1.4, 1.8)
    ax.set_xlabel("Two-year cumulative change in private consumption per euro of spending")
    grid(ax, "x")
    ax.text(0.85, len(ORDER) - 1 + 0.2, "range of the cut-side estimate,\nfive definitions", color=ORANGE, fontsize=8.5, va="bottom")
    finish(fig, "fig6_consumption", "Private consumption after a change in each line",
           "Blue: average response with 95% interval, close to zero for every line. Orange: where the cut-side estimate lands under the five\ndefinitions of a cut. Cash-benefit cuts give the largest consumption response, but the range is wide.", SRC_Q)  # fmt: skip


# Figure 7 ------------------------------------------------------------------------------------------------------------
def fig7() -> None:
    part = a.forecast_partial(2, "D1PAY")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(top=0.83, wspace=0.42)
    ax1.scatter(part["planned"], part["error"], s=18, color=GREY, alpha=0.8)
    big = part.reindex(part["planned"].abs().sort_values(ascending=False).index[:6])
    for r in big.itertuples():
        ax1.text(r.planned + 0.04, r.error, f"{r.geo} {r.year}", fontsize=7.5, color=SUB, va="center")
    xs = np.linspace(part["planned"].min(), part["planned"].max(), 10)
    slope = np.polyfit(part["planned"], part["error"], 1)[0]
    ax1.plot(xs, slope * xs, color=BLUE, lw=2)
    zero(ax1)
    zero(ax1, "y")
    ax1.set_xlabel("Planned real change in the wage bill, 2 years,\n% of GDP (net of controls)")
    ax1.set_ylabel("GDP growth error, 2 years, pp (net of controls)")
    ax1.set_title(f"Compensation of employees: slope {slope:.2f}", fontsize=9.5, loc="left")
    grid(ax1)
    for k, (span, col) in enumerate([(1, BLUE_LIGHT), (2, BLUE_DARK)]):
        fit = a.forecast_fit(span)
        for i, line in enumerate(ORDER[::-1]):
            j = fit["cols"].index(line)
            y = i + (0.15 if k == 0 else -0.15)
            b, se = fit["beta"][j], fit["se"][j]
            ax2.plot([b - a.Z90 * se, b + a.Z90 * se], [y, y], color=col, lw=1.4)
            ax2.scatter([b], [y], s=30, color=col, zorder=3)
    ax2.set_yticks(range(len(ORDER)), [p.SHORT[k] for k in ORDER[::-1]])
    zero(ax2)
    ax2.text(2.2, 1.62, "one year", color=BLUE_LIGHT, fontsize=8.5)
    ax2.text(2.2, 1.32, "two years", color=BLUE_DARK, fontsize=8.5)
    ax2.set_xlim(-7.5, 5.5)
    ax2.set_xlabel("Growth error per point of planned change (90% interval)")
    ax2.set_title("All six lines", fontsize=9.5, loc="left")
    grid(ax2, "x")
    finish(fig, "fig7_forecast_errors", "Growth surprises after planned changes in each line, Commission autumn forecasts 2012-2019",
           "Positive: where a line was planned to grow less, growth came in further below the forecast. Year effects, the planned revenue change,\nforecast growth, unemployment and the debt ratio held fixed. 26 countries, clustered by country.", SRC_F, top=0.955)  # fmt: skip


# Figure 8 ------------------------------------------------------------------------------------------------------------
def fig8() -> None:
    gdp = a.annual_fit(1, "gdp")
    con = a.annual_fit(1, "consumption")
    lines = a.ANNUAL_LINES
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for i, line in enumerate(lines[::-1]):
        j = lines.index(line)
        for r, col, dy in [(gdp, BLUE, 0.14), (con, GREY, -0.14)]:
            b, se = r["beta"][j], np.sqrt(r["cov"][j, j])
            ax.plot([b - 1.96 * se, b + 1.96 * se], [i + dy, i + dy], color=col, lw=1.5)
            ax.scatter([b], [i + dy], s=40, color=col, zorder=3)
    ax.set_yticks(range(len(lines)), [a.ANNUAL_NAMES[k] for k in lines[::-1]])
    zero(ax)
    ax.set_xlim(-5.6, 2.8)
    ax.set_xlabel("Two-year cumulative multiplier, annual data (95% interval)")
    ax.text(-5.4, len(lines) - 0.75, "GDP", color=BLUE, fontsize=9)
    ax.text(-5.4, len(lines) - 1.1, "private consumption", color=SUB, fontsize=9)
    grid(ax, "x")
    finish(fig, "fig8_annual_benefits", "Pensions apart from the other cash benefits, annual data 1995-2025",
           "All seven lines estimated together, 26 countries. Unemployment benefits show the design's blind spot: they rise because output falls,\nso their estimate is pulled far below zero. Pensions sit near zero with a wide interval.", SRC_A)  # fmt: skip


# Figure 9 ------------------------------------------------------------------------------------------------------------
def fig9() -> None:
    t = a.thresholds()
    hp = a.horizon_paths()
    two = hp[hp["h"] == a.H2].set_index("line")["b"]
    cg = a.cut_grid()
    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(len(t))
    ax.bar(x, t["debt_threshold"], color=LIGHT, width=0.72)
    ax.set_xticks(x, t.index, fontsize=8.5)
    refs = [(two["D1PAY"], "wages, average", BLUE), (two["P2"], "intermediate consumption, average", BLUE),
            (cg[cg["line"] == "D1PAY"]["cut"].median(), "wage cuts, median of five definitions", ORANGE),
            (cg[cg["line"] == "D62PAY"]["cut"].median(), "cash-benefit cuts, median of five definitions", ORANGE)]  # fmt: skip
    nudge = {"intermediate consumption, average": -0.035, "wage cuts, median of five definitions": 0.035}
    for v, lab, col in refs:
        ax.hlines(v, -0.6, len(t) - 0.4, color=col, lw=1.2, ls="-" if col == BLUE else (0, (4, 2)))
        ax.text(len(t) - 0.2, v + nudge.get(lab, 0), f"{lab} ({v:.2f})", color=col, fontsize=8.5, va="center")
    ax.set_xlim(-0.6, len(t) + 9.5)
    ax.set_ylabel("Multiplier at which a cut raises the debt ratio")
    grid(ax)
    finish(fig, "fig9_thresholds", "When a cut raises the debt ratio in its first years: 1 / (revenue ratio + debt ratio), 2025",
           "Bars: the threshold for each member state, Ireland left out as in the estimates. A line whose multiplier sits above a country's bar\nadds to that country's debt ratio in the short run when it is cut. Greece and Italy cross it at about half a euro of GDP per euro cut.",
           "European Commission, AMECO autumn 2026; Eurostat, gov_10q_ggnfa and namq_10_gdp")  # fmt: skip


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        f()
        print(f"drew {f.__name__}")


if __name__ == "__main__":
    main()
