"""Draw the five publication figures into publication_figures/.

    python figures.py     # after analysis.py; reads results/results.json and the pinned responses

Colours: one blue and one orange for the two things compared in a figure, greys for context; the pair passes the
colour-blind separation check, and every series is also named in text on the chart.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import decompose
import panel
import regimes
import scenario

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
RESULTS = HERE / "results" / "results.json"
SOURCE = "Source: Eurostat, gov_10a_main, gov_10q_ggnfa and nama_10_gdp (releases of Oct-Nov 2026); author's calculations. Diogo Ribeiro."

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


def finish(fig, name: str, title: str, subtitle: str, source: str = SOURCE) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=9.5, color=SUB)
    fig.text(0.01, -0.02, source, ha="left", va="top", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALE, lw=0.8)
    ax.set_axisbelow(True)


def fig1(b):
    """Portugal: headline balance, balance without social security, and the social security balance."""
    pt = b.loc["PT"].loc[1995:2025]
    years = pt.index.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(top=0.82)
    grid(ax)
    ax.bar(years, pt["S1314"], width=0.7, color=LIGHT, label="Social security funds")
    ax.plot(years, pt["S13"], color=BLUE, lw=2.2, label="General government (the headline)")
    ax.plot(years, pt["rest"], color=ORANGE, lw=2.2, label="General government without social security")
    ax.axhline(0, color=INK, lw=0.9)
    surplus = pt[pt["S13"] >= 0]
    ax.scatter(surplus.index, surplus["S13"], s=46, color=BLUE, zorder=4, edgecolor="white", linewidth=1.5)
    ax.annotate("2019: +0.1", (2019, surplus.loc[2019, "S13"]), xytext=(-8, 26), textcoords="offset points", ha="right",
                fontsize=8.5, color=INK, arrowprops={"arrowstyle": "-", "color": SUB, "lw": 0.7})  # fmt: skip
    ax.text(2022.4, 3.3, "2023-2025: +1.1, +0.7, +0.7", ha="center", fontsize=8.5, color=INK)
    last = years[-1]
    ax.text(last + 0.6, pt.loc[last, "S13"], "Headline", color=INK, va="center", fontsize=9)
    ax.text(last + 0.6, pt.loc[last, "rest"], "Without\nsocial security", color=INK, va="center", fontsize=9)
    ax.text(last + 0.6, pt.loc[last, "S1314"], "Social security", color=INK, va="center", fontsize=9)
    ax.set_xlim(1994.3, 2028.2)
    ax.set_ylim(-12.5, 4.5)
    ax.set_ylabel("Net lending (+) or borrowing (-), % of GDP")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    finish(
        fig,
        "fig1_portugal_balances",
        "Portugal: every headline surplus since 1995 sits on the social security surplus",
        "General government balance with and without the social security funds, and the social security balance itself, % of GDP, 1995-2025.\n"
        "The four years at or above zero (2019, 2023, 2024, 2025) are marked. Without social security the balance stays below zero in all 31 years.",
    )


def fig2(b):
    """EU27: the regime of every country-year, 1995-2025."""
    reg = b["regime"].unstack("year")
    reg = reg.loc[[g for g in panel.EU27 if g in reg.index]].dropna(how="all")
    counts = (reg == "surplus_from_ss").sum(axis=1)
    surpl = reg.isin(["surplus_without_ss", "surplus_from_ss"]).sum(axis=1)
    order = sorted(reg.index, key=lambda g: (-counts[g], -surpl[g], panel.NAMES[g]))
    reg = reg.loc[order]
    colour = {"surplus_without_ss": BLUE, "surplus_from_ss": ORANGE, "deficit_cushioned": LIGHT, "deficit_both": GREY}
    years = list(reg.columns)
    fig, ax = plt.subplots(figsize=(11, 8.2))
    fig.subplots_adjust(top=0.84, bottom=0.05)
    for i, g in enumerate(reg.index):
        for j, y in enumerate(years):
            r = reg.loc[g, y]
            if isinstance(r, str):
                ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, color=colour[r], lw=0))
    ax.set_xlim(0, len(years))
    ax.set_ylim(len(reg), 0)
    ax.set_yticks(np.arange(len(reg)) + 0.5)
    ax.set_yticklabels([f"{panel.NAMES[g]}  ({counts[g]} of {surpl[g]})" for g in reg.index], fontsize=8.5)
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("Portugal"):
            lab.set_fontweight("bold")
    ticks = [j for j, y in enumerate(years) if y % 5 == 0]
    ax.set_xticks(np.array(ticks) + 0.5)
    ax.set_xticklabels([years[j] for j in ticks])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(color=colour[k], label=regimes.LABELS[k]) for k in regimes.ORDER]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    finish(
        fig,
        "fig2_eu_regimes",
        "Surpluses that exist only because of social security are common in the EU, but only Portugal has no other kind",
        "Every country-year of the EU27, 1995-2025, by who produced the general government balance. In brackets: surplus years that came only from\n"
        "social security, out of all surplus years. Countries ordered by the first number. Malta publishes no social security subsector, blank cells no balance.",
    )


def fig3(b):
    """EU, 2025: headline balance and balance without social security."""
    y = b.xs(2025, level="year").dropna(subset=["S13", "S1314"])
    y = y.sort_values("S1314")
    names = [panel.NAMES[g] for g in y.index]
    fig, ax = plt.subplots(figsize=(10, 8.2))
    fig.subplots_adjust(top=0.86)
    grid(ax, "x")
    pos = np.arange(len(y))
    for i, (g, r) in enumerate(y.iterrows()):
        ax.plot([r["rest"], r["S13"]], [i, i], color=GREY if g != "PT" else INK, lw=1.6, zorder=2)
    ax.scatter(y["rest"], pos, s=48, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.5, label="Without social security")
    ax.scatter(y["S13"], pos, s=48, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5, label="General government (the headline)")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(pos)
    ax.set_yticklabels([f"{n}  {s:+.1f}" for n, s in zip(names, y["S1314"], strict=True)], fontsize=8.5)
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("Portugal"):
            lab.set_fontweight("bold")
    i = list(y.index).index("PT")
    ax.annotate("Portugal: from -1.6 to +0.7", (y.loc["PT", "S13"], i), xytext=(12, -2), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)  # fmt: skip
    ax.set_xlabel("Net lending (+) or borrowing (-), % of GDP, 2025")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    finish(
        fig,
        "fig3_eu_2025",
        "In 2025 Portugal is the only EU country whose social security turns a deficit into a surplus",
        "Each line runs from the balance without social security (orange) to the headline balance (blue); its length is the social security balance,\n"
        "shown next to the country name. Countries ordered by that balance. 25 countries publish a social security subsector for 2025.",
    )


def fig4(comp):
    """Portugal: the change in the social security balance, 2015 to 2025, by component."""
    ch = decompose.change(comp, 2015, 2025)
    labels = {
        "contributions": "Contributions",
        "transfers_in": "Transfers from\nthe rest of gov.",
        "property_income": "Property\nincome",
        "other_revenue": "Other\nrevenue",
        "benefits": "Benefits",
        "transfers_out": "Transfers to\nthe rest of gov.",
        "other_expenditure": "Other\nexpenditure",
    }
    start, end = comp.loc[2015, "balance"] / 1000, comp.loc[2025, "balance"] / 1000
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(top=0.82)
    grid(ax)
    x = 0
    ax.bar(x, start, color=GREY, width=0.66)
    ax.text(x, start + 0.3, f"{start:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    level = start
    for k in decompose.COMPONENTS:
        x += 1
        v = ch[k] / 1000
        bottom = level if v >= 0 else level + v
        ax.bar(x, abs(v), bottom=bottom, color=BLUE if v >= 0 else ORANGE, width=0.66)
        ax.plot([x - 1 + 0.33, x - 0.33], [level, level], color=INK, lw=0.7)
        ax.text(x, max(level, level + v) + 0.3, f"{v:+.1f}", ha="center", va="bottom", fontsize=9, color=INK)
        level += v
    x += 1
    ax.plot([x - 1 + 0.33, x - 0.33], [level, level], color=INK, lw=0.7)
    ax.bar(x, end, color=GREY, width=0.66)
    ax.text(x, end + 0.3, f"{end:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(x + 1))
    ax.set_xticklabels(["Balance\n2015"] + [labels[k] for k in decompose.COMPONENTS] + ["Balance\n2025"], fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.9)
    ax.set_ylabel("EUR billion")
    ax.set_ylim(0, 25)
    finish(
        fig,
        "fig4_portugal_change",
        "Between 2015 and 2025 contributions rose by EUR 16.3 billion and benefits by EUR 12.9 billion",
        "Portugal, social security funds: change in the balance from 2015 to 2025 split into its revenue (blue, raising the balance) and expenditure\n"
        "(orange, lowering it) components, EUR billion at current prices. The pieces add up to the published balances.",
    )


def fig5(comp, eco, rates):
    """Left: growth since 2015. Right: the balance under stated growth rates."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.0))
    fig.subplots_adjust(top=0.80, wspace=0.28)
    yrs = list(range(2015, 2026))
    series = [
        ("Contributions", comp["contributions"], BLUE, "-"),
        ("Wage bill of the economy", eco["D1"], INK, "--"),
        ("Benefits", comp["benefits"], ORANGE, "-"),
        ("Transfers from the\nrest of government", comp["transfers_in"], GREY, "-"),
    ]
    grid(a1)
    for name, s, c, ls in series:
        idx = s.loc[2015:2025] / s.loc[2015] * 100
        a1.plot(yrs, idx.loc[yrs], color=c, lw=2, ls=ls)
        a1.text(2025.3, idx.loc[2025], f"{name} {idx.loc[2025]:.0f}", color=INK, va="center", fontsize=8.5)
    a1.set_xlim(2014.6, 2030.5)
    a1.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
    a1.set_ylabel("Index, 2015 = 100 (current euros)")
    a1.set_title("Growth since 2015", loc="left", fontsize=10.5, color=INK)

    c0, t0, s0 = comp.loc[2025, "contributions"], comp.loc[2025, "transfers_in"], comp.loc[2025, "benefits"]
    r0 = comp.loc[2025, "balance"] - c0 - t0 + s0
    g_t, g_b = rates["transfers from the rest of government"], rates["benefits"]
    cases = [
        (rates["GDP"], f"Contributions {100 * rates['GDP']:.1f}%\n(GDP's 2015-2025 pace)", BLUE),
        (0.04, "Contributions 4.0%", GREY),
        (0.03, "Contributions 3.0%", ORANGE),
    ]
    horizon = 20
    t = np.arange(2025, 2025 + horizon + 1)
    grid(a2)
    for gc, name, c in cases:
        p = scenario.path(c0, t0, s0, r0, gc, g_t, g_b, horizon) / 1000
        a2.plot(t, p, color=c, lw=2)
        a2.text(t[-1] + 0.4, p[-1] + (1.2 if abs(p[-1]) < 1 else 0), name, color=INK, va="center", fontsize=8.5)
    rest = 5.116
    a2.axhline(0, color=INK, lw=0.9)
    a2.axhline(rest, color=INK, lw=0.8, ls=":")
    a2.text(2045.4, rest, "Surplus that keeps\nthe headline at zero", va="center", fontsize=8, color=SUB)
    a2.set_xlim(2024.5, 2053)
    a2.set_ylim(-13, 26)
    a2.set_ylabel("Social security balance, EUR billion")
    a2.set_title(f"Arithmetic paths, benefits growing {100 * g_b:.1f}% a year", loc="left", fontsize=10.5, color=INK)
    finish(
        fig,
        "fig5_growth_and_paths",
        "The surplus rests on contributions growing faster than benefits, and it lasts only while they do",
        "Left: Portugal, social security revenue and expenditure and the economy's wage bill, 2015 = 100. Right: the 2025 balance carried forward\n"
        f"with benefits at their 2015-2025 pace and transfers from the State at {100 * g_t:.1f}% a year. Not a forecast.",
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    b = panel.balances_pc_gdp()
    b["rest"] = regimes.rest_of_government(b)
    b["regime"] = regimes.classify_frame(b)
    comp = decompose.components(panel.accounts("PT", "S1314"))
    eco = panel.economy().loc["PT"]
    fig1(b)
    fig2(b)
    fig3(b)
    fig4(comp)
    fig5(comp, eco, R["rates"])
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
