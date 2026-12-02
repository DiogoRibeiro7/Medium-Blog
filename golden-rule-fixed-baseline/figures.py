"""Draw the six publication figures from results/results.json into publication_figures/.

python figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rules import steady_state_debt

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SOURCE = "Source: Eurostat gov_10a_main and nama_10_gdp (EU27, 1995-2025); author's calculations. Diogo Ribeiro."

INK = "#1f2933"
GREY = "#9aa5b1"
BLUE = "#2f6db3"
ORANGE = "#d9822b"
RED = "#c23b3b"
GREEN = "#3b8c5a"
DESIGN_COLOURS = {"deficit_rule": INK, "golden_gross": ORANGE, "golden_net": BLUE, "fixed_baseline": GREEN}
DESIGN_LABELS = {
    "deficit_rule": "3% deficit ceiling",
    "golden_gross": "Golden rule, gross investment",
    "golden_net": "Golden rule, net investment",
    "fixed_baseline": "Fixed-baseline rule",
}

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


def finish(fig, name: str, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=9.5, color="#52606d")
    fig.text(0.01, 0.01, SOURCE, ha="left", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig1(r: dict) -> None:
    names = r["names"]
    per = set(r["periphery"])
    rows = sorted(r["consolidation"], key=lambda x: x["inv_change_pct"] - x["other_change_pct"])
    fig, ax = plt.subplots(figsize=(9, 8.2))
    fig.subplots_adjust(top=0.87)
    for i, x in enumerate(rows):
        colour = RED if x["geo"] in per else GREY
        ax.plot([x["other_change_pct"], x["inv_change_pct"]], [i, i], color=colour, lw=1.6, alpha=0.8)
        ax.scatter(x["other_change_pct"], i, color=INK, s=22, zorder=3)
        ax.scatter(x["inv_change_pct"], i, color=colour if x["geo"] in per else BLUE, s=30, zorder=3, marker="D")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names[x["geo"]] for x in rows])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Change between 2010 and 2014, in euros (%)")
    ax.scatter([], [], color=INK, s=22, label="Other primary spending")
    ax.scatter([], [], color=BLUE, marker="D", s=30, label="Public investment")
    ax.scatter([], [], color=RED, marker="D", s=30, label="Public investment, crisis periphery")
    ax.legend(loc="lower right", frameon=False)
    finish(
        fig,
        "fig1_euro_changes_2010_2014",
        "Consolidation fell on investment",
        "General government investment and other primary spending (without interest and capital transfers), change in euros 2010-2014",
    )


def fig2(r: dict) -> None:
    names = r["names"]
    eu = r["eu_series"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(top=0.82, wspace=0.35)
    a.plot(eu["year"], eu["gross"], color=ORANGE, lw=2, label="Gross investment (EU27)")
    a.plot(eu["year"], eu["net"], color=BLUE, lw=2, label="Net of depreciation (EU27)")
    for geo, style in [("PT", "-"), ("ES", "--"), ("IT", ":"), ("EL", "-.")]:
        s = r["country_series"][geo]
        a.plot(s["year"], s["net"], color=RED, lw=1.1, ls=style, alpha=0.85, label=f"Net, {names[geo]}")
    a.axhline(0, color=INK, lw=0.8)
    a.set_ylabel("% of GDP")
    a.set_title("Investment, gross and net", loc="left", fontsize=10.5)
    a.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
    cum = sorted(r["cumulative_inet"], key=lambda x: x["2011-2020"])
    y = np.arange(len(cum))
    b.barh(y, [x["2011-2020"] for x in cum], color=[RED if x["2011-2020"] < 0 else GREY for x in cum])
    b.set_yticks(y)
    b.set_yticklabels([names[x["geo"]] for x in cum], fontsize=8)
    b.axvline(0, color=INK, lw=0.8)
    b.set_xlabel("Sum of yearly net investment, 2011-2020 (% of GDP)")
    b.set_title("Net investment summed over 2011-2020", loc="left", fontsize=10.5)
    finish(
        fig,
        "fig2_net_investment",
        "Where the public capital stock shrank",
        "Net investment is gross fixed capital formation minus consumption of fixed capital (general government); weighted by GDP for the EU27",
    )


def fig3(r: dict) -> None:
    depreciation = 2.9
    base = 0.2
    net = np.linspace(-1.5, 3.0, 50)
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fig.subplots_adjust(top=0.82)
    ax.plot(net, np.full_like(net, 3.0), color=DESIGN_COLOURS["deficit_rule"], lw=2.2, label=DESIGN_LABELS["deficit_rule"])
    ax.plot(net, net + depreciation, color=DESIGN_COLOURS["golden_gross"], lw=2.2, label=DESIGN_LABELS["golden_gross"])
    ax.plot(net, net, color=DESIGN_COLOURS["golden_net"], lw=2.2, label=DESIGN_LABELS["golden_net"])
    ax.plot(net, 3.0 + net - base, color=DESIGN_COLOURS["fixed_baseline"], lw=2.2, ls="--", label=DESIGN_LABELS["fixed_baseline"])
    ax.axvline(base, color=GREY, lw=0.8, ls=":")
    ax.text(base + 0.05, -1.3, "baseline net investment", color="#52606d", fontsize=8)
    ax.annotate(
        "",
        xy=(base - 1.0, 3.0 - 1.0),
        xytext=(base, 3.0),
        arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.4},
    )
    ax.text(
        -1.45,
        0.9,
        "fixed-baseline rule: cut net investment\none point and the allowed deficit\nfalls one point, so the cut buys nothing",
        color=GREEN,
        fontsize=8.5,
        ha="left",
    )
    ax.set_xlabel("Net public investment (% of GDP)")
    ax.set_ylabel("Deficit allowed (% of GDP)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    finish(
        fig,
        "fig3_rule_geometry",
        "Four rules, four slopes",
        "Deficit each design allows as net investment varies; depreciation fixed at 2.9% of GDP, baseline net investment at 0.2%",
    )


def fig4(r: dict) -> None:
    names = r["names"]
    rows = [x for x in r["allowed_2025"] if x["deficit"] == x["deficit"]]
    rows = sorted(rows, key=lambda x: x["deficit"])
    fig, ax = plt.subplots(figsize=(9, 8.6))
    fig.subplots_adjust(top=0.88)
    y = np.arange(len(rows))
    offsets = {"deficit_rule": -0.24, "golden_gross": -0.08, "golden_net": 0.08, "fixed_baseline": 0.24}
    for d, off in offsets.items():
        ax.scatter([x[d] for x in rows], y + off, s=18, color=DESIGN_COLOURS[d], label=DESIGN_LABELS[d], zorder=3)
    ax.scatter([x["deficit"] for x in rows], y, s=70, marker="|", color=RED, linewidths=2.2, label="Actual 2025 deficit", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([names[x["geo"]] for x in rows])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("% of GDP (a red mark to the right of a dot is a breach of that design)", labelpad=2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3, fontsize=8.5)
    finish(
        fig,
        "fig4_allowed_2025",
        "The same budgets judged by four rules",
        "Deficit allowed in 2025 under each design and the actual deficit; fixed baseline = average net investment 2015-2019",
    )


def fig5(r: dict) -> None:
    eu = r["steady_state_eu"]
    g = np.linspace(2.0, 8.0, 100)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    fig.subplots_adjust(top=0.82)
    for d, deficit in [("golden_gross", eu["gross"]), ("deficit_rule", 3.0), ("golden_net", eu["net"])]:
        ax.plot(
            g,
            [steady_state_debt(deficit, x) for x in g],
            color=DESIGN_COLOURS[d],
            lw=2.2,
            label=f"{DESIGN_LABELS[d]} (deficit {deficit:.2f}% of GDP)",
        )
    ax.axvline(eu["g"], color=GREY, ls=":", lw=1)
    ax.text(eu["g"] + 0.08, 175, f"EU27 nominal growth\n2015-2025: {eu['g']:.1f}%", fontsize=8, color="#52606d")
    ax.set_ylim(0, 200)
    ax.set_xlabel("Nominal GDP growth (% a year)")
    ax.set_ylabel("Debt the deficit converges to (% of GDP)")
    ax.legend(frameon=False, fontsize=9)
    finish(
        fig,
        "fig5_steady_state_debt",
        "Gross or net decides where debt settles",
        "Steady-state debt ratio d(1+g)/g when the allowed deficit is used every year; EU27 GDP-weighted investment, 2015-2025",
    )


def fig6(r: dict) -> None:
    names = r["names"]
    rows = [x for x in r["perimeter"] if x["year"] == 2025]
    rows = sorted(rows, key=lambda x: x["ss_funds"])
    fig, ax = plt.subplots(figsize=(9, 8.2))
    fig.subplots_adjust(top=0.88)
    for i, x in enumerate(rows):
        ax.plot([x["without_ss"], x["balance"]], [i, i], color=GREY, lw=1.4)
        ax.scatter(x["balance"], i, color=INK, s=24, zorder=3)
        ax.scatter(x["without_ss"], i, color=ORANGE, s=24, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names[x["geo"]] for x in rows])
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(-3, color=RED, lw=0.8, ls="--")
    ax.scatter([], [], color=INK, s=24, label="General government balance")
    ax.scatter([], [], color=ORANGE, s=24, label="Without social security funds")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=2, fontsize=9)
    ax.set_xlabel("Net lending (+) or borrowing (-), % of GDP, 2025")
    finish(
        fig,
        "fig6_perimeter_2025",
        "Which perimeter the rule binds",
        "2025 balance of general government and of general government without social security funds (subsectors not consolidated)",
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    r = json.loads((HERE / "results" / "results.json").read_text())
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(r)


if __name__ == "__main__":
    main()
