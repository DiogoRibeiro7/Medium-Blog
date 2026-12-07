"""Draw the nine figures from results/ into publication_figures/, numbered as in the article.

    python figures.py

With BOOKFIG_MEDIA=print the same figures are drawn for a printed column (117 mm, type about 7 pt);
labels written beside points are thinned there so they do not cover the data.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "publication_figures"
PRINT = os.environ.get("BOOKFIG_MEDIA") == "print"
NAME_OF = {
    "BE": "Belgium", "BG": "Bulgaria", "CZ": "Czechia", "DK": "Denmark", "DE": "Germany", "EE": "Estonia",
    "IE": "Ireland", "EL": "Greece", "ES": "Spain", "FR": "France", "HR": "Croatia", "IT": "Italy",
    "CY": "Cyprus", "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "HU": "Hungary", "MT": "Malta",
    "NL": "Netherlands", "AT": "Austria", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SI": "Slovenia",
    "SK": "Slovakia", "FI": "Finland", "SE": "Sweden",
}  # fmt: skip

FOOD, HOUSING, RENT, ENERGY, COMMS = "#f47230", "#257de0", "#00b894", "#8e6bd1", "#9a9a9a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WAVE_COLOURS = {1999: "#c6dbef", 2005: "#9ecae1", 2010: "#6baed6", 2015: "#3182bd", 2020: "#08519c"}
SOURCE = "Source: Eurostat household budget surveys (hbs_str_t223, hbs_exp_t133), AMECO; author's calculations."

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7 if PRINT else 10.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 8 if PRINT else 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
    }
)
WIDTH = 4.6 if PRINT else 9.0


def size(height_ratio: float) -> tuple[float, float]:
    return (WIDTH, WIDTH * height_ratio)


def source(fig: plt.Figure, text: str = SOURCE) -> None:
    fig.text(0.01, -0.02, text, fontsize=6 if PRINT else 8, color=MUTED, ha="left", va="top")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_engel_curves() -> None:
    cells = pd.read_csv(RES / "cells.csv").dropna(subset=["lnx"])
    lines = pd.read_csv(RES / "engel_lines.csv")
    fig, axes = plt.subplots(1, 2, figsize=size(0.5), sharex=True)
    titles = ["Food and non-alcoholic drink", "Housing, cash (rent, repairs, water, energy)"]
    for ax, good, title in zip(axes, ["food", "housing"], titles, strict=True):
        d = cells.dropna(subset=[good])
        for t, col in WAVE_COLOURS.items():
            m = d["time"] == t
            ax.scatter(np.exp(d.loc[m, "lnx"]), 100 * d.loc[m, good], s=9 if PRINT else 14, color=col, alpha=0.85, linewidth=0, label=str(t))
        for t, ls in [(1999, "--"), (2020, "-")]:
            ln = lines[(lines["good"] == good) & (lines["wave"] == t)]
            ln = ln[(ln["lnx"] >= d["lnx"].quantile(0.02)) & (ln["lnx"] <= d["lnx"].quantile(0.98))]
            ax.plot(np.exp(ln["lnx"]), 100 * ln["share"], color=INK, lw=1.6, ls=ls, label=f"fitted {t}")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([3000, 5000, 10000, 20000, 40000])
        ax.set_xticklabels(["3k", "5k", "10k", "20k", "40k"])
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontsize=7.5 if PRINT else 11)
        ax.set_xlabel("Cash consumption per adult equivalent,\nPPS at 2020 prices (log scale)")
    axes[0].set_ylabel("Share of the cash budget, %")
    axes[0].legend(loc="upper right", ncol=2, fontsize=6 if PRINT else 8.5, handletextpad=0.3, columnspacing=0.8)
    fig.suptitle(
        "Richer budgets hold less food; later surveys hold more housing at the same spending",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=8.5 if PRINT else 13,
    )
    fig.tight_layout()
    source(
        fig,
        SOURCE + " Each dot is one income fifth of one member state in one survey wave, 1999-2020;\n"
        "lines are Working-Leser curves fitted across countries for 1999 and 2020.",
    )
    save(fig, "fig1_engel_curves")


def fig2_shifts() -> None:
    s = pd.read_csv(RES / "wave_shifts.csv")
    fig, ax = plt.subplots(figsize=size(0.52))
    spec = [
        ("housing", "Housing, cash", HOUSING),
        ("rent", "Actual rent", RENT),
        ("energy", "Household energy", ENERGY),
        ("comms", "Communications", COMMS),
        ("food", "Food", FOOD),
    ]
    offsets = np.linspace(-0.8, 0.8, len(spec))
    for (good, label, col), off in zip(spec, offsets, strict=True):
        d = s[s["good"] == good].sort_values("wave")
        x = d["wave"] + off
        ax.errorbar(x, 100 * d["shift"], yerr=196 * d["se"], color=col, marker="o", ms=4, lw=1.8, capsize=2, label=label)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks([1999, 2005, 2010, 2015, 2020])
    ax.set_ylabel("Change in budget share since 1999,\npercentage points, same real spending")
    ax.set_title("The housing share rose and the food share fell, beyond what income explains")
    ax.legend(loc="upper left", ncol=2)
    source(fig, SOURCE + "\nWave effects of a Working-Leser Engel curve with country levels; bars are 95% intervals, errors clustered by country.")
    save(fig, "fig2_shifts")


def fig3_paths() -> None:
    p = pd.read_csv(RES / "poorest_fifth_paths.csv")
    fig, ax = plt.subplots(figsize=size(0.78))
    lim = 58
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8, ls=":")
    ax.text(10.5, 12.2, "housing = food", color=MUTED, ha="left", va="bottom", fontsize=6 if PRINT else 9)
    for _, r in p.iterrows():
        crossed = r["housing0"] < r["food0"] and r["housing1"] > r["food1"]
        col = HOUSING if crossed else ("#9ec5f0" if r["housing1"] > r["food1"] else FOOD)
        ax.annotate(
            "",
            xy=(100 * r["food1"], 100 * r["housing1"]),
            xytext=(100 * r["food0"], 100 * r["housing0"]),
            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.2, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7 if PRINT else 9},
        )
        if not PRINT or r["geo"] in {"PT", "ES", "IE", "NL", "DE", "BG", "HU", "EL"}:
            dy = -1.4 if r["geo"] in {"BE", "AT"} else 0.4
            ax.text(100 * r["food1"] + 0.4, 100 * r["housing1"] + dy, r["geo"], fontsize=5.5 if PRINT else 8, color=INK)
    ax.set_xlim(8, lim)
    ax.set_ylim(5, 45)
    ax.set_xlabel("Food, % of the poorest fifth's cash budget")
    ax.set_ylabel("Housing (rent, repairs, water, energy),\n% of the poorest fifth's cash budget")
    ax.set_title("The poorest fifth's budget moved from food to housing")
    ax.plot([], [], color=HOUSING, lw=1.5, label="housing overtook food")
    ax.plot([], [], color="#9ec5f0", lw=1.5, label="housing above food in both waves")
    ax.plot([], [], color=FOOD, lw=1.5, label="food above housing in the last wave")
    ax.legend(loc="upper right")
    source(fig, SOURCE + "\nArrows run from each country's first survey wave (1988 to 2010) to its last (2015 or 2020).")
    save(fig, "fig3_poorest_fifth_paths")


def fig4_multiplier() -> None:
    p = pd.read_csv(RES / "poorest_fifth_paths.csv").sort_values("multiplier1")
    fig, ax = plt.subplots(figsize=size(0.82))
    y = np.arange(len(p))
    ax.hlines(y, p["multiplier0"], p["multiplier1"], color=GRID, lw=3)
    ax.scatter(p["multiplier0"], y, s=28, facecolor="white", edgecolor=FOOD, lw=1.4, zorder=3, label="first survey wave")
    ax.scatter(p["multiplier1"], y, s=28, color=FOOD, zorder=3, label="last survey wave")
    ax.axvline(3, color=MUTED, lw=0.8, ls=":")
    ax.text(3.05, len(p) - 0.6, "×3, the 1963 U.S. rule", color=MUTED, fontsize=6 if PRINT else 8.5, va="top")
    ax.set_yticks(y)
    labels = [f"{n} ({int(a)}-{str(int(b))[2:]})" for n, a, b in zip(p["name"], p["t0"], p["t1"], strict=True)]
    ax.set_yticklabels(labels, fontsize=6 if PRINT else 8.5)
    ax.set_xlabel("Cash budget of the poorest fifth ÷ its food spending")
    ax.set_title("The multiplier that turns a food basket into a budget kept rising")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    source(fig)
    save(fig, "fig4_multiplier")


def fig5_rent() -> None:
    r = pd.read_csv(RES / "rent_quantity_price.csv")
    fig, ax = plt.subplots(figsize=size(0.7))
    lo, hi = 0.7, 30
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=":")
    ax.text(1.62, 1.36, "dotted line: the share grew\nonly as fast as the price", color=MUTED, fontsize=6 if PRINT else 8.5, ha="left", va="top")
    ax.scatter(r["rent_rel_price"], r["rent_share_ratio"], s=30, color=RENT, zorder=3)
    for _, row in r.iterrows():
        if not PRINT or row["geo"] in {"EE", "IE", "ES", "PT", "LT", "DE", "SK", "HR"}:
            dy = 0.9 if row["geo"] in {"SK", "NL"} else 1.04
            ax.text(row["rent_rel_price"] * 1.02, row["rent_share_ratio"] * dy, row["geo"], fontsize=5.5 if PRINT else 8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 2.6)
    ax.set_ylim(0.7, hi)
    ticks = [0.8, 1, 1.5, 2, 3, 5, 10, 20]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"×{t:g}" for t in ticks])
    ax.set_xticks([0.8, 1, 1.25, 1.5, 2, 2.5])
    ax.set_xticklabels(["×0.8", "×1", "×1.25", "×1.5", "×2", "×2.5"])
    ax.set_xlabel("Change in the price of rent relative to all prices (HICP)")
    ax.set_ylabel("Change in the poorest fifth's rent share")
    ax.set_title("Rent took more of the poorest budgets because more of them rent")
    source(
        fig,
        "Source: Eurostat household budget surveys (hbs_str_t223) and HICP (prc_hicp_aind); author's calculations. "
        "First wave from 1999 to the last wave, by country.",
    )
    save(fig, "fig5_rent_quantity_price")


def fig7_deprivation() -> None:
    d = pd.read_csv(RES / "deprivation_2025.csv")
    d = d.sort_values("meal")
    fig, ax = plt.subplots(figsize=size(0.95))
    y = np.arange(len(d))
    lo = d[["meal", "warm", "arrears_utilities"]].min(axis=1)
    hi = d[["meal", "warm", "arrears_utilities"]].max(axis=1)
    ax.hlines(y, lo, hi, color=GRID, lw=2.5)
    ax.scatter(d["meal"], y, s=26, color=FOOD, zorder=3, label="cannot afford meat, fish or equivalent every second day")
    ax.scatter(d["warm"], y, s=26, color=HOUSING, zorder=3, label="cannot keep the home warm")
    ax.scatter(d["arrears_utilities"], y, s=26, color=ENERGY, marker="D", zorder=3, label="in arrears on utility bills")
    labels = [("EU27" if g == "EU27_2020" else n) for g, n in zip(d["geo"], d["name"], strict=True)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6 if PRINT else 8.5)
    for t in ax.get_yticklabels():
        if t.get_text() == "EU27":
            t.set_fontweight("bold")
    ax.set_xlabel("% of people below the poverty line, 2025")
    ax.set_title("Below the poverty line, warmth and bills fail as often as food")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.07), ncol=1, fontsize=6 if PRINT else 8.5)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(d) - 0.3)
    fig.text(
        0.01,
        -0.13,
        "Source: Eurostat EU-SILC (ilc_mdes03, ilc_mdes01, ilc_mdes07); poverty line 60% of the national median income.",
        fontsize=6 if PRINT else 8,
        color=MUTED,
        ha="left",
        va="top",
    )
    save(fig, "fig7_deprivation_items")


def fig6_ranks() -> None:
    p = pd.read_csv(RES / "poverty_before_after.csv").sort_values("name")
    # Positions break ties by name so tied countries do not print on top of each other.
    p["pos_before"] = p["before"].rank(method="first")
    p["pos_after"] = p["after"].rank(method="first")
    fig, ax = plt.subplots(figsize=size(0.95))
    for _, r in p.iterrows():
        move = r["rank_after"] - r["rank_before"]
        col = HOUSING if move >= 5 else (FOOD if move <= -5 else "#bdbdbd")
        lw = 1.8 if abs(move) >= 5 else 0.9
        ax.plot([0, 1], [r["pos_before"], r["pos_after"]], color=col, lw=lw)
        ax.text(-0.03, r["pos_before"], f"{r['name']} {r['before']:.1f}", ha="right", va="center", fontsize=6 if PRINT else 8, color=INK)
        ax.text(1.03, r["pos_after"], f"{r['after']:.1f} {r['name']}", ha="left", va="center", fontsize=6 if PRINT else 8, color=INK)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(len(p) + 0.6, -0.6)
    ax.axis("off")
    ax.text(0, -0.4, "Poverty rate, %", ha="center", fontweight="bold", fontsize=7 if PRINT else 10)
    ax.text(1, -0.4, "After housing costs, %", ha="center", fontweight="bold", fontsize=7 if PRINT else 10)
    ax.set_title("Count the rent and the ranking of who is poor changes", pad=22)
    source(
        fig,
        "Source: Eurostat EU-SILC 2025 (ilc_li02, ilc_li45). Both rates use the standard threshold, 60% of the median income before housing\n"
        "costs; the second compares it with income after housing costs. Lowest rate at the top.\n"
        "Blue: 5 or more places worse; orange: 5 or more better.",
    )
    save(fig, "fig6_poverty_ranks")


def fig8_wage_paths() -> None:
    w = pd.read_csv(RES / "wages_paths.csv")
    fig, axes = plt.subplots(1, 2, figsize=size(0.48), gridspec_kw={"width_ratios": [1.7, 1]})
    colours = {"all": INK, "food": FOOD, "rent": RENT, "energy": ENERGY, "houses": HOUSING}
    names = {"all": "all items", "food": "food", "rent": "rent (HICP)", "energy": "household energy", "houses": "house prices"}
    for ax, panel in zip(axes, ["2000", "2010"], strict=True):
        d = w[w["panel"].astype(str) == panel]
        for g in [g for g in names if g in set(d["good"])]:
            dd = d[d["good"] == g]
            ax.plot(dd["year"], dd["index"], color=colours[g], lw=2.2 if g in {"food", "rent", "houses"} else 1.5, label=names[g])
        ax.set_xticks([2000, 2005, 2010, 2015, 2020] if panel == "2000" else [2010, 2014, 2018, 2022])
        ax.axhline(100, color=MUTED, lw=0.8)
        n = int(d["n"].iloc[0])
        ax.set_title(f"Base {panel} = 100, median of {n} member states", fontsize=7.5 if PRINT else 10.5)
        ax.legend(loc="lower left" if panel == "2000" else "upper left", fontsize=6 if PRINT else 8.5)
    axes[0].set_ylabel("What the low net wage buys")
    fig.suptitle(
        "From 2000 a low wage gained on food and rent, from 2010 it lost on food and houses",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=8.5 if PRINT else 12.5,
    )
    fig.tight_layout()
    source(
        fig,
        "Source: Eurostat net earnings (earn_nt_net, single worker at 67% of the average wage, national currency), HICP (prc_hicp_aind) and\n"
        "house price index (prc_hpi_a); author's calculations. Net earnings end in 2023 because the series breaks in 2024.",
    )
    save(fig, "fig8_wage_paths")


def fig9_wage_countries() -> None:
    d = pd.read_csv(RES / "wages_low_2010_2023.csv").dropna(subset=["food", "rent", "houses"])
    d["name"] = d["geo"].map(lambda c: NAME_OF.get(c, c))
    d = d.sort_values("houses")
    fig, ax = plt.subplots(figsize=size(0.95))
    y = np.arange(len(d))
    cols = ["food", "rent", "energy", "houses"]
    lo = 1 + d[cols].min(axis=1)
    hi = 1 + d[cols].max(axis=1)
    ax.hlines(y, lo, hi, color=GRID, lw=2.5)
    ax.scatter(1 + d["food"], y, s=24, color=FOOD, zorder=3, label="food")
    ax.scatter(1 + d["rent"], y, s=24, color=RENT, zorder=3, label="rent (HICP)")
    ax.scatter(1 + d["energy"], y, s=22, color=ENERGY, marker="D", zorder=3, label="household energy")
    ax.scatter(1 + d["houses"], y, s=30, color=HOUSING, marker="s", zorder=3, label="house prices")
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(d["name"], fontsize=6 if PRINT else 8.5)
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["-50%", "-25%", "0", "+25%", "+50%", "+100%", "+150%"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Change in what the low net wage buys, 2010-2023 (log scale)")
    ax.set_title("Country by country, house prices and rent tell different stories")
    ax.legend(loc="lower right", fontsize=6 if PRINT else 8.5)
    ax.grid(axis="y", visible=False)
    source(
        fig,
        "Source: Eurostat earn_nt_net, prc_hicp_aind, prc_hpi_a; author's calculations.\n"
        "Sorted by house prices. States without a full 2010-2023 series are left out.",
    )
    save(fig, "fig9_wage_countries")


def main() -> None:
    fig1_engel_curves()
    fig2_shifts()
    fig3_paths()
    fig4_multiplier()
    fig5_rent()
    fig6_ranks()
    fig7_deprivation()
    fig8_wage_paths()
    fig9_wage_countries()


if __name__ == "__main__":
    main()
