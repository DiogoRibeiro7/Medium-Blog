"""Three figures for the article, drawn from results/summary.json (run wcb_numbers.py first).

python figures.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "publication_figures"
S = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))
PRINT = os.environ.get("BOOKFIG_MEDIA") == "print"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"conventional": "#9a9a9a", "cr1": "#257de0", "wcr": "#f47230", "wcu": "#00b894", "ri": "#6a4ce2"}
LAB = {"conventional": "conventional SE", "cr1": "cluster-robust (CR1)", "wcr": "wild bootstrap, null imposed (WCR)",
       "wcu": "wild bootstrap, unrestricted (WCU)", "ri": "randomization inference"}  # fmt: skip
SOURCE = "Data: Penn World Table 10.01 (Feenstra, Inklaar and Timmer). Analysis and figure: Diogo Ribeiro"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK})  # fmt: skip


def finish(fig, name, title, subtitle, top):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", fontsize=9.6, color=INK2)
    fig.text(0.01, 0.008, SOURCE, ha="left", va="bottom", fontsize=7.8, color=INK2)
    fig.subplots_adjust(top=top)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def fig_rejection():
    groups = [("placebo_10", "10 countries"), ("placebo_21", "21 countries"), ("placebo_big", "84 countries")]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 5.0), sharey=True)
    for ax, (key, title) in zip(axes, groups, strict=True):
        rows = S[key]
        x = np.array([r["G1"] for r in rows])
        reps = rows[0]["reps"]
        band = 1.96 * math.sqrt(0.05 * 0.95 / reps)
        ax.axhspan(0.05 - band, 0.05 + band, color="#eef4fc", lw=0, zorder=0)
        ax.axhline(0.05, color=AXIS, lw=1, zorder=1)
        for m in ("conventional", "cr1", "wcu", "wcr", "ri"):
            ax.plot(x, [r[m] for r in rows], "o-", color=COL[m], lw=2, ms=5, zorder=3, label=LAB[m])
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(f"{title}, {reps:,} placebo draws each", loc="left")
        ax.set_xlabel("Countries given the placebo reform")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Share of placebo reforms called significant at 5%")
    axes[0].set_ylim(0, 0.9)
    axes[0].text(1.05, 0.065, "5%", color=INK2, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.8, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.035))  # fmt: skip
    fig.subplots_adjust(wspace=0.12, bottom=0.27, left=0.08, right=0.98)
    title = "With few treated countries, the cluster-robust test finds reforms that do not exist"
    sub = (
        "Fake reforms assigned to random countries and years in growth of GDP per person, 1970-2019. Every effect "
        "is zero, so a valid 5% test\nrejects 5% of the time (shaded: Monte Carlo band). The number of treated "
        "countries, not of countries, decides which methods hold."
    )
    finish(fig, "fig1_placebo_rejections", title, sub, top=0.79)


def fig_germany():
    pl = sorted(S["germany_placements"], key=lambda r: r["t"])
    g = S["germany"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axes[0]
    crit = float(stats.t.ppf(0.975, 20))
    ax.axvspan(-crit, crit, color="#f1f1f1", lw=0, zorder=0)
    for i, r in enumerate(pl):
        is_de = r["country"] == "DEU"
        ax.plot([0, r["t"]], [i, i], color=COL["cr1"] if is_de else AXIS, lw=1.6 if is_de else 1.0, zorder=1)
        ax.plot(r["t"], i, "o", color=COL["cr1"] if is_de else "#7a7a7a", ms=7 if is_de else 5, zorder=2)
    ax.set_xlim(-10.5, 10.5)
    ax.set_yticks(range(len(pl)))
    ax.set_yticklabels([r["country"] for r in pl], fontsize=8)
    for lab, r in zip(ax.get_yticklabels(), pl, strict=True):
        if r["country"] == "DEU":
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("CR1 t statistic of a 2005 step in that country")
    ax.set_title("The 2005 step given to each country in turn", loc="left")
    n_sig = sum(r["p_cr1"] < 0.05 for r in pl)
    ax.text(0, len(pl) + 0.2, f"inside: |t| < {crit:.2f}\n{n_sig} of {len(pl)} countries fall outside", ha="center",
            va="bottom", fontsize=8.2, color=INK2)  # fmt: skip
    ax.set_ylim(-0.8, len(pl) + 2.2)
    ax.grid(axis="x", color=GRID, lw=0.6)

    ax = axes[1]
    bins = np.linspace(0, 8, 65)
    for key, m in (("t_star_wcu", "wcu"), ("t_star_wcr", "wcr")):
        vals = np.abs(np.array(g[key]))
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=2, color=COL[m], label=LAB[m])
    ax.axvline(abs(g["t"]), color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(abs(g["t"]) + 0.1, ax.get_ylim()[1] * 0.92, f"Germany |t| = {abs(g['t']):.2f}", fontsize=8.6, color=INK)
    ax.set_xlabel("|t*| in 9,999 bootstrap samples")
    ax.set_ylabel("density")
    ax.set_title("Two wild bootstraps of the German t statistic", loc="left")
    ax.legend(frameon=False, fontsize=8.6, labelcolor=INK, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    ax.grid(axis="y", color=GRID, lw=0.6)
    box = f"p-values\nCR1 {g['cr1']:.4f}\nWCU {g['wcu']:.3f}\nWCR {g['wcr']:.3f}\nrandomization {g['ri']:.3f}"
    ax.text(0.98, 0.5, box, transform=ax.transAxes, ha="right", va="top", fontsize=8.6, color=INK)
    fig.subplots_adjust(wspace=0.22, bottom=0.15, left=0.06, right=0.98)
    sub = (
        "Persons engaged per 100 people, 21 countries, 1991-2019, country and year effects. Left: the same step "
        "assigned to every country. Right: with one\ntreated cluster the unrestricted bootstrap sits near zero and "
        "rejects, the restricted one centres on the observed t and cannot."
    )
    finish(fig, "fig2_germany_one_treated", "One treated country: Germany's employment rate after 2005", sub, top=0.80)


def fig_spread_power():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9))
    ax = axes[0]
    for key, lab, col in (("placebo_10", "10 countries", "#9dc8f7"), ("placebo_21", "21 countries", "#257de0"),
                          ("placebo_big", "84 countries", "#0e3d7e")):  # fmt: skip
        rows = S[key]
        x = [r["G1"] for r in rows]
        y = [r["sd_b"] / r["mean_se_cr1"] for r in rows]
        ax.plot(x, y, "o-", color=col, lw=2, ms=5)
        ax.text(x[0] * 1.08, y[0], lab, fontsize=8.6, color=INK, va="center")
    ax.axhline(1, color=AXIS, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 25, 48])
    ax.set_xticklabels(["1", "2", "3", "5", "10", "25", "48"])
    ax.minorticks_off()
    ax.set_xlabel("Countries given the placebo reform")
    ax.set_ylabel("Spread of the estimate / average CR1 standard error")
    ax.set_title("How far CR1 understates the spread", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)

    ax = axes[1]
    rows = S["power_21"]
    for eff, ls in ((1.0, "-"), (0.5, (0, (3, 2)))):
        sub = [r for r in rows if r["effect"] == eff]
        x = [r["G1"] for r in sub]
        for m in ("wcr", "ri"):
            y = [r[m] for r in sub]
            name = "WCR" if m == "wcr" else "randomization inference"
            ax.plot(x, y, color=COL[m], lw=2, ls=ls, marker="o", ms=4, label=f"{name}, effect +{eff:.1f} point")
    ax.axhline(0.05, color=AXIS, lw=1)
    ax.set_xlim(0.5, 10.5)
    ax.legend(frameon=False, fontsize=8.4, labelcolor=INK, loc="upper left")
    ax.set_ylim(0, 0.85)
    ax.set_xticks([1, 2, 3, 4, 6, 8, 10])
    ax.set_xlabel("Countries with a real reform (of 21)")
    ax.set_ylabel("Share of real effects detected at 5%")
    ax.set_title("What the valid tests can detect", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.subplots_adjust(wspace=0.3, bottom=0.16, left=0.08, right=0.97)
    sub = (
        "Left: standard deviation of the placebo estimates divided by the average CR1 standard error (1 means CR1 "
        "is right). Right: reforms that\nraise growth by 0.5 or 1.0 points a year from adoption, 21 countries, "
        "tested by the two methods that hold their size."
    )
    finish(fig, "fig3_spread_and_power", "The price of honest inference with few treated countries", sub, top=0.80)


if __name__ == "__main__":
    fig_rejection()
    fig_germany()
    fig_spread_power()
