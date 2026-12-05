"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Medium versions (PNG, with title, subtitle and credit) go to ``publication_figures/``. Print versions
(PDF, 4.6 inches wide, no title, line styles that survive greyscale) go to ``figures/print/``; their
captions belong to the book's LaTeX source.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from regions import EU_CENTRES, US_NAMES  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
LIGHT_BLUE, LIGHT_ORANGE = "#cde2fb", "#fbd5c4"
COL = {"Europe": BLUE, "US": ORANGE}
LIGHT = {"Europe": LIGHT_BLUE, "US": LIGHT_ORANGE}
LS = {"Europe": "-", "US": "--"}
MK = {"Europe": "o", "US": "s"}
LABEL = {"Europe": "Europe (28 countries)", "US": "Contiguous US (9 regions)"}
MONTHS = "JFMAMJJASOND"
CREDIT = (
    "Data: Bloomfield, Brayshaw & Charlton-Perez (2020), University of Reading, doi:10.17864/1947.272; "
    "Campbell, Bracken et al. (2024), PNNL, doi:10.5281/zenodo.16414713.\n"
    "Code: Medium-Blog/wind-solar-droughts. Figure: Diogo Ribeiro."
)

BASE = {
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "legend.frameon": False,
}
MEDIUM = {**BASE, "font.size": 10, "savefig.dpi": 200}
PRINT = {**BASE, "font.size": 7.5, "savefig.dpi": 600, "axes.linewidth": 0.6, "lines.linewidth": 1.1}


def frame(fig, title: str, subtitle: str, top_in: float = 0.95, bottom_in: float = 1.1) -> None:
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.38 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.01, 0.12 / h, CREDIT, fontsize=6.8, color=MUTED, ha="left", va="bottom", linespacing=1.4)


def save(fig, name: str, medium: bool) -> None:
    if medium:
        OUT_MEDIUM.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_MEDIUM / f"{name}.png")
    else:
        OUT_PRINT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_PRINT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def grid(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_season(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.0) if medium else (4.6, 2.3))
        m = np.arange(1, 13)
        ax = axes[0]
        for c in ("Europe", "US"):
            mm = r["means"][c]
            ax.plot(m, mm["month_wind"], color=COL[c], ls=LS[c], marker=MK[c], ms=3, label=f"{c}, wind")
            ax.plot(m, mm["month_solar"], color=COL[c], ls=LS[c], marker=MK[c], ms=3, mfc="white", alpha=0.75)
        ax.set_xticks(m, list(MONTHS))
        ax.set_ylabel("Mean capacity factor")
        ax.set_title("Wind (filled) and solar (open), all regions pooled", fontsize=9, color=INK2, loc="left")
        ax.legend(
            [plt.Line2D([], [], color=COL[c], ls=LS[c], marker=MK[c], ms=3) for c in ("Europe", "US")],
            ["Europe", "US"],
            loc="lower left",
            fontsize=8 if medium else 6,
        )
        grid(ax)
        ax = axes[1]
        for c in ("Europe", "US"):
            mm = r["means"][c]
            ax.fill_between(
                m,
                np.array(mm["month_drought_q10"]) * 100,
                np.array(mm["month_drought_q90"]) * 100,
                color=LIGHT[c],
                alpha=0.6,
                lw=0,
            )
            ax.plot(
                m,
                np.array(mm["month_drought_median"]) * 100,
                color=COL[c],
                ls=LS[c],
                marker=MK[c],
                ms=3,
                label=LABEL[c],
            )
        ax.set_xticks(m, list(MONTHS))
        ax.set_ylabel("Share of days in drought (%)")
        ax.set_title("Drought days by month: median region, 10th-90th band", fontsize=9, color=INK2, loc="left")
        ax.legend(loc="upper center", fontsize=8 if medium else 6.5)
        grid(ax)
        if medium:
            frame(
                fig,
                "Europe's drought days come in winter, the US's are fewer and spread through the year",
                "Daily output of equal wind and solar capacity in each region, 1980-2019. A drought day is one below\n"
                "half of the region's own long-run mean.",
            )
            fig.subplots_adjust(wspace=0.28)
        else:
            fig.tight_layout()
        save(fig, "fig1_season", medium)


def fig_copula(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(
            1, 2, figsize=(9.5, 6.2) if medium else (4.6, 3.4), gridspec_kw={"width_ratios": [28, 15]}
        )
        for ax, c in zip(axes, ("Europe", "US"), strict=True):
            t = pd.DataFrame(r["copula"][c]).sort_values("ratio_q10")
            y = np.arange(len(t))
            names = [EU_CENTRES[x][0] if c == "Europe" else US_NAMES[x] for x in t.region]
            ax.hlines(y, t.ratio_q10_lo, t.ratio_q10_hi, color=COL[c], lw=1.2, alpha=0.6)
            ax.plot(t.ratio_q10, y, "o", color=COL[c], ms=4, label="Observed, 90% block bootstrap")
            ax.plot(t.ratio_gauss_q10, y, "|", color=INK, ms=7, mew=1.3, label="Gaussian copula, same correlation")
            ax.axvline(1, color=MUTED, lw=0.8, ls=":")
            ax.set_yticks(y, names, fontsize=7.5 if medium else 5.5)
            ax.set_title(LABEL[c], fontsize=9, color=INK2, loc="left")
            ax.set_xlabel("Joint lowest-decile days / independence")
            ax.grid(axis="x", color=GRID, lw=0.6)
        axes[0].legend(loc="lower right", fontsize=7 if medium else 5, borderaxespad=0.2)
        if medium:
            frame(
                fig,
                "In Europe wind and sun rarely fail on the same day, "
                "in most of the US they fail together more than by chance",
                "Days when both are in their lowest tenth for the "
                "calendar month, against the 1% expected if they were\n"
                "independent. Below 1, the two fail on different "
                "days. Ticks: a Gaussian copula with the same correlation.",
            )
            fig.subplots_adjust(wspace=0.55, left=0.16)
        else:
            fig.tight_layout()
        save(fig, "fig2_copula", medium)


def fig_runs(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(8.0, 5.2) if medium else (4.6, 2.6))
        for c in ("Europe", "US"):
            k = np.array(r["runs"][c]["survival_k"])
            obs = np.array(r["runs"][c]["survival_obs"])
            hom = np.array(r["runs"][c]["survival_hom"])
            sea = np.array(r["runs"][c]["survival_sea"])
            ok = obs > 0
            ax.plot(k[ok], obs[ok], color=COL[c], ls="-", marker=MK[c], ms=4, label=f"{c}, observed")
            ax.plot(k[hom > 0], hom[hom > 0], color=COL[c], ls=":", lw=1.2, label=f"{c}, one-day memory")
            ax.plot(
                k[sea > 0],
                sea[sea > 0],
                color=COL[c],
                ls="--",
                lw=1.0,
                alpha=0.8,
                label=f"{c}, one-day memory with seasons",
            )
        ax.set_yscale("log")
        ax.set_xlabel("Spell length k (days)")
        ax.set_ylabel("Share of drought spells lasting k days or more")
        grid(ax)
        ax.legend(fontsize=8 if medium else 6)
        if medium:
            frame(
                fig,
                "Europe's long droughts outlast what one day of memory and the seasons can explain",
                "Lengths of every run of drought days in every "
                "region, 1980-2019, against two-state Markov chains fitted\n"
                "to the same days: constant transition probabilities (dotted) and one set per calendar month (dashed).",
            )
        else:
            fig.tight_layout()
        save(fig, "fig3_runs", medium)


def fig_space(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.0) if medium else (4.6, 2.4))
        ax = axes[0]
        for c in ("Europe", "US"):
            p = pd.DataFrame(r["space"][c]["pairs"])
            ax.scatter(p.km, p.lambda_e, s=8 if medium else 3, color=COL[c], alpha=0.45, lw=0, marker=MK[c])
            a, L = r["space"][c]["fit_e"]
            dd = np.linspace(0, p.km.max(), 200)
            ax.plot(
                dd,
                0.1 + a * np.exp(-dd / L),
                color=COL[c],
                ls=LS[c],
                label=f"{c}: excess halves every {L * np.log(2):,.0f} km",
            )
        ax.axhline(0.1, color=MUTED, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1] * 0.98, 0.105, "independence", ha="right", va="bottom", fontsize=7, color=MUTED)
        ax.set_xlabel("Distance between region centres (km)")
        ax.set_ylabel("Both in lowest decile, given one is")
        ax.legend(fontsize=8 if medium else 6)
        grid(ax)
        ax = axes[1]
        for c in ("Europe", "US"):
            pool = r["space"][c]["pooling"]
            k = np.array([int(x) for x in pool])
            v = np.array(list(pool.values())) * 365.25
            ax.plot(k, v, color=COL[c], ls=LS[c], marker=MK[c], ms=3, label=LABEL[c])
        ax.set_xlabel("Regions pooled, equal capacity each")
        ax.set_ylabel("Drought days per year")
        ax.legend(fontsize=8 if medium else 6)
        grid(ax)
        if medium:
            frame(
                fig,
                "Distance breaks the link between regions, and pooling removes most drought days",
                "Left: for each pair of regions, the chance that both have a lowest-tenth day of combined output when\n"
                "one does. Right: drought days per year for random sets of k regions pooled with equal capacity.",
            )
            fig.subplots_adjust(wspace=0.3)
        else:
            fig.tight_layout()
        save(fig, "fig4_space", medium)


def fig_extremes(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(9.0, 5.0) if medium else (4.6, 2.5))
        for c in ("Europe", "US"):
            e = r["extremes"][c]
            ax.plot(e["years"], e["minima"], color=COL[c], ls=LS[c], marker=MK[c], ms=3, label=LABEL[c])
            for T, a in ((10, 0.9), (50, 0.5)):
                lv = e["return_levels"][str(T)] if str(T) in e["return_levels"] else e["return_levels"][T]
                ax.axhline(lv, color=COL[c], lw=0.8, ls=":", alpha=a)
                ax.text(e["years"][-1] + 0.6, lv, f"{T}-yr", color=COL[c], fontsize=7, va="center")
        ax.set_xlabel("Year starting in July")
        ax.set_ylabel("Worst 7-day output / long-run mean")
        ax.legend(fontsize=8 if medium else 6, loc="lower left")
        grid(ax)
        if medium:
            frame(
                fig,
                "The worst week of each year, for a whole continent pooled",
                "Lowest 7-day mean of combined output, all regions "
                "pooled with equal capacity, as a share of the long-run\n"
                "mean. Dotted lines: 10- and 50-year return levels of a GEV fitted to the 39 yearly minima.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig5_extremes", medium)


def main() -> None:
    r = json.loads((RES / "results.json").read_text())
    for medium in (True, False):
        fig_season(r, medium)
        fig_copula(r, medium)
        fig_runs(r, medium)
        fig_space(r, medium)
        fig_extremes(r, medium)


if __name__ == "__main__":
    main()
