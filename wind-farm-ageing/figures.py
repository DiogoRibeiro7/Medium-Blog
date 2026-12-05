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

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
LIGHT_BLUE, LIGHT_ORANGE = "#cde2fb", "#fbd5c4"
COL = {"Denmark": BLUE, "US": ORANGE}
LIGHT = {"Denmark": LIGHT_BLUE, "US": LIGHT_ORANGE}
LS = {"Denmark": "-", "US": "--"}
MK = {"Denmark": "o", "US": "s"}
LABEL = {"Denmark": "Denmark, decommissioned turbines", "US": "US, plants of the 2020 fleet"}
CREDIT = (
    "Data: Danish Energy Agency, master data register of wind turbines; EIA-923 and EIA-860; "
    "PNNL (doi:10.5281/zenodo.16414713); University of Reading (doi:10.17864/1947.272).\n"
    "Code: Medium-Blog/wind-farm-ageing. Figure: Diogo Ribeiro."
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


def pct_axis(ax, axis: str = "y") -> None:
    """Label an axis that holds log values with round percentage changes. Call after plotting."""
    lim = ax.get_ylim() if axis == "y" else ax.get_xlim()
    lo, hi = (100 * (np.exp(v) - 1) for v in lim)
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50) if (hi - lo) / s <= 8)
    first = np.floor(lo / step) * step
    first += step if lo - first > 0.4 * step else 0
    ticks = np.arange(first, hi + 1e-9, step)
    pos = np.log1p(ticks / 100)
    lim = (min(lim[0], pos[0] - 0.01), lim[1])
    labels = [f"{t:+.0f}%" if t else "0%" for t in ticks]
    if axis == "y":
        ax.set_yticks(pos, labels)
        ax.set_ylim(lim)
    else:
        ax.set_xticks(pos, labels)
        ax.set_xlim(lim)


def fig_weather(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8) if medium else (4.6, 2.3), sharey=True)
        for ax, c in zip(axes, ("Denmark", "US"), strict=True):
            y = r[f"{c}_years"]
            ax.plot(y["year"], y["o"], color=COL[c], marker=MK[c], ms=3, label="Metered output")
            ax.plot(y["year"], y["w"], color=INK2, ls=":", lw=1.2, label="Weather index")
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_title(LABEL[c], fontsize=9, color=INK2, loc="left")
            grid(ax)
        pct_axis(axes[0])
        axes[0].set_ylabel("Relative to the unit's own average")
        axes[1].legend(fontsize=8 if medium else 6, loc="lower left")
        if medium:
            frame(
                fig,
                "Within each unit, output follows the weather from year to year and slips below it with time",
                "Yearly mean of every turbine's or plant's log output and log weather index, each measured from"
                " its own average\n(Denmark: national index for the 2017 fleet; US: each plant's own simulation).",
            )
            fig.subplots_adjust(wspace=0.12)
        else:
            fig.tight_layout()
        save(fig, "fig1_weather", medium)


def fig_profiles(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(8.5, 5.0) if medium else (4.6, 2.6))
        for c in ("Denmark", "US"):
            p = r["profiles"][f"{c}_mixed"]
            a = np.array(p["age"])
            ax.fill_between(a, p["lo"], p["hi"], color=LIGHT[c], alpha=0.7, lw=0)
            ax.plot(a, p["mean"], color=COL[c], ls=LS[c], marker=MK[c], ms=3, label=LABEL[c])
            b = p["slope"]
            ax.plot(a, b * a + (np.mean(p["mean"][:5]) - b * np.mean(a[:5])), color=COL[c], lw=0.8, alpha=0.6)
        pct_axis(ax)
        ax.set_xlabel("Age (years since commissioning)")
        ax.set_ylabel("Output relative to the unit's own level")
        ax.legend(fontsize=8 if medium else 6, loc="lower left")
        grid(ax)
        if medium:
            frame(
                fig,
                "A flat start, then a decline that steepens with age",
                "Mean log output by age, net of the weather (fitted elasticity) and of each unit's own"
                " intercept from the mixed model,\nwith 95% intervals. Thin lines: the mixed model's single slope.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig2_profiles", medium)


def fig_pooling(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8) if medium else (4.6, 2.3))
        for ax, c in zip(axes, ("Denmark", "US"), strict=True):
            p = r[f"{c}_pooling"]
            ols, blup = np.expm1(np.array(p["ols"])), np.expm1(np.array(p["blup"]))
            lo, hi = np.quantile(ols, [0.005, 0.995])
            bins = np.linspace(lo, hi, 50)
            ax.hist(ols, bins=bins, color=GRID, edgecolor="white", lw=0.3, label="Each unit on its own")
            ax.hist(blup, bins=bins, histtype="step", color=COL[c], lw=1.6, label="Mixed model")
            ax.axvline(0, color=MUTED, lw=0.8, ls=":")
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:+.0f}%"))
            ax.set_title(LABEL[c], fontsize=9, color=INK2, loc="left")
            ax.set_xlabel("Change in output per year of age")
            grid(ax)
        axes[0].set_ylabel("Units")
        axes[0].legend(fontsize=8 if medium else 6, loc="upper left")
        if medium:
            frame(
                fig,
                "Partial pooling pulls the noisy slopes towards the fleet",
                "Age slope of every unit with six or more years: fitted separately (grey) and from the mixed model's"
                " random slopes (line).",
            )
            fig.subplots_adjust(wspace=0.25)
        else:
            fig.tight_layout()
        save(fig, "fig3_pooling", medium)


def fig_cohorts(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(8.5, 4.8) if medium else (4.6, 2.4))
        ticks, labels, y = [], [], 0
        for c in ("Denmark", "US"):
            for row in r[f"{c}_cohorts"]:
                b, se = row["slope"], row["se"]
                ax.plot([np.expm1(b - 1.96 * se), np.expm1(b + 1.96 * se)], [y, y], color=COL[c], lw=2)
                ax.plot(np.expm1(b), y, MK[c], color=COL[c], ms=6)
                ticks.append(y)
                labels.append(f"{c}, built {row['cohort']} ({row['units']})")
                y -= 1
            y -= 0.6
        ax.set_yticks(ticks, labels, fontsize=8 if medium else 6)
        ax.axvline(0, color=MUTED, lw=0.8, ls=":")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:+.1f}%"))
        ax.set_xlabel("Change in output per year of age (95% interval)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        if medium:
            frame(
                fig,
                "Newer US plants decline more slowly, Danish cohorts all decline at about the same rate",
                "Age slope by commissioning cohort, mixed model with the weather index. Number of units in brackets.",
            )
            fig.subplots_adjust(left=0.3)
        else:
            fig.tight_layout()
        save(fig, "fig4_cohorts", medium)


def fig_apc(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8) if medium else (4.6, 2.3))
        for ax, c in zip(axes, ("Denmark", "US"), strict=True):
            p = r["profiles"][f"{c}_mixed"]
            a = np.array(p["age"])
            m = np.array(p["mean"])
            m = m - m[(a >= 3) & (a <= 5)].mean()
            ax.plot(a, m, color=COL[c], marker=MK[c], ms=3, label="Weather index, no year effects")
            q = r[f"{c}_anchored"]
            ax.plot(q["age"], q["v"], color=INK, ls="--", lw=1.2, label="Year effects, ages 3-5 held level")
            pct_axis(ax)
            ax.set_title(c, fontsize=9, color=INK2, loc="left")
            ax.set_xlabel("Age")
            grid(ax)
        axes[0].set_ylabel("Output relative to ages 3-5")
        axes[0].legend(fontsize=8 if medium else 6, loc="lower left")
        if medium:
            frame(
                fig,
                "Two ways round the age-period-cohort problem agree on the shape more than on the size",
                "Solid: weather index as the anchor, no calendar-year effects. Dashed: calendar-year effects,"
                " identified by assuming\nno change between ages 3 and 5. Both rescaled to zero over ages 3-5.",
            )
            fig.subplots_adjust(wspace=0.25)
        else:
            fig.tight_layout()
        save(fig, "fig5_apc", medium)


def fig_terminal(r: dict, medium: bool) -> None:
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(8.0, 4.6) if medium else (4.6, 2.4))
        t = r["terminal"]
        k, m, se = np.array(t["k"]), np.array(t["mean"]), np.array(t["se"])
        ax.errorbar(k, m, yerr=1.96 * se, color=BLUE, marker="o", ms=4, capsize=2, lw=1.2)
        ax.axhline(0, color=MUTED, lw=0.8, ls=":")
        ax.invert_xaxis()
        pct_axis(ax)
        ax.set_xlabel("Full years before decommissioning")
        ax.set_ylabel("Output relative to the turbine's own trend")
        grid(ax)
        if medium:
            frame(
                fig,
                "Danish turbines fall below their own trend in the years before they are taken down",
                "Mean residual of the mixed model (weather, unit intercept and unit age slope removed) by years left"
                " before decommissioning,\nwith 95% intervals.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig6_terminal", medium)


def main() -> None:
    r = json.loads((RES / "results.json").read_text())
    for medium in (True, False):
        fig_weather(r, medium)
        fig_profiles(r, medium)
        fig_pooling(r, medium)
        fig_cohorts(r, medium)
        fig_apc(r, medium)
        fig_terminal(r, medium)


if __name__ == "__main__":
    main()
