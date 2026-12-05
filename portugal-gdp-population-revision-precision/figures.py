"""Draw the five figures from results/results.json into publication_figures/.

python figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
R = json.loads((HERE / "results" / "results.json").read_text())

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 12.5,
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


def source(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8, color=MUTED, ha="left", va="top")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_two_populations() -> None:
    b = R["bases"]
    years = np.array(b["year"])
    na = np.array(b["na_population"]) / 1e6
    demo = np.array(b["resident_population"]) / 1e6
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.fill_between(years, na, demo, where=demo > na, color=ORANGE, alpha=0.15, linewidth=0)
    ax.plot(years, demo, color=ORANGE, lw=2, marker="o", ms=4, label="Demographic estimate (INE, June 2026)")
    ax.plot(years, na, color=BLUE, lw=2, marker="o", ms=4, label="Population inside the national accounts")
    gap = (demo[-1] - na[-1]) * 1e6
    ax.text(
        years[-1] - 0.15,
        (demo[-1] + na[-1]) / 2,
        f"{gap:,.0f}\nresidents\n({demo[-1] / na[-1] - 1:.1%})",
        color=INK,
        fontsize=9.5,
        ha="right",
        va="center",
    )
    ax.set_ylabel("Million people, annual average")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) if y % 2 else "" for y in years])
    ax.set_title("Portugal has two official populations from 2022 onward")
    ax.legend(loc="upper left")
    source(fig, "Source: Eurostat nama_10_pe and demo_gind, retrieved 5 December 2026.")
    save(fig, "fig1_two_populations")


def fig2_wage_ratio() -> None:
    t = R["wage_drift"]["table"]
    fits = R["wage_drift"]["fits"]
    years = np.array(t["year"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(2021.5, 2025.5, color=GRID, alpha=0.6, linewidth=0)
    ax.text(2021.65, 1.272, "population gap open", color=MUTED, fontsize=9)
    ax.plot(years, fits["level"]["fitted"], color=ORANGE, lw=2, ls="--", label=f"Level model: φ = {R['wage_drift']['level']['median']:.2f}")
    ax.plot(years, fits["trend"]["fitted"], color=BLUE, lw=2, label=f"Trend model: φ = {R['wage_drift']['trend']['median']:.2f}")
    ax.plot(years, fits["trend"]["baseline"], color=BLUE, lw=1, ls=":", label="Trend alone, as if there were no gap")
    ax.plot(years, t["ratio"], ls="none", marker="o", ms=7, color=INK, label="Observed ratio")
    ax.set_xlim(2014.5, 2025.5)
    ax.set_ylim(1.09, 1.285)
    ax.set_xticks(years)
    ax.set_ylabel("Accounts' wage per employee ÷ declared wage per job")
    ax.set_title("The wage ratio rose before the gap opened, faster while it opened")
    ax.legend(loc="upper left", fontsize=9)
    source(
        fig,
        "Sources: Eurostat nama_10_gdp (D11), nama_10_a10_e (SAL_DC); INE declared remuneration per job. 2015 and 2018 derived from published growth rates.",
    )
    save(fig, "fig2_wage_ratio")


def fig3_capture_estimates() -> None:
    s = R["wage_drift"]["sensitivity"]

    def pick(variant: str, vintage: str = "first_release") -> tuple[float, float, float]:
        for v, var, m, lo, hi in zip(s["vintage"], s["variant"], s["median"], s["q05"], s["q95"], strict=True):
            if v == vintage and var == variant:
                return m, lo, hi
        raise KeyError(variant)

    beta41 = [i for i, p in enumerate(R["priors"]["prior"]) if p.startswith("production")][0]
    rows = [
        ("Denominator-only correction (the 77% claim)", (1.0, None, None), "point"),
        ("Excess employment over 2019, no controls", (R["excess_share"], None, None), "point"),
        ("Wage drift, level model", pick("level (no trend)"), "interval"),
        ("Wage drift, trend model (default)", pick("trend (baseline)"), "main"),
        ("  trend fitted on 2019-2021 only", pick("trend, published years only"), "interval"),
        ("  relative wage 0.7", pick("trend, relative wage 0.7"), "interval"),
        ("  relative wage 0.9", pick("trend, relative wage 0.9"), "interval"),
        ("  gap moved a year earlier (placebo)", pick("placebo: gap one year earlier"), "interval"),
        ("  admin series rebuilt from latest growth rates", pick("trend (baseline)", "chained"), "interval"),
        (
            "  prior Beta(4,1), the 'capture is high' judgement",
            (R["priors"]["median"][beta41], R["priors"]["q05"][beta41], R["priors"]["q95"][beta41]),
            "interval",
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for i, (label, (m, lo, hi), kind) in enumerate(rows):
        y = len(rows) - 1 - i
        if kind == "point":
            ax.plot(m, y, marker="D", ms=8, color=ORANGE, ls="none")
            ax.text(m - 0.03, y + 0.28, "no interval given", color=MUTED, fontsize=8.5, ha="right" if m > 0.6 else "left")
        else:
            color = BLUE if kind == "main" else MUTED
            ax.plot([lo, hi], [y, y], color=color, lw=3 if kind == "main" else 2, solid_capstyle="round")
            ax.plot(m, y, marker="o", ms=8, color=color)
        ax.text(-0.03, y, label, ha="right", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("φ: share of the uncounted residents' output (wages) already in the accounts")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("The precise answers are the ones without intervals", x=-0.75)
    fig.subplots_adjust(left=0.45)
    source(fig, "Medians and 90% intervals. Source: companion analysis, sections 3-6 of output.txt.")
    save(fig, "fig3_capture_estimates")


def fig4_backtest() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    for ax, (label, color) in zip(axes, (("full history", MUTED), ("euro era (1999-)", BLUE)), strict=True):
        b = R["backtest"][label]
        years = np.array(b["year"])
        actual = np.array(b["actual"])
        err = (np.array(b["predicted_median"]) / actual - 1) * 100
        lo = (np.array(b["q_low"]) / actual - 1) * 100
        hi = (np.array(b["q_high"]) / actual - 1) * 100
        inside = np.array(b["in_interval"])
        ax.axhline(0, color=INK, lw=1)
        for x, a, c, z, ok in zip(years, lo, hi, err, inside, strict=True):
            col = color if ok else ORANGE
            ax.plot([x, x], [a, c], color=col, lw=3, solid_capstyle="round")
            ax.plot(x, z, marker="o", ms=5, color="white", mec=col, mew=1.5)
        cover = inside.mean()
        ax.set_title(f"{label.capitalize()}: {cover:.0%} coverage", fontsize=11.5)
        ax.set_xticks(years[::2])
    axes[0].set_ylabel("Interval around the prediction, % of actual GDP")
    fig.suptitle("Narrower 90% intervals from the euro-era model miss more often", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
    fig.text(0.01, 0.9, "Orange: years where the actual GDP fell outside the interval.", fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.82)
    source(fig, "Back-test 2010-2024, each year predicted from earlier years only. Sources: World Bank WDI; companion analysis.")
    save(fig, "fig4_backtest")


def fig5_registered() -> None:
    reg = R["registered"]
    order = [
        ("no_capture", "No capture (φ = 0)", MUTED),
        ("wage_drift_trend", "Wage drift, trend (primary)", BLUE),
        ("wage_drift_level", "Wage drift, level", MUTED),
        ("pure_denominator", "Pure denominator (φ = 1)", MUTED),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (key, label, color) in enumerate(order):
        lo, med, hi = reg[key]["index"]
        y = len(order) - 1 - i
        ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round")
        ax.plot(med, y, marker="o", ms=8, color=color)
        ax.text(hi + 0.15, y, f"{med:.1f}", va="center", fontsize=9.5, color=INK)
        ax.text(75.35, y, label, va="center", ha="right", fontsize=9.5, color=INK)
    computed = R["index"]["computed"]
    ax.axvline(computed, color=ORANGE, lw=1.5, ls="--")
    ax.text(computed + 0.08, 3.45, f"current basis {computed:.1f}", color=INK, fontsize=9)
    ax.axvline(77.0, color=ORANGE, lw=1.5, ls=":")
    ax.text(77.08, 3.45, "the 77.0 claim", color=INK, fontsize=9)
    ax.set_xlim(75.5, 84)
    ax.set_ylim(-0.6, 3.8)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("2025 GDP per capita in PPS, EU27 = 100, after the rebenchmark")
    ax.set_title("Four forecasts, frozen on 4 December 2026, for March 2027", x=-0.37)
    fig.subplots_adjust(left=0.3)
    source(fig, "Medians and 90% intervals. Source: DiogoRibeiro7/portugal-gdp-bayesian-revision, preregistration/forecast_2027-03.json.")
    save(fig, "fig5_registered_forecasts")


if __name__ == "__main__":
    fig1_two_populations()
    fig2_wage_ratio()
    fig3_capture_estimates()
    fig4_backtest()
    fig5_registered()
