"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Run ``python battery_numbers.py`` first: it writes the forecasts to results/. Medium versions (PNG, with title,
subtitle and credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title, marks that
survive greyscale) go to ``figures/print/``; their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from battery import Battery, net, profit, schedule  # noqa: E402
from evaluation import bootstrap_capture_diff, lorenz  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, TEAL, ORANGE, GREY = "#2a78d6", "#1b9e77", "#eb6834", "#b9b8b0"
MARKET_COLOR = {"de": BLUE, "tx": TEAL}
MARKET_NAME = {"de": "Germany (DE-LU)", "tx": "ERCOT (hub average)"}
UNIT = {"de": "EUR/MWh", "tx": "USD/MWh"}
CUR = {"de": "EUR", "tx": "USD"}
CREDIT = (
    "Data: Energy-Charts (Fraunhofer ISE): DE-LU day-ahead prices (Bundesnetzagentur | SMARD.de) and operators'"
    " day-ahead forecasts, CC BY 4.0;\nERCOT, historical day-ahead hub prices (NP4-180-ER); ERA5 (Copernicus C3S)"
    " via Open-Meteo, CC BY 4.0. Test period Jan 2024 to Sep 2025."
)
CODE = "Code: Medium-Blog/battery-predict-then-optimise. Figure: Diogo Ribeiro."
SHORT = {
    "naive_d1": "yesterday",
    "naive_d7": "last week",
    "profile28": "28-day profile",
    "ridge_a": "ridge A",
    "boosting_a": "boosting A",
    "spo_a": "SPO+ A",
    "ridge_b": "ridge B",
    "boosting_b": "boosting B",
    "spo_b": "SPO+ B",
}
FAMILY = {
    "naive_d1": GREY,
    "naive_d7": GREY,
    "profile28": GREY,
    "ridge_a": INK2,
    "boosting_a": INK2,
    "ridge_b": INK2,
    "boosting_b": INK2,
    "spo_a": ORANGE,
    "spo_b": ORANGE,
}
BATTERY = Battery()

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


def frame(fig, title: str, subtitle: str, top_in: float = 0.95, bottom_in: float = 0.95) -> None:
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.38 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.01, 0.08 / h, CREDIT + "\n" + CODE, fontsize=6.5, color=MUTED, ha="left", va="bottom", linespacing=1.4)


def save(fig, name: str, medium: bool) -> None:
    if medium:
        OUT_MEDIUM.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_MEDIUM / f"{name}.png")
    else:
        OUT_PRINT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_PRINT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def size(medium: bool, h_medium: float, h_print: float) -> tuple[float, float]:
    return (8.0, h_medium) if medium else (4.6, h_print)


# ---------------------------------------------------------------- data


def load(market: str) -> dict:
    r = np.load(RES / f"{market}.npz")
    out = {k: r[k] for k in r.files}
    out["dates"] = pd.DatetimeIndex(out["dates"])
    out["dates_2023"] = pd.DatetimeIndex(out["dates_2023"])
    truth = out["truth"]
    out["best"] = profit(truth, schedule(truth, BATTERY))
    out["sched_best"] = schedule(truth, BATTERY)
    out["daily"] = {k[2:]: profit(truth, schedule(out[k], BATTERY)) for k in out if k.startswith("f_")}
    return out


# ---------------------------------------------------------------- figures


def fig1_daily_shape(data: dict, medium: bool) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=size(medium, 6.4, 4.4), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12}
    )
    hours = np.arange(24)
    for j, m in enumerate(("de", "tx")):
        d = data[m]
        c = MARKET_COLOR[m]
        ax = axes[0, j]
        lo, med, hi = np.percentile(d["truth"], [10, 50, 90], axis=0)
        ax.fill_between(hours, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(hours, d["truth"].mean(axis=0), color=c, lw=2)
        ax.plot(hours, med, color=c, lw=1, ls="--")
        ax.set_title(MARKET_NAME[m], loc="left", fontsize=9.5 if medium else 7.5, color=INK)
        ax.set_ylabel(UNIT[m])
        grid(ax)
        if j == 0:
            ax.text(12.5, d["truth"].mean(axis=0)[12] - 4, "mean", color=c, fontsize=8 if medium else 6.5, va="top")
            ax.text(0.5, hi[0] + 3, "10th to 90th percentile", color=c, fontsize=8 if medium else 6.5, va="bottom")
        ax2 = axes[1, j]
        n = net(d["sched_best"]).mean(axis=0)
        ax2.bar(hours, n, width=0.8, color=np.where(n >= 0, c, GREY), lw=0)
        ax2.axhline(0, color=INK2, lw=0.6)
        ax2.set_ylabel("MWh sold" if j == 0 else "")
        ax2.set_xlabel("hour of the delivery day (local time)")
        ax2.set_xticks(range(0, 24, 3))
        grid(ax2)
    axes[1, 0].text(0.3, axes[1, 0].get_ylim()[0] * 0.85, "bought", color=INK2, fontsize=8 if medium else 6.5)
    if medium:
        frame(
            fig,
            "Germany's day has a solar trough, ERCOT's has an evening peak",
            "Day-ahead prices by hour (mean, dashed median, shaded 10th to 90th percentile), and what a 1 MW, 2 MWh\n"
            "battery with perfect foresight buys (grey, below zero) and sells on an average day, Jan 2024 to Sep 2025.",
            top_in=0.9,
            bottom_in=0.85,
        )
    save(fig, "fig1_daily_shape", medium)


def fig2_concentration(data: dict, medium: bool) -> None:
    fig, ax = plt.subplots(figsize=size(medium, 4.6, 3.0))
    for m in ("de", "tx"):
        x, y = lorenz(data[m]["best"])
        ax.plot(100 * x, 100 * y, color=MARKET_COLOR[m], lw=2)
        k = int(round(0.05 * len(x))) - 1
        ax.plot(100 * x[k], 100 * y[k], "o", color=MARKET_COLOR[m], ms=5)
        ax.annotate(
            f"{MARKET_NAME[m]}: best 5% of days\nearn {100 * y[k]:.0f}% of the money",
            (100 * x[k], 100 * y[k]),
            xytext=(12, -22 if m == "de" else 6),
            textcoords="offset points",
            fontsize=8 if medium else 6.5,
            color=MARKET_COLOR[m],
        )
    ax.plot([0, 100], [0, 100], color=GREY, lw=1, ls=":")
    ax.text(62, 55, "every day earns the same", color=MUTED, fontsize=8 if medium else 6.5, rotation=0)
    ax.set_xlabel("share of days, best first (%)")
    ax.set_ylabel("share of perfect-foresight profit (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    grid(ax, "both")
    if medium:
        frame(
            fig,
            "ERCOT's money comes on a few days, Germany's comes every day",
            "Cumulative share of the profit a 1 MW, 2 MWh battery with perfect foresight earns on the day-ahead\n"
            "market, days sorted from the most to the least profitable.",
        )
    save(fig, "fig2_concentration", medium)


def fig3_accuracy_money(data: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.8, 3.6))
    offsets = {
        "de": {"spo_b": (-6, 6), "ridge_b": (6, -10), "boosting_b": (4, 7), "spo_a": (6, 4), "ridge_a": (6, -9)},
        "tx": {"spo_b": (6, 3), "ridge_b": (6, -3), "boosting_b": (6, -8), "spo_a": (6, 4), "ridge_a": (6, -9)},
    }
    for ax, m in zip(axes, ("de", "tx"), strict=True):
        d = data[m]
        best = d["best"].sum()
        for k in SHORT:
            mae = np.abs(d[f"f_{k}"] - d["truth"]).mean()
            cap = 100 * d["daily"][k].sum() / best
            filled = not k.endswith("_a")
            ax.plot(mae, cap, "o", ms=6, color=FAMILY[k], mfc=FAMILY[k] if filled else "white", mew=1.4, ls="none")
            dx, dy = offsets[m].get(k, (6, -3))
            ha = "right" if dx < 0 else "left"
            ax.annotate(
                SHORT[k],
                (mae, cap),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.5 if medium else 6,
                color=INK2,
            )
        ax.set_title(MARKET_NAME[m], loc="left", fontsize=9.5 if medium else 7.5, color=INK)
        ax.set_xlabel(f"mean absolute error ({UNIT[m]})")
        grid(ax, "both")
    axes[0].set_ylabel("profit captured (% of perfect foresight)")
    if medium:
        frame(
            fig,
            "The most accurate forecast is not the one that earns the most",
            "Each point is one forecaster over the test period. Grey: rules; dark: ridge and boosting, fitted for\n"
            "accuracy; orange: SPO+, the ridge corrected for the battery's decision. Hollow: set A (prices and"
            " calendar),\nfilled: set B (with fundamentals).",
            top_in=1.2,
        )
    save(fig, "fig3_accuracy_money", medium)


def example_day(d: dict) -> int:
    """The day on which SPO+ gained most over the ridge (set B) although its error was larger."""
    gain = d["daily"]["spo_b"] - d["daily"]["ridge_b"]
    worse = np.abs(d["f_spo_b"] - d["truth"]).mean(axis=1) > np.abs(d["f_ridge_b"] - d["truth"]).mean(axis=1)
    return int(np.argmax(np.where(worse, gain, -np.inf)))


def fig5_example_days(data: dict, medium: bool) -> None:
    fig = plt.figure(figsize=size(medium, 6.2, 4.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.3], hspace=0.08, wspace=0.28)
    hours = np.arange(24)
    for j, m in enumerate(("de", "tx")):
        d = data[m]
        i = example_day(d)
        ax = fig.add_subplot(gs[0, j])
        ax.plot(hours, d["truth"][i], color=INK, lw=2, label="cleared")
        ax.plot(hours, d["f_ridge_b"][i], color=INK2, lw=1.3, ls="--", label="ridge B")
        ax.plot(hours, d["f_spo_b"][i], color=ORANGE, lw=1.6, label="SPO+ B")
        ax.set_title(
            f"{MARKET_NAME[m]}, {d['dates'][i]:%a %d %b %Y}", loc="left", fontsize=9.5 if medium else 7.5, color=INK
        )
        ax.set_ylabel(UNIT[m])
        ax.set_xticks(range(0, 24, 3))
        ax.tick_params(labelbottom=False)
        grid(ax)
        if j == 0:
            ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.4), fontsize=8 if medium else 6)
        strip = fig.add_subplot(gs[1, j], sharex=ax)
        rows = [
            ("perfect", d["sched_best"][i]),
            ("ridge B", schedule(d["f_ridge_b"][i : i + 1])[0]),
            ("SPO+ B", schedule(d["f_spo_b"][i : i + 1])[0]),
        ]
        for r, (name, s) in enumerate(rows):
            nv = s[1] - s[0]
            for h in hours:
                if abs(nv[h]) > 1e-3:  # bar height: MWh bought or sold in the hour (1 MWh = full height)
                    hgt = 0.85 * min(abs(nv[h]), 1.0)
                    strip.add_patch(
                        plt.Rectangle(
                            (h - 0.45, 2 - r - hgt / 2), 0.9, hgt, color=MARKET_COLOR[m] if nv[h] > 0 else GREY, lw=0
                        )
                    )
            strip.text(-0.8, 2 - r, name, ha="right", va="center", fontsize=7.5 if medium else 6, color=INK2)
        strip.set_ylim(-0.6, 2.6)
        strip.set_yticks([])
        strip.spines["left"].set_visible(False)
        strip.set_xlabel("hour")
        money = {n: profit(d["truth"][i : i + 1], s[None])[0] for n, s in rows}
        corner = (0.99, 0.02, "right", "bottom") if m == "de" else (0.02, 0.98, "left", "top")
        ax.text(
            corner[0],
            corner[1],
            "\n".join(f"{n}: {money[n]:,.0f} {CUR[m]}" for n in money),
            transform=ax.transAxes,
            ha=corner[2],
            va=corner[3],
            fontsize=7.5 if medium else 6,
            color=INK2,
        )
    if medium:
        frame(
            fig,
            "A worse forecast that puts the hours in the right order",
            "On each day SPO+ had a larger error than the ridge but earned more. Below each panel: what the battery\n"
            "buys (grey) and sells (colour) each hour with each forecast, bar height in MWh; in the corner, what each\n"
            "schedule earned at the cleared prices.",
            top_in=1.2,
            bottom_in=0.85,
        )
    save(fig, "fig5_example_days", medium)


def fig4_error_vs_loss(data: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.6, 3.0))
    for ax, m in zip(axes, ("de", "tx"), strict=True):
        d = data[m]
        mae = np.abs(d["f_ridge_b"] - d["truth"]).mean(axis=1)
        lost = d["best"] - d["daily"]["ridge_b"]
        floor = 0.5
        ax.scatter(mae, np.maximum(lost, floor), s=7, color=MARKET_COLOR[m], alpha=0.45, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        n0 = int((lost < floor).sum())
        rho = spearmanr(mae, lost)[0]
        ax.text(
            0.02,
            0.98,
            f"rank correlation {rho:+.2f}\n{n0} days lose less than 0.5",
            transform=ax.transAxes,
            va="top",
            fontsize=7.5 if medium else 6,
            color=INK2,
        )
        ax.set_title(MARKET_NAME[m], loc="left", fontsize=9.5 if medium else 7.5, color=INK)
        ax.set_xlabel(f"daily mean absolute error ({UNIT[m]})")
        grid(ax, "both")
    axes[0].set_ylabel("money lost against perfect foresight")
    if medium:
        frame(
            fig,
            "A day's forecast error says little about the money lost that day",
            "Each point is one test day, ridge with fundamentals (set B). Money lost per MW, in the market's\n"
            "currency, on log scales; days that lost less than 0.5 are drawn at 0.5.",
        )
    save(fig, "fig4_error_vs_loss", medium)


PAIRS = [
    ("spo_b", "ridge_b", "SPO+ B vs ridge B"),
    ("spo_a", "ridge_a", "SPO+ A vs ridge A"),
    ("boosting_b", "ridge_b", "boosting B vs ridge B"),
    ("boosting_a", "ridge_a", "boosting A vs ridge A"),
    ("ridge_b", "ridge_a", "ridge B vs ridge A"),
    ("ridge_a", "profile28", "ridge A vs 28-day profile"),
    ("profile28", "naive_d1", "28-day profile vs yesterday"),
]


def fig6_differences(data: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.6, 3.0), sharey=True)
    for ax, m in zip(axes, ("de", "tx"), strict=True):
        d = data[m]
        for r, (a, b, _) in enumerate(PAIRS):
            pt, lo, hi, _ = bootstrap_capture_diff(d["daily"][a], d["daily"][b], d["best"], d["dates"])
            y = len(PAIRS) - 1 - r
            ax.plot([100 * lo, 100 * hi], [y, y], color=MARKET_COLOR[m], lw=2, solid_capstyle="butt")
            ax.plot(100 * pt, y, "o", color=MARKET_COLOR[m], ms=5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(MARKET_NAME[m], loc="left", fontsize=9.5 if medium else 7.5, color=INK)
        ax.set_xlabel("difference in profit captured (points)")
        grid(ax, "x")
    axes[0].set_yticks(range(len(PAIRS)))
    axes[0].set_yticklabels([p[2] for p in PAIRS][::-1])
    if medium:
        frame(
            fig,
            "Decision-focused training pays a little, and reliably",
            "Difference in the share of perfect-foresight profit captured, first forecaster minus second, with 95%\n"
            "intervals from 2,000 resamples of whole calendar weeks.",
        )
    save(fig, "fig6_differences", medium)


def spread(y: dict[str, float], gap: float) -> dict[str, float]:
    """Label positions at least ``gap`` apart, moved as little as possible from ``y``."""
    keys = sorted(y, key=lambda k: y[k])
    pos = {k: y[k] for k in keys}
    for _ in range(50):
        moved = False
        for a, b in zip(keys, keys[1:], strict=False):
            if pos[b] - pos[a] < gap:
                mid = (pos[a] + pos[b]) / 2
                pos[a], pos[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return pos


def fig7_regimes(data: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.6, 3.0), sharey=True)
    keys = ["naive_d1", "profile28", "ridge_a", "boosting_a", "spo_a"]
    for ax, m in zip(axes, ("de", "tx"), strict=True):
        d = data[m]
        t23 = d["truth_2023"]
        best23 = profit(t23, schedule(t23, BATTERY)).sum()
        best = d["best"].sum()
        end = {}
        for k in keys:
            c23 = 100 * profit(t23, schedule(d[f"y_{k}"], BATTERY)).sum() / best23
            ct = 100 * d["daily"][k].sum() / best
            ax.plot([0, 1], [c23, ct], "-o", color=FAMILY[k], ms=4, lw=1.4)
            end[k] = ct
        for k, y in spread(end, 0.9).items():
            ax.text(1.06, y, SHORT[k], va="center", fontsize=7.5 if medium else 6, color=INK2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["2023", "2024 to Sep 2025"])
        ax.set_xlim(-0.15, 1.5)
        ax.set_title(MARKET_NAME[m], loc="left", fontsize=9.5 if medium else 7.5, color=INK)
        grid(ax)
    axes[0].set_ylabel("profit captured (% of perfect foresight)")
    axes[0].yaxis.set_major_locator(mticker.MultipleLocator(5))
    if medium:
        frame(
            fig,
            "In ERCOT the ranking turned over between 2023 and 2024",
            "Share of perfect-foresight profit captured with prices and calendar only (set A). 2023 is the year the\n"
            "settings were chosen on, with models fitted on 2019 to 2022, so it is not a clean test.",
        )
    save(fig, "fig7_regimes", medium)


def main() -> int:
    data = {m: load(m) for m in ("de", "tx")}
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (
                fig1_daily_shape,
                fig2_concentration,
                fig3_accuracy_money,
                fig4_error_vs_loss,
                fig5_example_days,
                fig6_differences,
                fig7_regimes,
            ):
                f(data, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
