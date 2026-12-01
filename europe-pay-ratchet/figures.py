"""Draw the five publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: orange for rising unemployment (upswings, responses to a rise), blue for falling
unemployment (downswings, responses to a fall), aqua for real pay, dark grey for productivity and
for the unemployment rate. Every coloured mark carries a direct label or a legend entry.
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
RISE, FALL, PAY = "#f47230", "#257de0", "#00b894"
INK, TEXT, MUTED, GRID = "#4d4d4d", "#191919", "#666666", "#e6e6e6"
RISE_BAND, FALL_BAND = "#fde3d6", "#dbe9fa"
SHARE = "#8c8c8c"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
SOURCE = "Source: European Commission, AMECO (autumn 2026 release); author's calculations."


def title(fig, main: str, sub: str, extra: float = 0.0) -> None:
    """Title and subtitle a fixed distance (in inches) above the top of the axes."""
    h = fig.get_figheight()
    top = fig.subplotpars.top + extra / h
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def phase_bands(ax, phases: list, last: int) -> None:
    """Shade upswings (trough to peak) orange and downswings (peak to trough) blue."""
    for (a, ka), (b, _) in zip(phases[:-1], phases[1:], strict=True):
        ax.axvspan(a, b, color=RISE_BAND if ka == "T" else FALL_BAND, lw=0, zorder=0)


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 1
def fig1(r: dict) -> None:
    yrs = np.array(r["eu_years"])
    eu = {k: np.array(v, dtype=float) for k, v in r["eu"].items()}
    fig, (ax, gx, bx) = plt.subplots(3, 1, figsize=(10.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0, 0.85], "hspace": 0.16})
    for a in (ax, gx, bx):
        phase_bands(a, r["phases"], 2019)
    ax.plot(yrs, eu["y"], color=INK, lw=2.2, zorder=3)
    ax.plot(yrs, eu["p"], color=PAY, lw=2.2, zorder=4)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.annotate("Productivity", (2025, eu["y"][-1]), xytext=(8, 6), textcoords="offset points", fontsize=9.5, color=TEXT, va="center")
    ax.annotate("Real pay", (2025, eu["p"][-1]), xytext=(8, -6), textcoords="offset points", fontsize=9.5, color=TEXT, va="center")
    ax.plot([2025], [eu["y"][-1]], "o", ms=5, color=INK, mec="white", mew=1.2, zorder=6)
    ax.plot([2025], [eu["p"][-1]], "o", ms=5, color=PAY, mec="white", mew=1.2, zorder=6)
    ax.set_ylabel("log points, 1970 = 0")
    ax.set_title("Real compensation per employee (consumer prices) and real GDP per person employed", loc="left", fontsize=10, color=TEXT)

    gx.plot(yrs, eu["g"], color=INK, lw=2.2, zorder=4)
    gx.plot(yrs, eu["s"], color=SHARE, lw=1.8, ls=(0, (4, 2)), zorder=3)
    gx.axhline(0, color=MUTED, lw=0.8, zorder=1)
    gx.annotate(
        "Gap: pay minus\nproductivity", (2025, eu["g"][-1]), xytext=(8, 10), textcoords="offset points", fontsize=9.5, color=TEXT, va="center"
    )
    gx.annotate("Wage share", (2025, eu["s"][-1]), xytext=(8, -8), textcoords="offset points", fontsize=9.5, color=TEXT, va="center")
    gx.plot([2025], [eu["g"][-1]], "o", ms=5, color=INK, mec="white", mew=1.2, zorder=6)
    gx.plot([2025], [eu["s"][-1]], "o", ms=5, color=SHARE, mec="white", mew=1.2, zorder=6)
    i76 = list(yrs).index(1976)
    gx.annotate(f"{eu['g'][i76]:+.1f} in 1976", (1976, eu["g"][i76]), xytext=(10, 4), textcoords="offset points", fontsize=9, color=TEXT, ha="left")
    for yv, dx, ha in ((1994, 4, "left"), (2019, -4, "right")):
        k = list(yrs).index(yv)
        gx.annotate(f"{eu['g'][k]:+.1f} in {yv}", (yv, eu["g"][k]), xytext=(dx, 9), textcoords="offset points", fontsize=9, color=TEXT, ha=ha)
    gx.set_ylim(-15, 10)
    gx.set_ylabel("log points, 1970 = 0")
    gx.set_title("The gap between the two lines, and the adjusted wage share", loc="left", fontsize=10, color=TEXT)

    bx.plot(yrs, eu["u"], color=INK, lw=2.0, zorder=3)
    bx.set_ylabel("per cent")
    bx.set_ylim(0, 14)
    bx.set_yticks([0, 4, 8, 12])
    for t, k in r["phases"]:
        i = list(yrs).index(t)
        bx.annotate(str(t), (t, eu["u"][i]), xytext=(0, 6 if k == "P" else -13), textcoords="offset points", fontsize=8.5, color=MUTED, ha="center")
    bx.set_title("Unemployment rate", loc="left", fontsize=10, color=TEXT)
    bx.text(1976, 12.4, "rising", color=TEXT, fontsize=9, ha="center")
    bx.text(1986, 12.4, "falling", color=TEXT, fontsize=9, ha="center")
    ax.set_xlim(1959, 2026)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.89, bottom=0.07)
    title(
        fig,
        "Pay outran productivity until 1976, then fell behind in steps",
        "Average of twelve EU countries, 1960-2025. Upswings (orange) and downswings (blue) of average unemployment, 1970-2019.",
    )
    source(fig, SOURCE, gap=0.5)
    save(fig, "fig1_pay_productivity_unemployment")


# --------------------------------------------------------------------------- figure 2
def fig2(r: dict) -> None:
    yrs = list(r["eu_years"])
    u = np.array(r["eu"]["u"], dtype=float)
    g = np.array(r["eu"]["g"], dtype=float)
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    phases = r["phases"]
    ax.axvspan(6.6, 7.9, color="#f2f2f2", lw=0, zorder=0)
    ax.text(7.25, 8.6, "troughs of 1990, 2001,\n2008 and 2019", ha="center", va="top", fontsize=8.5, color=MUTED)
    for (a, ka), (b, _) in zip(phases[:-1], phases[1:], strict=True):
        i, j = yrs.index(a), yrs.index(b)
        col = RISE if ka == "T" else FALL
        ax.plot(u[i : j + 1], g[i : j + 1], color=col, lw=2.2, zorder=3, solid_capstyle="round")
        ax.plot(u[i + 1 : j], g[i + 1 : j], "o", ms=3.2, color=col, zorder=4)
    # labels for turning points: (text x, text y) in data units; arrows where the cluster is dense
    place = {
        1970: (2.45, -0.75, False),
        1982: (8.75, 3.2, False),
        1990: (5.3, -1.2, True),
        1994: (11.05, -5.0, False),
        2001: (5.3, -6.4, True),
        2005: (9.4, -10.9, True),
        2008: (5.3, -9.3, True),
        2013: (12.25, -8.0, False),
        2019: (5.3, -10.9, True),
    }
    for t, _ in phases:
        k = yrs.index(t)
        ax.plot([u[k]], [g[k]], "o", ms=6.5, color="white", mec=INK, mew=1.4, zorder=5)
        tx, ty, arrow = place[t]
        label = f"{t}: {g[k]:+.1f}"
        if arrow:
            ax.annotate(
                label,
                (u[k], g[k]),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=9.5,
                color=TEXT,
                va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 4},
            )
        else:
            ax.text(tx, ty, label, fontsize=9.5, color=TEXT, va="center")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xlabel("average unemployment rate, %")
    ax.set_ylabel("pay-productivity gap, log points (1970 = 0)")
    ax.set_xlim(1.5, 13.6)
    ax.set_ylim(-11.5, 9)
    ax.plot([], [], color=RISE, lw=2.2, label="unemployment rising (trough to peak)")
    ax.plot([], [], color=FALL, lw=2.2, label="unemployment falling (peak to trough)")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.86, bottom=0.11)
    title(
        fig,
        "Returning to the same unemployment rate did not bring the gap back",
        "Twelve-country average, one point per year, 1970-2019. A symmetric link would retrace its path when unemployment falls.",
    )
    source(fig, SOURCE + " Labels give the gap at each turning point of unemployment.", gap=0.62)
    save(fig, "fig2_gap_against_unemployment")


# --------------------------------------------------------------------------- figure 3
def fig3(r: dict) -> None:
    lp = r["lp"]
    h = np.arange(len(lp["g"]["rise"]))
    panels = [
        ("u", "Unemployment rate (points)"),
        ("g", "Pay-productivity gap (log points)"),
        ("s", "Wage share (log points)"),
        ("wedge", "Price wedge (log points)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), gridspec_kw={"hspace": 0.42, "wspace": 0.22})
    for ax, (v, name) in zip(axes.flat, panels, strict=True):
        d = {k: np.array(x, dtype=float) for k, x in lp[v].items()}
        ax.fill_between(h, d["rise_lo"], d["rise_hi"], color=RISE, alpha=0.16, lw=0)
        ax.fill_between(h, d["fall_lo"], d["fall_hi"], color=FALL, alpha=0.16, lw=0)
        ax.plot(h, d["rise"], color=RISE, lw=2.2, marker="o", ms=3.5)
        ax.plot(h, d["fall"], color=FALL, lw=2.2, marker="o", ms=3.5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(name, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xticks(h)
        ax.set_xlim(-0.3, h[-1] + 0.3)
        if v in ("wedge", "s"):
            ax.set_xlabel("years after the change in unemployment")
    ax = axes[0, 0]
    ax.text(2.6, 0.45, "after a one-point rise", ha="left", va="center", fontsize=9.5, color=TEXT)
    ax.text(2.6, -0.5, "after a one-point fall", ha="left", va="center", fontsize=9.5, color=TEXT)
    ax = axes[0, 1]
    ax.annotate(
        f"{lp['g']['rise'][-1]:+.1f}", (8, lp["g"]["rise"][-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5, color=TEXT
    )
    ax.annotate(
        f"{lp['g']['fall'][-1]:+.1f}", (8, lp["g"]["fall"][-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5, color=TEXT
    )
    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.set_ylim(-3.6, 3.6)
    axes[0, 0].set_ylim(-3.6, 2.4)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.85, bottom=0.09)
    title(
        fig,
        "After a rise in unemployment pay stays behind productivity; after a fall it regains little",
        "Twelve EU countries pooled, 1973-2019: response to a one-point rise (orange) and a one-point fall (blue). 90% bootstrap bands.",
    )
    source(fig, SOURCE + " Local projections with country fixed effects; bands from a moving-block bootstrap over years.", gap=0.62)
    save(fig, "fig3_responses_rise_fall")


# --------------------------------------------------------------------------- figure 4
def fig4(r: dict) -> None:
    dl, names = r["dl"], r["names"]
    cs = list(r["countries"])
    loss = {c: -dl[c]["g"]["rise"] for c in cs}
    gain = {c: dl[c]["g"]["fall"] for c in cs}
    order = sorted(cs, key=lambda c: loss[c] - gain[c])
    short = sum(gain[c] < loss[c] for c in cs)
    words = {9: "nine", 10: "ten", 11: "eleven", 12: "all twelve", 8: "eight", 7: "seven", 6: "six"}
    fig, ax = plt.subplots(figsize=(9.4, 6.6))
    for i, c in enumerate(order):
        lo, hi = sorted((loss[c], gain[c]))
        ax.plot([lo, hi], [i, i], color="#bfbfbf", lw=2.0, zorder=2)
        ax.plot([loss[c]], [i], "o", ms=8, color=RISE, mec="white", mew=1.2, zorder=4)
        ax.plot([gain[c]], [i], "o", ms=8, color=FALL, mec="white", mew=1.2, zorder=4)
        star = " *" if dl[c]["g"]["p_symmetry"] < 0.05 else ""
        ax.text(-4.35, i, names[c] + star, va="center", ha="left", fontsize=9.8, color=TEXT)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks([])
    ax.set_xlim(-4.4, 5.0)
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("log points of the pay-productivity gap, five years after a lasting one-point step in unemployment")
    ax.plot([], [], "o", ms=8, color=RISE, label="lost after a rise (sign flipped)")
    ax.plot([], [], "o", ms=8, color=FALL, label="regained after a fall")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.text(-1.1, len(order) - 0.55, "negative: the gap\nfell further", fontsize=8.5, color=MUTED, ha="center")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.12)
    title(
        fig,
        f"In {words.get(short, str(short))} of twelve countries a lasting fall in unemployment regains less than a lasting rise takes",
        "Distributed-lag estimates by country, 1975-2019. Symmetry would put both dots in the same place. * symmetry rejected at 5%.",
    )
    source(fig, SOURCE + " Newey-West standard errors; four lags of rises and of falls.", gap=0.66)
    save(fig, "fig4_country_asymmetry")


# --------------------------------------------------------------------------- figure 5
def fig5(r: dict) -> None:
    rec, names = r["recent"], r["names"]
    fig, ax = plt.subplots(figsize=(9.4, 6.4))
    offsets = {
        "PRT": (8, 0),
        "GRC": (8, 0),
        "ITA": (8, -2),
        "ESP": (8, 0),
        "FRA": (8, -6),
        "NLD": (-8, 8),
        "BEL": (18, -30),
        "AUT": (8, 0),
        "DEU": (8, 9),
        "DNK": (8, 0),
        "SWE": (8, 0),
        "FIN": (8, 0),
    }
    for c, d in rec.items():
        ax.plot([d["du"]], [d["s"]], "o", ms=8, color=INK, mec="white", mew=1.2, zorder=4)
        dx, dy = offsets.get(c, (8, 0))
        arrow = {"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 5} if c == "BEL" else None
        ax.annotate(
            names[c],
            (d["du"], d["s"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            color=TEXT,
            va="center",
            ha="left" if dx > 0 else "right",
            arrowprops=arrow,
        )
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_xlabel("change in the unemployment rate, 2019-2025, points")
    ax.set_ylabel("change in the wage share, 2019-2025, log points")
    ax.set_xlim(-10, 4)
    ax.text(-9.7, 7.2, "unemployment fell,\nwage share rose", fontsize=8.5, color=MUTED, va="top")
    ax.text(-9.7, -4.6, "unemployment fell,\nwage share fell", fontsize=8.5, color=MUTED, va="bottom")
    ax.set_ylim(-5, 7.5)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.86, bottom=0.11)
    title(
        fig,
        "The two largest falls in unemployment since 2019 came with falling wage shares",
        "Twelve EU countries. A symmetric link would line the countries up from upper left to lower right.",
    )
    source(fig, SOURCE, gap=0.62)
    save(fig, "fig5_recent_downswing")


def main() -> None:
    r = json.loads((HERE / "results" / "results.json").read_text())
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(r)


if __name__ == "__main__":
    main()
