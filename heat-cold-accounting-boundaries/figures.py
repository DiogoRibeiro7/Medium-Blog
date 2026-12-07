"""Draw the six publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: orange for heat, blue for cold, near-black for net totals; for regions a fixed order (Europe
near-black, Northern blue, Western aqua, Eastern violet, Southern yellow, United Kingdom magenta). Every
coloured line carries a direct label.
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
RESULTS = HERE / "results" / "results.json"
HEAT, COLD = "#f47230", "#257de0"
INK, TEXT, MUTED, GRID = "#191919", "#191919", "#666666", "#e6e6e6"
REGION_COLOURS = {
    "Europe": INK,
    "Northern": "#257de0",
    "Western": "#00b894",
    "Eastern": "#6a4ce2",
    "Southern": "#f2a600",
    "United Kingdom": "#ee7fac",
}
SOURCE = "Curves and daily ERA5-Land temperatures: Masselot & Gasparrini (2023), Zenodo 10.5281/zenodo.10288665"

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


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def spread(values: list[float], min_gap: float) -> list[float]:
    """Label positions: the values themselves, pushed apart so neighbours are at least min_gap apart."""
    order = np.argsort(values)
    pos = np.array(values, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    pos = pos + (np.array(values, float)[order] - pos).mean()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def per_100k(res: dict, region: str, value: float) -> float:
    row = next(r for r in res["regions"] if r["region"] == region)
    return value / (row["net"] / row["net_per_100k"])


def fig1_london(res: dict) -> None:
    lo = res["london"]
    grid, rr, mmt, cut = np.array(lo["grid"]), np.array(lo["rr"]), lo["mmt"], lo["cut"]
    temps = np.array(lo["temps"])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.08})
    fig.subplots_adjust(top=0.86, bottom=0.12)
    ax.axvspan(grid.min(), cut, color=COLD, alpha=0.10, lw=0)
    ax.plot(grid, rr, color=INK, lw=2)
    ax.axvline(mmt, color=MUTED, lw=1, ls="--")
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.text(mmt + 0.3, 2.05, f"Minimum-mortality\ntemperature {mmt:.1f} °C", fontsize=9, color=TEXT, va="top")
    ax.text(grid.min() + 0.3, 2.05, f"Extreme cold:\nbelow {cut:.1f} °C\n(2.5th percentile)", fontsize=9, color=TEXT, va="top")
    ax.text(9.0, 1.20, "Moderate cold: a shallow slope\nover most of the year", fontsize=9, color=TEXT, va="bottom")
    ax.set_ylim(0.9, 2.15)
    ax.set_xlim(-6, 30)
    ax.set_ylabel("Relative risk of death")
    bins = np.arange(-6, 30.5, 0.5)
    below = temps < mmt
    bx.hist(temps[below], bins=bins, color=COLD, alpha=0.9, rwidth=0.85, label=f"Below the minimum ({below.mean():.0%} of days)")
    bx.hist(temps[~below], bins=bins, color=HEAT, alpha=0.9, rwidth=0.85, label=f"At or above it ({1 - below.mean():.0%})")
    bx.set_ylabel("Days, 1990–2019")
    bx.set_xlabel("Daily mean temperature (°C)")
    bx.legend(frameon=False, loc="upper right", fontsize=9)
    title(
        fig,
        "London, ages 75 to 84: the curve, and the days it is applied to",
        "A cooler counterfactual moves every day left along the curve; most days sit on the shallow cold side",
    )
    source(fig, SOURCE, gap=0.55)
    fig.savefig(OUT / "fig1_london_curve_days.png")
    plt.close(fig)


def fig2_season(res: dict) -> None:
    rows = res["ladder"][::-1]
    labels = ["Summer (June–August),\nheat only", "Summer,\nheat and cold", "Full year,\nheat and cold"][::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.2)
    h = 0.26
    ax.barh(y + h, [r["heat"] for r in rows], height=h, color=HEAT, label="Extra heat deaths")
    ax.barh(y, [-r["cold"] for r in rows], height=h, color=COLD, label="Avoided cold deaths")
    ax.barh(y - h, [r["net"] for r in rows], height=h, color=INK, label="Net")
    for yi, r in zip(y, rows, strict=True):
        ax.text(
            r["net"] + (400 if r["net"] >= 0 else -400),
            yi - h,
            f"{r['net']:+,.0f}",
            va="center",
            ha="left" if r["net"] >= 0 else "right",
            fontsize=9.5,
            color=TEXT,
            fontweight="bold",
        )
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Deaths per year, 854 European cities")
    ax.set_xlim(-28000, 12000)
    ax.legend(frameon=False, loc="lower left", fontsize=9, ncol=3, bbox_to_anchor=(0, -0.33))
    ax.grid(axis="y", visible=False)
    title(
        fig,
        "The season boundary: the same model, three answers",
        "Every day 1.5 °C cooler in the counterfactual, curves held fixed, 1990–2019 climate",
    )
    source(fig, SOURCE + ". Computation: this article.", gap=1.05)
    fig.savefig(OUT / "fig2_season_boundary.png")
    plt.close(fig)


def fig3_weights(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    fig.subplots_adjust(top=0.84, bottom=0.14, right=0.80)
    ends = []
    for r, c in REGION_COLOURS.items():
        w = res["weights"][r]
        y = [per_100k(res, r, v) for v in w["net"]]
        ax.plot(w["weights"], y, color=c, lw=2)
        if w["breakeven"] is not None:
            ax.plot([w["breakeven"]], [0], marker="o", ms=8, color=c, mec="white", mew=1.5, zorder=5)
        ends.append((r, y[-1], c))
    pos = spread([e[1] for e in ends], 1.1)
    for (r, _, c), p in zip(ends, pos, strict=True):
        ax.text(1.02, p, r, color=TEXT, fontsize=9.5, va="center", transform=ax.get_yaxis_transform())
        ax.plot([1.0, 1.015], [_, p], color=c, lw=1, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Weight on the moderate-cold segment of every curve (1 = published curves, 0 = extreme cold only)")
    ax.set_ylabel("Net extra deaths per 100,000 residents")
    ax.text(0.99, 0.5, "Warming adds deaths", fontsize=9, color=MUTED, va="bottom", ha="right")
    ax.text(0.99, -0.5, "Warming removes deaths", fontsize=9, color=MUTED, va="top", ha="right")
    title(
        fig,
        "How much of the moderate-cold effect must be real for the sign to hold",
        "Dots: the weight at which the net changes sign; the North and the United Kingdom never cross",
    )
    source(fig, SOURCE + ". Shift 1.5 °C, full year, 1990–2019 climate.", gap=0.62)
    fig.savefig(OUT / "fig3_moderate_cold_weight.png")
    plt.close(fig)


def fig4_years(res: dict) -> None:
    years = res["years"]["Europe"]["years"]
    up = res["years_cities_up"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    fig.subplots_adjust(top=0.82, bottom=0.17)
    ax.bar(years, up, color=HEAT, width=0.75)
    for y, n in zip(years, up, strict=True):
        if n >= 100:
            ax.text(y, n + 3, f"{n}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xlim(1989, 2020)
    ax.set_ylabel("Cities, of 854")
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "The year boundary: in hot summers, more cities come out with a net increase",
        "Cities where warming adds more heat deaths than it removes cold deaths, each calendar year on its own",
    )
    source(
        fig,
        SOURCE
        + ". Shift 1.5 °C, curves held fixed.\nFor comparison, Lomborg (2026) reports 203 cities for 2025, with 2025 temperatures and city-month shifts.",
        gap=0.75,
    )
    fig.savefig(OUT / "fig4_year_boundary.png")
    plt.close(fig)


def fig5_future(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0), sharey=True)
    fig.subplots_adjust(top=0.82, bottom=0.15, wspace=0.42, right=0.86)
    names = {"uniform": "Uniform over the year", "summer-weighted": "Summers warm 1.5×, winters 0.5×"}
    lo = min(min(per_100k(res, r, v) for v in res["patterns"][r][p]["net"]) for r in REGION_COLOURS for p in names)
    hi = max(max(per_100k(res, r, v) for v in res["patterns"][r][p]["net"]) for r in REGION_COLOURS for p in names)
    gap = 0.05 * (hi - lo)
    for ax, p in zip(axes, names, strict=True):
        ends = []
        for r, c in REGION_COLOURS.items():
            row = res["patterns"][r][p]
            y = [per_100k(res, r, v) for v in row["net"]]
            ax.plot(row["future"], y, color=c, lw=2)
            if row["crossing"] is not None:
                ax.plot([row["crossing"]], [0], marker="o", ms=7, color=c, mec="white", mew=1.5, zorder=5)
            ends.append((r, y[-1], c))
        pos = spread([e[1] for e in ends], gap)
        for (r, yend, c), pp in zip(ends, pos, strict=True):
            ax.annotate(
                r,
                xy=(4.0, yend),
                xytext=(4.15, pp),
                fontsize=9,
                color=TEXT,
                va="center",
                annotation_clip=False,
                arrowprops={"arrowstyle": "-", "color": c, "lw": 1},
            )
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlim(0, 4)
        ax.set_title(names[p], fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel("Further warming on top of the 1990–2019 climate (°C)")
    axes[0].set_ylabel("Net extra deaths per 100,000 residents")
    title(
        fig,
        "The time boundary: where the sign goes as warming continues",
        "Against the same counterfactual (every day 1.5 °C cooler); dots mark where warming starts to add deaths",
    )
    source(fig, SOURCE + ". Curves and population held fixed: a mechanism, not a projection.", gap=0.6)
    fig.savefig(OUT / "fig5_time_boundary.png")
    plt.close(fig)


def fig6_spec_curve(res: dict) -> None:
    specs = sorted(res["specs"], key=lambda s: s["pct_of_burden"])
    x = np.arange(len(specs))
    v = np.array([s["pct_of_burden"] for s in specs])
    fig = plt.figure(figsize=(10.4, 8.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.6], hspace=0.06)
    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.24)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharex=ax)
    colours = np.where(v > 0, HEAT, COLD)
    ax.scatter(x, v, c=colours, s=12, lw=0)
    lomborg = [i for i, s in enumerate(specs) if s["sides"] == "both" and s["season"] == "year" and s["k"] == 1.0 and s["future"] == 0.0]
    ax.scatter(
        x[lomborg],
        v[lomborg],
        s=60,
        facecolors="none",
        edgecolors=INK,
        lw=1.2,
        label="Lomborg's boundary (full year, both sides, full curve, no further warming)",
    )
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylabel("Net change, % of today's\ntemperature burden")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.text(
        0.30 * len(specs),
        0.8 * v.max(),
        f"{int((v > 0).sum())} specifications where warming adds",
        ha="center",
        va="center",
        fontsize=9.5,
        color=TEXT,
    )
    ax.text(0.02 * len(specs), 0.97 * v.min(), f"{int((v < 0).sum())} where it removes", ha="left", va="bottom", fontsize=9.5, color=TEXT)
    rows = [
        ("Sides", "sides", [("heat", "Heat only"), ("both", "Heat and cold")]),
        ("Season", "season", [("summer", "June–August"), ("year", "Full year")]),
        ("Moderate cold", "k", [(1.0, "Full weight"), (0.5, "Half weight"), (0.0, "Zero weight")]),
        ("Further warming", "future", [(0.0, "None"), (1.0, "+1 °C"), (2.0, "+2 °C")]),
        ("Cities", "region", [(r, r) for r in REGION_COLOURS]),
        ("Measure", "measure", [("deaths", "Deaths"), ("yll", "Years of life")]),
    ]
    labels, yy = [], 0
    for group, key, opts in rows:
        for val, lab in opts:
            hit = [i for i, s in enumerate(specs) if s[key] == val and not (key == "k" and s["sides"] == "heat")]
            bx.scatter(hit, [yy] * len(hit), s=6, color=[colours[i] for i in hit], lw=0)
            labels.append((yy, f"{group}: {lab}"))
            yy -= 1
        yy -= 0.6
    bx.set_yticks([p for p, _ in labels], [t for _, t in labels], fontsize=8.5)
    bx.set_ylim(yy + 0.4, 0.8)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("Specifications, sorted by net change")
    title(
        fig,
        "Specification curve: 288 accounting boundaries, one model",
        "Orange: warming adds temperature deaths (or years of life lost); blue: warming removes them",
    )
    source(fig, SOURCE + ". Shift 1.5 °C. Heat-only rows carry no moderate-cold weight.", gap=0.55)
    fig.savefig(OUT / "fig6_specification_curve.png")
    plt.close(fig)


def main() -> None:
    res = json.loads(RESULTS.read_text())
    OUT.mkdir(exist_ok=True)
    fig1_london(res)
    fig2_season(res)
    fig3_weights(res)
    fig4_years(res)
    fig5_future(res)
    fig6_spec_curve(res)


if __name__ == "__main__":
    main()
