"""Draw the article's figures from results/results.json, once for Medium and once for print.

    python figures.py

Run ``python solar_numbers.py`` first. Medium versions (PNG, with title, subtitle and credit) go to
``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title) go to ``figures/print/``; their captions
belong to the book's LaTeX source.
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
DE, US = "#257de0", "#f47230"  # Germany, United States (categorical slots 1 and 2)
MODELS = {"naive": "#6b7280", "bass": "#00b894", "logistic": "#f2a600", "gompertz": "#ee7fac"}
MODEL_NAMES = {"naive": "Last year repeated", "bass": "Bass", "logistic": "Logistic", "gompertz": "Gompertz"}
RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]  # 2020 to 2025
CREDIT = (
    "Data: Bundesnetzagentur, Marktstammdatenregister, export of 1 Oct 2026 (dl-de/by-2-0); Lawrence Berkeley National"
    " Laboratory,\nTracking the Sun, 28 Jul 2026 (CC BY 4.0); U.S. EIA, Form EIA-861 net metering 2013-2025."
)
CODE = "Code: Medium-Blog/rooftop-solar-diffusion. Figure: Diogo Ribeiro."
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
NAMES = (
    "fig1_yearly_adopters",
    "fig2_coverage",
    "fig3_ceiling_path",
    "fig4_forecast_errors",
    "fig5_regional_q",
    "fig6_registration_lag",
)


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


def spread(values: list[float], gap: float) -> list[float]:
    """Label positions at least gap apart, as close as possible to the values, in the input order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (sum(pos) - sum(values[i] for i in order)) / len(pos)
    pos = [x - shift for x in pos]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig1(r: dict, medium: bool) -> None:
    years = np.array(r["years"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4) if medium else (4.6, 2.3))
    panels = (("de", DE, "Germany: household rooftop units"), ("us", US, "United States: AZ, CA, NJ, NM, WI"))
    for ax, (k, colour, label) in zip(axes, panels, strict=True):
        y = np.array(r["series"][k]) / 1e3
        ax.bar(years, y, color=colour, width=0.8, edgecolor="white", linewidth=0.6)
        one = np.array(r["fits"][k]["bass"]["fitted"]) / 1e3
        two = np.array(r["fits"][k]["two_waves"]["fitted"]) / 1e3
        tw = r["fits"][k]["two_waves"]["tau"]
        ax.plot(years, one, color=INK, linewidth=1.6, label="one Bass curve")
        ax.plot(years, two, color=INK2, linewidth=1.4, linestyle=(0, (4, 2)), label=f"two Bass waves, second from {tw}")
        ax.legend(loc="upper left", fontsize=7.5 if medium else 6, handlelength=2.2)
        if k == "de":
            ax.bar([2026], [r["de_2026_partial"] / 1e3], width=0.8, color="white", edgecolor=colour, hatch="////", linewidth=0.6)
            above = max(r["de_2026_partial"], r["series"][k][-1]) / 1e3 + 12
            ax.text(2026, above, "2026\nJan-Sep", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_ylim(0, 1.18 * max(y.max(), one.max(), two.max()))
        ax.set_title(label, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_xlim(1999.2, 2027.5 if k == "de" else 2026.0)
        ax.set_ylabel("systems a year, thousands")
        grid(ax)
    fig.subplots_adjust(wspace=0.3)
    if medium:
        frame(
            fig,
            "Two registers, two waves each",
            "Systems commissioned (Germany) or installed (United States) each year, with the best single Bass curve and the"
            "\nbest pair of Bass curves. The single curve reads the fall after 2023 in Germany as a full market.",
        )
    save(fig, NAMES[0], medium)


def fig2(r: dict, medium: bool) -> None:
    cov = r["coverage"]
    stable = set(r["stable_states"])
    fig, ax = plt.subplots(figsize=(9.2, 4.8) if medium else (4.6, 2.6))
    states = sorted({c["state"] for c in cov if c["tts"] > 0})
    ax.axhspan(0.8, 1.2, color="#f1efe8", zorder=0)
    ax.text(2013.1, 1.17, "0.8 to 1.2 in every year: kept", fontsize=7.5, color=INK2, va="top")
    labels = []
    for s in states:
        rows = sorted((c["year"], c["ratio"]) for c in cov if c["state"] == s and c["year"] >= 2013)
        x = [a for a, _ in rows]
        y = [min(b, 2.0) if b == b else np.nan for _, b in rows]
        if s in stable:
            ax.plot(x, y, color=US, linewidth=1.8, zorder=3)
            labels.append((y[-1], s, INK, 7.5))
        else:
            ax.plot(x, y, color="#c3c2b7", linewidth=0.8, zorder=2)
            if rows[-1][1] > 1.6:
                labels.append((y[-1], s + (f" ({rows[-1][1]:.2f})" if rows[-1][1] > 2 else ""), MUTED, 6.5))
    for (_, text, colour, size), yy in zip(labels, spread([lab[0] for lab in labels], 0.07), strict=True):
        ax.text(2025.25, yy, text, color=colour, fontsize=size, va="center")
    ax.set_xlim(2012.8, 2026.3)
    ax.set_ylim(0, 2.05)
    ax.set_ylabel("Tracking the Sun / EIA-861 count")
    grid(ax)
    if medium:
        frame(
            fig,
            "Tracking the Sun is a sample, and its coverage drifts",
            "Residential systems in Tracking the Sun to the end of each year over the residential photovoltaic net-metering"
            "\ncount in Form EIA-861, by state. Orange: the five states kept for the US series. Values above 2 drawn at 2.",
        )
    save(fig, NAMES[1], medium)


def fig3(r: dict, medium: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.8) if medium else (4.6, 2.6))
    top = 30.0
    for k, colour, marker, label in (("de", DE, "o", "Germany"), ("us", US, "s", "United States")):
        rows = [x for x in r["rolling"][k] if x["curve"] == "bass"]
        total = r["installed_2025"][k]
        last = np.array([2000 + x["cutoff"] - 1 for x in rows])
        ratio = np.array([x["m"] / total for x in rows])
        cap = np.array([x["at_cap"] for x in rows])
        floor = np.array([x["at_floor"] for x in rows])
        shown = np.where(cap, top, np.minimum(ratio, top))
        ax.plot(last, shown, color=colour, linewidth=1.0, alpha=0.6)
        inside = ~cap & ~floor
        ax.scatter(last[inside], shown[inside], color=colour, marker=marker, s=34, zorder=3, label=label)
        ax.scatter(last[floor], shown[floor], facecolor="white", edgecolor=colour, marker=marker, s=34, zorder=3, linewidth=1.3)
        ax.scatter(last[cap], shown[cap], color=colour, marker="^", s=40, zorder=3)
        ax.text(last[-1] + 0.35, shown[-1] * (1.25 if k == "us" else 0.78), label, color=INK, fontsize=8, va="center")
    ax.axhline(1, color=INK2, linewidth=0.9)
    ax.text(2012.3, 1.07, "units installed by 2025", fontsize=7.5, color=INK2, va="bottom")
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_ylim(0.005, top * 1.6)
    ax.set_xlim(2004.3, 2027.2)
    ax.set_xlabel("last year of data used")
    ax.set_ylabel("Bass ceiling / units installed by 2025")
    grid(ax)
    if medium:
        frame(
            fig,
            "The Bass ceiling, refitted as each year arrives",
            "Market potential m of a Bass curve fitted to the yearly adopters from 2000 to the year shown, as a multiple of"
            "\nthe units installed by 2025 (below the line, the ceiling was later passed). Triangles: m not bounded by the data;"
            "\nhollow markers: m equal to the units already seen.",
            top_in=1.15,
        )
    save(fig, NAMES[2], medium)


def fig4(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2) if medium else (4.6, 2.2), sharey=True)
    markers = {"naive": None, "bass": "o", "logistic": "s", "gompertz": "D"}
    for ax, (k, title) in zip(axes, (("de", "Germany"), ("us", "United States, five states")), strict=True):
        sc = r["forecasts"][k]
        for model, colour in MODELS.items():
            h = sorted(int(x) for x in sc[model])
            y = [100 * sc[model][str(x)] if str(x) in sc[model] else 100 * sc[model][x] for x in h]
            ax.plot(
                h,
                y,
                color=colour,
                linewidth=1.8 if model != "naive" else 1.4,
                marker=markers[model],
                markersize=5,
                linestyle="--" if model == "naive" else "-",
                label=MODEL_NAMES[model],
            )
        ax.set_title(title, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_xticks([1, 2, 3], ["1 year", "2 years", "3 years"])
        ax.set_xlim(0.85, 3.15)
        ax.set_ylim(0, 105)
        grid(ax)
    axes[0].set_ylabel("median absolute % error")
    axes[1].legend(loc="upper left", fontsize=7.5 if medium else 6, ncol=2)
    fig.subplots_adjust(wspace=0.35)
    if medium:
        frame(
            fig,
            "Forecasting the next years from the curve",
            "Median absolute percentage error of yearly adopters forecast one to three years ahead, cutting the data at every"
            "\nyear from 2009, against repeating the last year seen. Bass and logistic coincide where p falls to zero.",
        )
    save(fig, NAMES[3], medium)


def fig5(r: dict, medium: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.8) if medium else (4.6, 2.0))
    rng = np.random.default_rng(12)
    rows = (("de", DE, 1.0, "German Kreise"), ("ca", US, 0.0, "Californian 3-digit zip areas"))
    for k, colour, ypos, label in rows:
        fits = r["regions"][k]["fits"]
        inside = [f for f in fits if not f["at_cap"] and not f["at_floor"]]
        q = np.array([f["q"] for f in inside])
        jitter = rng.uniform(-0.18, 0.18, size=q.size)
        ax.scatter(q, ypos + jitter, s=12, color=colour, alpha=0.7, linewidth=0)
        cap = sum(f["at_cap"] for f in fits)
        floor = sum(f["at_floor"] for f in fits)
        ax.text(
            1.02,
            ypos,
            f"{label}\n{len(inside)} fits inside, {cap} unbounded, {floor} on the floor",
            fontsize=7.5,
            color=INK,
            va="center",
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("coefficient of imitation q (per year)")
    grid(ax, "x")
    fig.subplots_adjust(right=0.7)
    if medium:
        frame(
            fig,
            "Imitation, region by region",
            "Bass coefficient q fitted to each region's yearly adopters, 2000-2025, where the ceiling is bounded and above"
            "\nthe units seen. German Kreise all land on the same q, set by the 2023 peak they share.",
        )
    save(fig, NAMES[4], medium)


def fig6(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0) if medium else (4.6, 2.1), sharey=True)
    for ax, (k, title) in zip(
        axes, (("household rooftop", "Household rooftop units"), ("plug-in", "Plug-in units")), strict=True
    ):
        curves = r["lag"][k]
        for (yr, share), colour in zip(sorted(curves.items()), RAMP, strict=True):
            ax.plot(range(len(share)), 100 * np.array(share), color=colour, linewidth=1.6, label=yr)
        ax.set_title(title, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_xlabel("months after commissioning")
        ax.set_xlim(0, 24.5)
        ax.set_xticks([0, 3, 6, 12, 18, 24])
        grid(ax)
    axes[0].set_ylabel("% registered")
    axes[0].set_ylim(40, 101)
    axes[1].legend(
        title="commissioned in", loc="lower right", fontsize=7 if medium else 5.5, ncol=2, title_fontsize=7 if medium else 5.5
    )
    fig.subplots_adjust(wspace=0.25)
    if medium:
        frame(
            fig,
            "How long the German register takes to fill",
            "Share of the units commissioned in each year 2020-2025 that were registered within a given number of months,"
            "\namong units registered by 1 October 2026. Units still unregistered cannot be seen; each curve stops at the"
            "\nlongest lag all of its units could have had.",
            top_in=1.15,
        )
    save(fig, NAMES[5], medium)


def main() -> int:
    r = json.loads((RES / "results.json").read_text())
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (fig1, fig2, fig3, fig4, fig5, fig6):
                f(r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
