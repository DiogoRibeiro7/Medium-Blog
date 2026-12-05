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
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#3a9a5b", "#b9b8b0"
LIGHT_BLUE, LIGHT_ORANGE = "#cde2fb", "#fbd5c4"
CREDIT = (
    "Data: EIA-860, Annual Electric Generator Report, 2011-2025; Bundesnetzagentur, Kraftwerksliste"
    " (Marktstammdatenregister, 5 Nov 2026). Units of 25 MW or more.\n"
    "Code: Medium-Blog/fossil-plant-closures. Figure: Diogo Ribeiro."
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


def frame(fig, title: str, subtitle: str, top_in: float = 0.95, bottom_in: float = 1.0) -> None:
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


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def pct(ax, axis: str = "y", nd: int = 0) -> None:
    fmt = plt.FuncFormatter(lambda v, _: f"{100 * v:.{nd}f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def fig_lexis(r: dict, medium: bool) -> None:
    lx = r["lexis"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(9.5, 5.6) if medium else (4.6, 2.9))
        ax.axvspan(2011.5, 2025.5, color="#f3f2ec", zorder=0)
        for b, e, c in zip(lx["born"], lx["exit"], lx["closed"], strict=True):
            start = max(2011.5, b)
            if b < start:
                ax.plot([b, start], [0, start - b], color=GREY, lw=0.5, ls=":", zorder=1)
            col = ORANGE if c else BLUE
            ax.plot([start, e + 0.5], [start - b, e + 0.5 - b], color=col, lw=0.7, zorder=2)
            if c:
                ax.plot(e + 0.5, e + 0.5 - b, "o", color=col, ms=2.2 if medium else 1.4, zorder=3)
        ax.set_xlim(1940, 2028)
        ax.set_ylim(0, 85)
        ax.set_xlabel("Calendar year")
        ax.set_ylabel("Age of the unit (years)")
        grid(ax, "both")
        kw = {"fontsize": 8.5 if medium else 6, "color": INK2}
        ax.text(2012.2, 81, "window\n2012-2025", va="top", **kw)
        ax.text(1941, 80, "dotted: years before the window,\nnot observed", va="top", **kw)
        ax.plot([], [], color=ORANGE, marker="o", ms=3, label="closed or converted in the window")
        ax.plot([], [], color=BLUE, label="still open at the end of 2025")
        ax.legend(loc="center left", fontsize=8 if medium else 6)
        if medium:
            frame(
                fig,
                "Every unit in the data has already survived to 2012",
                "A random sample of 260 US coal generators: each line runs from the unit's first year at age 0 to its"
                " exit. Units\nthat closed before 2012 are not in the window at all, so each unit enters the risk set"
                " at the age it had reached.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig1_lexis", medium)


def fig_missing(r: dict, medium: bool) -> None:
    m = r["missing"]
    y = np.array(m["year"])
    found, listed = np.array(m["found_mw"]) / 1000, np.array(m["listed_mw"]) / 1000
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(9.5, 4.6) if medium else (4.6, 2.3))
        ax.bar(y, listed, color=BLUE, width=0.7, label="listed in the 2025 file")
        ax.bar(y, found - listed, bottom=listed, color=LIGHT_ORANGE, edgecolor=ORANGE, width=0.7,
               label="found only in earlier annual files", hatch=None if medium else "////", lw=0.6)  # fmt: skip
        ax.set_ylabel("Coal capacity retired (GW)")
        ax.set_xticks(y)
        ax.set_xticklabels([str(v) if medium or v % 2 == 0 else "" for v in y])
        grid(ax)
        ax.legend(loc="upper right", fontsize=8 if medium else 6)
        if medium:
            frame(
                fig,
                "The latest EIA-860 file has already forgotten a quarter of the coal retirements",
                "US coal capacity retired each year, by where the retirement is recorded. A plant whose last generator"
                " retires\ndrops out of later files, so only the annual file of each year sees it go.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig2_missing", medium)


def fig_truncation(r: dict, medium: bool) -> None:
    s = r["sim"]
    u = r["US coal_trunc"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.3))
        ax = axes[0]
        ax.plot(s["age"], s["truth"], color=INK, lw=1.0, label="true survival")
        ax.plot(s["age"], s["ok"], color=BLUE, ls="--", label="delayed entry")
        ax.plot(s["age"], s["naive"], color=ORANGE, ls=":", lw=1.6, label="ignoring truncation")
        ax.set_title("Simulated fleet with a known answer", fontsize=9, color=INK2, loc="left")
        ax.set_xlabel("Age")
        ax.legend(fontsize=8 if medium else 6, loc="lower left")
        ax = axes[1]
        ax.step(u["age"], u["ok"], where="post", color=BLUE, ls="--", label="delayed entry")
        ax.step(u["age"], u["naive"], where="post", color=ORANGE, ls=":", lw=1.6, label="ignoring truncation")
        ax.set_title("US coal units open at 40", fontsize=9, color=INK2, loc="left")
        ax.set_xlabel("Age")
        ax.set_xlim(40, 80)
        for ax in axes:
            pct(ax)
            grid(ax)
            ax.set_ylim(0, 1.02)
        axes[0].set_ylabel("Share still open")
        if medium:
            frame(
                fig,
                "Ignoring left truncation makes power plants look far longer-lived than they are",
                "Product-limit survival curves with each unit entering at its age in 2012, and the same data treating"
                " every unit as if\nit had been watched since it was built. The simulated fleet has Weibull lifetimes"
                " and a register that starts in 2012.",
            )
            fig.subplots_adjust(wspace=0.18)
        else:
            fig.tight_layout()
        save(fig, "fig3_truncation", medium)


def fig_ages(r: dict, medium: bool) -> None:
    b = r["bands"]
    bands = list(b["US coal"]["units"].keys())
    panels = [
        ("Coal", [("US coal", BLUE), ("German hard coal", ORANGE), ("German lignite", "#8c5a3c")]),
        ("US gas", [("US gas, combined cycle", GREEN), ("US gas, combustion turbine", "#6f6fbf"),
                    ("US gas, steam turbine", GREY)]),
    ]  # fmt: skip
    hatches = [None, "////", "...."]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8) if medium else (4.6, 2.4), sharey=True)
        x = np.arange(len(bands))
        for ax, (title, series) in zip(axes, panels, strict=True):
            for i, (label, col) in enumerate(series):
                v = [b[label]["units"][k] for k in bands]
                ax.bar(x + (i - 1) * 0.27, v, width=0.27, color=col, label=label.replace("US gas, ", ""),
                       hatch=None if medium else hatches[i], edgecolor="white", lw=0.4)  # fmt: skip
            ax.set_xticks(x)
            ax.set_xticklabels(bands)
            ax.set_xlabel("Age band (years)")
            ax.set_title(title, fontsize=9, color=INK2, loc="left")
            ax.legend(fontsize=7.5 if medium else 5.5, loc="upper left")
            grid(ax)
            pct(ax)
        axes[0].set_ylabel("Closures per unit-year at risk")
        axes[0].set_ylim(0, 0.32)
        axes[0].text(3.86, 0.305, "50%\n(1 of 2)", fontsize=7 if medium else 5, color=INK2, ha="right", va="top")
        if medium:
            frame(
                fig,
                "Coal units close faster with age, and German hard coal fastest of all",
                "Share of units of each age that closed in a year, 2012-2025. Closures include conversion of a US coal"
                " unit to another fuel.\nThe German hard-coal bar for 60 and over rests on two unit-years and is cut"
                " off.",
            )
            fig.subplots_adjust(wspace=0.08)
        else:
            fig.tight_layout()
        save(fig, "fig4_ages", medium)


def fig_years(r: dict, medium: bool) -> None:
    y = r["years"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(9.5, 4.6) if medium else (4.6, 2.3))
        for label, col, mk in (("US coal", BLUE, "o"), ("German coal", ORANGE, "s")):
            ax.plot(y[label]["year"], y[label]["rate"], color=col, marker=mk, ms=3.5 if medium else 2.5,
                    label=f"{label}, share of units")  # fmt: skip
            ax.plot(y[label]["year"], y[label]["rate_mw"], color=col, ls="--", lw=1.0,
                    label=f"{label}, share of capacity")  # fmt: skip
        kw = {"fontsize": 8 if medium else 5.5, "color": INK2, "ha": "center"}
        arrow = {"arrowstyle": "-", "color": MUTED, "lw": 0.6}
        ax.annotate("US mercury rule (MATS):\ndeadline April 2015,\nextensions to April 2016", (2015, 0.137),
                    xytext=(2017.1, 0.19), arrowprops=arrow, **kw)  # fmt: skip
        ax.annotate("first closures under the\ncoal phase-out law (KVBG)", (2021, 0.101), xytext=(2019.7, 0.135),
                    arrowprops=arrow, **kw)  # fmt: skip
        ax.annotate("end of the gas-crisis lignite\nreserve, more KVBG closures", (2024, 0.236),
                    xytext=(2021.7, 0.225), arrowprops=arrow, **kw)  # fmt: skip
        ax.set_ylabel("Closed during the year")
        ax.set_xticks(y["US coal"]["year"])
        ax.set_xticklabels([str(v) if medium or v % 2 == 0 else "" for v in y["US coal"]["year"]])
        ax.set_ylim(0, 0.26)
        pct(ax)
        grid(ax)
        ax.legend(fontsize=7.5 if medium else 5.5, loc="upper left", ncol=1)
        if medium:
            frame(
                fig,
                "Coal closures come in waves that line up with policy deadlines",
                "Share of the coal units (solid) and of the coal capacity (dashed) open at the start of each year that"
                " closed during it.\nUS closures include conversions to another fuel.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig5_years", medium)


def fig_routes(r: dict, medium: bool) -> None:
    rt = r["routes"]
    spec = [
        ("US coal", [("retired", BLUE), ("converted", GREEN), ("vanished", GREY)]),
        ("German coal", [("KVBG", ORANGE), ("13b EnWG", "#8c5a3c"), ("other", GREY)]),
    ]
    names = {
        "KVBG": "coal phase-out law (KVBG)",
        "13b EnWG": "notified under § 13b EnWG",
        "other": "other closure",
        "retired": "retired",
        "converted": "converted to another fuel",
        "vanished": "dropped from the files",
    }
    hatches = [None, "////", "...."]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.3), sharey=True)
        for ax, (label, parts) in zip(axes, spec, strict=True):
            d = rt[label]
            age = np.array(d["age"])
            ys = [np.array(d[k]) for k, _ in parts]
            ax.stackplot(age, *ys, colors=[c for _, c in parts], labels=[names[k] for k, _ in parts],
                         hatch=None if medium else hatches, edgecolor="white", lw=0.3, step="post")  # fmt: skip
            ax.set_title(label + ", units open at 40", fontsize=9, color=INK2, loc="left")
            ax.set_xlabel("Age")
            ax.set_xlim(40, 75)
            ax.set_ylim(0, 1)
            pct(ax)
            grid(ax)
            ax.legend(fontsize=7.5 if medium else 5.5, loc="upper left")
        axes[0].set_ylabel("Share gone by each age")
        if medium:
            frame(
                fig,
                "A fifth of the US coal fleet left coal without closing, while German coal left by three routes",
                "Aalen-Johansen cumulative incidence of each way out, for units open at age 40, under the closure rates"
                " of 2012-2025.",
            )
            fig.subplots_adjust(wspace=0.08)
        else:
            fig.tight_layout()
        save(fig, "fig6_routes", medium)


def fig_outlook(r: dict, medium: bool) -> None:
    us, de = r["outlook_us"], r["outlook_de"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.3), sharey=True)
        ax = axes[0]
        ax.step(us["year"], us["announced"], where="post", color=INK, label="announced retirement dates")
        ax.plot(us["year"], us["2012-2025"], color=BLUE, ls="--", label="at 2012-2025 closure rates")
        ax.plot(us["year"], us["2021-2025"], color=GREEN, ls=":", lw=1.6, label="at 2021-2025 closure rates")
        ax.set_title("US coal open at the end of 2025", fontsize=9, color=INK2, loc="left")
        ax = axes[1]
        ax.plot(de["year"], de["2012-2025"], color=ORANGE, ls="--", label="at 2012-2025 closure rates")
        ax.axhline(1.0, color=INK, lw=0.9)
        ax.text(2026.2, 0.96, "required by law by the end of 2038", fontsize=8 if medium else 5.5, color=INK2, va="top")
        ax.set_title("German coal open at the end of 2025", fontsize=9, color=INK2, loc="left")
        for ax in axes:
            pct(ax)
            grid(ax)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("Year")
            ax.legend(fontsize=7.5 if medium else 5.5, loc="center left" if ax is axes[1] else "upper left")
        axes[0].set_ylabel("Share of today's capacity closed")
        if medium:
            frame(
                fig,
                "Recent closure rates run ahead of US plans and behind the German law",
                "Capacity-weighted share of today's coal units closed by each year: from owners' planned retirement"
                " dates (US), and if each\nunit kept closing at the rate seen in 2012-2025 for units of its age.",
            )
            fig.subplots_adjust(wspace=0.08)
        else:
            fig.tight_layout()
        save(fig, "fig7_outlook", medium)


def main() -> None:
    r = json.loads((RES / "results.json").read_text())
    for medium in (True, False):
        fig_lexis(r, medium)
        fig_missing(r, medium)
        fig_truncation(r, medium)
        fig_ages(r, medium)
        fig_years(r, medium)
        fig_routes(r, medium)
        fig_outlook(r, medium)


if __name__ == "__main__":
    main()
