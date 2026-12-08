"""Draw the article's figures, once for Medium and once for print.

    python figures.py

Every fit is recomputed from the pinned data with the same code as iberian_numbers.py. Medium versions (PNG, with
title, subtitle and credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title) go to
``figures/print/``; their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as A  # noqa: E402
import methods as M  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID, FAINT, SHADE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#cfcdc4", "#f4f3ee"
SC, SDID, DID = "#257de0", "#f47230", "#898781"  # categorical slots 1 and 2, DiD in neutral grey
CREDIT = (
    "Data: Ember, European wholesale electricity prices and monthly electricity data, retrieved 8 Dec 2026 (CC BY 4.0);"
    "\nCNMC, final price of electricity (definitive components 2022-2023) and the adjustment cost for non-exempt energy."
)
CODE = "Code: Medium-Blog/iberian-exception-prices. Figure: Diogo Ribeiro."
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
NAMES = ("fig1_spain_and_synthetic_spain", "fig2_placebo_gaps", "fig3_estimates_by_design")
HALF = pd.Timedelta(days=15)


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
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def periods(ax, label: bool, medium: bool, y: float | None = None) -> None:
    """Shade the binding period, hatch-free light band for the slack period, dotted line at the transition month."""
    ax.axvspan(A.BINDING[0] - HALF, A.BINDING[-1] + HALF, color="#e8e6dc", zorder=0, linewidth=0)
    ax.axvspan(A.SLACK[0] - HALF, A.SLACK[-1] + HALF, color=SHADE, zorder=0, linewidth=0)
    if label:
        fs = 7.5 if medium else 5.8
        top = ax.get_ylim()[1] if y is None else y
        ax.text(A.BINDING[3], top, "binding", ha="center", va="top", fontsize=fs, color=INK2)
        ax.text(A.SLACK[5], top, "slack", ha="center", va="top", fontsize=fs, color=INK2)


def years(ax, medium: bool) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(A.START - HALF, A.END + HALF)
    ax.tick_params(axis="x", labelsize=8.5 if medium else 6.5)


# --------------------------------------------------------------------------------------------------------------------


def fig1(r: dict, medium: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.6) if medium else (4.6, 2.5))
    sc = r["fits"]["SC"]
    observed, synthetic = np.exp(sc.treated), np.exp(sc.synthetic)
    with_cost = r["all_in"].loc[A.TRANSITION : A.END]
    ax.set_ylim(0, 480)
    periods(ax, True, medium, 470)
    ax.plot(synthetic.index, synthetic.values, color=SC, linewidth=1.6, linestyle=(0, (4, 2)))
    ax.plot(with_cost.index, with_cost.values, color=SDID, linewidth=1.6)
    ax.plot(observed.index, observed.values, color=INK, linewidth=2.0)
    fs = 8 if medium else 6.2
    line = {"arrowstyle": "-", "linewidth": 0.7}
    ax.annotate(
        "synthetic Spain",
        xy=(pd.Timestamp("2022-08-01"), synthetic[pd.Timestamp("2022-08-01")]),
        xytext=(pd.Timestamp("2021-01-01"), 420),
        fontsize=fs,
        color=SC,
        va="center",
        arrowprops={**line, "color": SC},
    )
    ax.annotate(
        "Spain, day-ahead plus\nthe mechanism's cost",
        xy=(pd.Timestamp("2022-10-01"), with_cost[pd.Timestamp("2022-10-01")]),
        xytext=(pd.Timestamp("2023-03-01"), 300),
        fontsize=fs,
        color=SDID,
        va="center",
        arrowprops={**line, "color": SDID},
    )
    ax.annotate(
        "Spain, day-ahead",
        xy=(pd.Timestamp("2023-01-01"), observed[pd.Timestamp("2023-01-01")]),
        xytext=(pd.Timestamp("2023-03-01"), 25),
        fontsize=fs,
        color=INK,
        va="center",
        arrowprops={**line, "color": INK},
    )
    ax.set_ylabel("EUR per MWh, monthly average")
    years(ax, medium)
    grid(ax)
    if medium:
        w = sc.weights[sc.weights > 0.005].sort_values(ascending=False)
        weights = ", ".join(f"{k} {M.sig(v, 2)}" for k, v in w.items())
        frame(
            fig,
            "Spain and a synthetic Spain built from other European prices",
            f"Monthly day-ahead price in Spain, the synthetic control ({weights}, fitted on January 2019"
            "\nto May 2022), and Spain's price with the mechanism's cost per MWh (all consumers) added back.",
        )
    save(fig, NAMES[0], medium)


def fig2(r: dict, medium: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.6) if medium else (4.6, 2.5))
    t = r["placebos"]
    kept = t[t["pre_rmspe"] <= 5 * t.loc[A.TREATED, "pre_rmspe"]].drop(index=A.TREATED)
    ax.set_ylim(-75, 62)
    periods(ax, True, medium, 60)
    for _, row in kept.iterrows():
        g = 100 * np.expm1(row["gap"])
        ax.plot(g.index, g.values, color=FAINT, linewidth=0.8)
    g = 100 * np.expm1(t.loc[A.TREATED, "gap"])
    ax.plot(g.index, g.values, color=SC, linewidth=2.2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    fs = 8 if medium else 6.2
    ax.text(pd.Timestamp("2022-08-01"), -71, "Spain", color=SC, fontsize=fs, ha="center")
    ax.text(pd.Timestamp("2019-02-01"), 54, f"{len(kept)} donors, each as if treated", color=INK2, fontsize=fs, va="center")
    ax.set_ylabel("synthetic-control gap, %")
    years(ax, medium)
    grid(ax)
    if medium:
        frame(
            fig,
            "Spain's gap stands out while the mechanism bound, and blends in afterwards",
            "Gap between each country's day-ahead price and its own synthetic control, in percent. Grey lines refit the"
            "\nsynthetic control with each donor as the treated unit and the other donors as its pool. Norway, whose fit"
            "\nbefore June 2022 is more than five times worse than Spain's, is left out of the picture (not of the tests).",
            top_in=1.15,
        )
    save(fig, NAMES[1], medium)


def fig3(r: dict, medium: bool) -> None:
    rows = r["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.0) if medium else (4.6, 2.9), sharey=True)
    ys = np.arange(len(rows))[::-1]
    fs = 8 if medium else 6.0
    titles = ("July 2022 to January 2023", "February to December 2023") if medium else ("Jul 2022 to Jan 2023", "Feb to Dec 2023")
    for ax, window, title in ((axes[0], "binding", titles[0]), (axes[1], "slack", titles[1])):
        lo, hi = r["placebo_range"][window]
        ax.axvspan(lo, hi, color=SHADE, zorder=0, linewidth=0)
        ax.axvline(0, color=INK2, linewidth=0.8)
        for y, (_, est) in zip(ys, rows, strict=True):
            e = est.get(window)
            if e is None:
                continue
            if "range" in e:
                a, b = e["range"]
                ax.plot([a, b], [y, y], color=SC, linewidth=2.2, solid_capstyle="round")
                continue
            for m, colour, marker in (("DiD", DID, "s"), ("SC", SC, "o"), ("SDID", SDID, "D")):
                ax.plot(e[m], y, marker=marker, color=colour, markersize=6 if medium else 3.6, linestyle="none")
        ax.set_xlim(-75, 60)
        ax.set_title(title, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_xlabel("estimated gap, %")
        grid(ax, "x")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([name for name, _ in rows], fontsize=fs)
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    for m, colour, marker in (("DiD", DID, "s"), ("SC", SC, "o"), ("SDID", SDID, "D")):
        axes[1].plot([], [], marker=marker, color=colour, linestyle="none", label=m, markersize=6 if medium else 3.6)
    axes[1].legend(loc="lower right", fontsize=fs, handletextpad=0.2, borderaxespad=0.2, markerscale=1 if medium else 0.6)
    label_x = r["placebo_range"]["binding"][1] / 2 + 3  # right half of the band, clear of the zero line
    axes[0].text(label_x, ys[-1], "donors'\nplacebo range", ha="center", va="center", fontsize=fs - 0.5, color=INK2)
    fig.subplots_adjust(left=0.29 if medium else 0.33, wspace=0.08)
    if medium:
        frame(
            fig,
            "The binding-period estimate barely moves, the slack-period one sits among the placebos",
            "Average gap in each window by design and estimator (difference in differences, synthetic control, synthetic"
            "\ndifference in differences). Grey band: range of the 22 donors' own synthetic-control gaps in that window.",
            top_in=1.1,
            bottom_in=1.25,
        )
    save(fig, NAMES[2], medium)


# --------------------------------------------------------------------------------------------------------------------


def estimates(d: A.Design, windows: tuple[str, ...] = ("binding", "slack")) -> dict:
    return {w: {m: float(M.pct(d.fit(m, A.WINDOWS[w]).effect)) for m in ("DiD", "SC", "SDID")} for w in windows}


def results() -> dict:
    d = A.spain()
    fits = {m: d.fit(m) for m in ("DiD", "SC", "SDID")}
    rows = [
        ("Main design: 22 donors, from 2019", estimates(d)),
        ("France added to the pool", estimates(A.design(include_france=True))),
        ("Pre-period from 2015 (19 donors)", estimates(A.design(start=pd.Timestamp("2015-01-01")))),
        ("Pre-period from 2021", estimates(A.design(start=pd.Timestamp("2021-01-01")))),
        ("Portugal as the treated unit", estimates(A.design("Portugal"))),
    ]
    loo = {}
    for w in ("binding", "slack"):
        s = M.leave_one_out(d.panel[A.TREATED], d.panel[d.donors], d.pre, A.WINDOWS[w], fits["SC"].weights).map(M.pct)
        loo[w] = {"range": (float(s.min()), float(s.max()))}
    rows.append(("SC, leaving out one weighted donor", loo))
    rows.append(("Price plus cost, all consumers", estimates(A.design(outcome=A.all_in("all")))))
    rows.append(("Price plus cost, non-exempt energy", estimates(A.design(outcome=A.all_in("non_exempt")), ("binding",))))
    placebo_range = {}
    for w in ("binding", "slack"):
        t = M.placebos(d.panel, A.TREATED, d.pre, A.WINDOWS[w], "SC").drop(index=A.TREATED)
        placebo_range[w] = (float(M.pct(t["effect"].min())), float(M.pct(t["effect"].max())))
    return {
        "fits": fits,
        "all_in": A.all_in("all"),
        "placebos": M.placebos(d.panel, A.TREATED, d.pre, A.POST, "SC"),
        "rows": rows,
        "placebo_range": placebo_range,
    }


def main() -> None:
    r = results()
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (fig1, fig2, fig3):
                f(r, medium)


if __name__ == "__main__":
    main()
