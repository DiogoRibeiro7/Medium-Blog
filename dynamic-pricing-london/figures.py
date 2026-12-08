"""Draw the article's figures from results/results.json, once for Medium and once for print.

    python figures.py

Run ``python dtou_numbers.py`` first. Medium versions (PNG, with title, subtitle and credit) go to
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
HIGH, LOW, FLAT, SHADE = "#c2410c", "#1d4ed8", "#6b7280", "#f1efe8"
CREDIT = (
    "Data: UK Power Networks, Low Carbon London smart-meter readings and 2013 price schedule (London Datastore,"
    " CC BY 4.0).\n1,038 dynamic-tariff and 4,071 flat-rate households with readings for 90% of 2013."
)
CODE = "Code: Medium-Blog/dynamic-pricing-london. Figure: Diogo Ribeiro."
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
NAMES = ("fig1_event_profile", "fig2_effects", "fig3_peak_events", "fig4_monthly", "fig5_split_sample")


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


def grid(ax, axis: str = "both") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def size(medium: bool, h_medium: float, h_print: float) -> tuple[float, float]:
    return (8.0, h_medium) if medium else (4.6, h_print)


def fs(medium: bool, big: float = 8.0, small: float = 6.0) -> float:
    return big if medium else small


def pc(x: float) -> float:
    """Log effect to percentage change."""
    return 100 * (np.exp(x) - 1)


# ---------------------------------------------------------------- figures


def fig1_event_profile(r: dict, medium: bool) -> None:
    """Difference in differences by half hour around the three-hour supply-following events."""
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.4, 2.6), sharey=True)
    x = np.arange(-6, 18) / 2
    for ax, lvl, color in zip(axes, ("High", "Low"), (HIGH, LOW), strict=True):
        y = [pc(v) for v in r["profile_3h"][lvl]]
        ax.axvspan(0, 3, color=SHADE, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.step(x, y, where="post", color=color, lw=1.8 if medium else 1)
        ax.set_title(f"{lvl} price, 3 hours", fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlabel("hours from the start of the event")
        ax.set_xticks(range(-3, 10, 3))
        grid(ax)
    axes[0].set_ylabel("dynamic minus flat, % change")
    if medium:
        frame(
            fig,
            "The response starts and stops with the price",
            "Change in consumption of the dynamic-tariff group against reference days, minus the same change of the"
            "\nflat-rate group, half hour by half hour. Shaded: the three hours of the event. 24 events of each kind.",
        )
    save(fig, "fig1_event_profile", medium)


def fig2_effects(r: dict, medium: bool) -> None:
    """Supply-following effects by duration and by time of day, with household bootstrap intervals."""
    rows = [("all events", "all")] + [(f"{h} hours", f"d{h}") for h in (3, 6, 12, 24)]
    rows += [(name.split(" ")[0], f"s{name}") for name in ("night", "morning", "midday", "evening")]
    fig, axes = plt.subplots(1, 2, figsize=size(medium, 4.6, 2.8), sharey=True)
    for ax, lvl, color in zip(axes, ("High", "Low"), (HIGH, LOW), strict=True):
        for i, (_, key) in enumerate(rows):
            if key == "all":
                v = r["effects"][f"{lvl}|during"]
            elif key.startswith("d"):
                v = r["by_duration"].get(f"{lvl}|{key[1:]}")
            else:
                v = next(val for k, val in r["by_start"].items() if k.startswith(f"{lvl}|{key[1:]}"))
            if v is None:
                continue
            ax.plot([pc(v[1]), pc(v[2])], [i, i], color=INK2, lw=1 if medium else 0.6)
            ax.plot(pc(v[0]), i, "o", color=color, ms=6 if medium else 3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axhline(4.5, color=GRID, lw=0.8)
        ax.set_title(f"{lvl} price events", fontsize=fs(medium, 9, 6.5), color=INK, loc="left")
        ax.set_xlabel("dynamic minus flat, % change")
        grid(ax, "x")
    axes[0].set_yticks(range(len(rows)), [label for label, _ in rows])
    axes[0].invert_yaxis()
    if medium:
        frame(
            fig,
            "Randomly timed price events: the effect by length and by time of day",
            "Difference in differences during supply-following events. Dots: estimates, averaging events with equal"
            "\nweight. Lines: 95% bootstrap intervals, resampling households. Times of day are the start of the event.",
        )
    save(fig, "fig2_effects", medium)


def fig3_peak_events(r: dict, medium: bool) -> None:
    """On peak days the flat group changes too: the dynamic group alone, the flat group, and the difference."""
    cases = (
        ("randomly timed High events", r["sf"]["High_during"]),
        ("High events on network peaks", r["cm"]["CM_High_during"]),
        ("3 hours before them (Low price)", r["cm"]["CM_High_before"]),
    )
    keys = (("dynamic group alone", "tou", HIGH), ("flat group", "std", FLAT), ("difference", "did", INK))
    fig, ax = plt.subplots(figsize=size(medium, 3.9, 2.5))
    width = 0.26
    for j, (label, key, color) in enumerate(keys):
        vals = [pc(c[key]) for _, c in cases]
        ax.barh(np.arange(len(cases)) + (j - 1) * width, vals, height=width, color=color, label=label)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(cases)), [c for c, _ in cases])
    ax.invert_yaxis()
    ax.set_xlabel("% change against reference days")
    ax.legend(fontsize=fs(medium, 8, 6), loc="upper right")
    grid(ax, "x")
    fig.subplots_adjust(left=0.34 if medium else 0.4)
    if medium:
        frame(
            fig,
            "Peak-day events need the control group, randomly timed ones barely do",
            "Change in consumption against reference days. On days chosen for constraint management the flat group also"
            "\nused more, so the dynamic group alone understates the cut at the peak and overstates the load before.",
        )
    save(fig, "fig3_peak_events", medium)


def fig4_monthly(r: dict, medium: bool) -> None:
    m = r["month_did"]
    months = m["months"]
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=size(medium, 4.0, 2.5))
    start = months.index("2013-01")
    end = months.index("2014-01")
    ax.axvspan(start - 0.5, end - 0.5, color=SHADE, lw=0)
    ax.fill_between(x, [pc(v) for v in m["lo"]], [pc(v) for v in m["hi"]], color="#d6d3ca", lw=0)
    ax.plot(x, [pc(v) for v in m["obs"]], color=INK, lw=1.6 if medium else 0.9, marker="o", ms=3 if medium else 1.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ticks = [i for i, s in enumerate(months) if s.endswith(("-01", "-07"))]
    ax.set_xticks(ticks, [months[i] for i in ticks])
    ax.set_ylabel("dynamic minus flat, %\n(July-December 2012 = 0)")
    ax.text(start + 0.2, ax.get_ylim()[1] * 0.9, "dynamic tariff in force", fontsize=fs(medium, 8, 6), color=INK2)
    grid(ax, "y")
    if medium:
        frame(
            fig,
            "Monthly consumption: a small gap that opened in 2013 and narrowed after",
            "Difference between the groups in the mean log of household monthly consumption, relative to July-December"
            "\n2012. Band: 95% bootstrap interval, resampling households. 890 dynamic and 3,473 flat households.",
        )
    save(fig, "fig4_monthly", medium)


def fig5_split_sample(r: dict, medium: bool) -> None:
    q = r["split"]["quartiles"]
    fig, ax = plt.subplots(figsize=size(medium, 3.8, 2.4))
    x = np.arange(len(q))
    width = 0.36
    ax.bar(x - width / 2, [pc(a) for _, a, _ in q], width, color="#e5a483", label="half used to rank (odd events)")
    ax.bar(x + width / 2, [pc(b) for _, _, b in q], width, color=HIGH, label="other half (even events)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, ["most responsive\nquarter", "second", "third", "least responsive\nquarter"])
    ax.set_ylabel("median response, %")
    ax.legend(fontsize=fs(medium, 8, 6), loc="lower right")
    grid(ax, "y")
    if medium:
        frame(
            fig,
            "Ranking households on the same events flatters the most responsive",
            "Dynamic-tariff households ranked by their response to half of the supply-following High events, and the"
            "\nresponse of the same quarters to the other half. Medians, net of the flat group's median.",
        )
    save(fig, "fig5_split_sample", medium)


def main() -> int:
    r = json.loads((RES / "results.json").read_text())
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for name in NAMES:
                globals()[name](r, medium)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
