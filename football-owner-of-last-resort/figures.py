"""Draw the three publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Categorical colours in a fixed order (blue, orange, aqua, yellow, magenta), validated for colour-vision deficiency
on adjacent pairs; every coloured mark also carries a direct label or a legend entry.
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
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, TEXT, MUTED, GRID, SURFACE = "#4d4d4d", "#191919", "#666666", "#e6e6e6", "#ffffff"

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
SOURCE_PANEL = "Source: author's panel of club control, 2026/27 (club, league and federation filings, press reports; see the data registry record)."


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def fig1(res: dict) -> None:
    """Who controls the clubs: stacked horizontal bars by league, five groups."""
    table = res["panel"]["table"]
    leagues = ["Premier League", "LaLiga", "Serie A", "Bundesliga", "Ligue 1", "Liga Portugal"]
    groups = [
        ("Members or founding club", ["members"]),
        ("Domestic owners", ["domestic private", "corporate", "dispersed", "court"]),
        ("Foreign private owners", ["foreign private"]),
        ("Funds and investor groups", ["funds and investor groups"]),
        ("State funds", ["state funds"]),
    ]
    counts = np.array([[sum(table[lg].get(k, 0) for k in keys) for _, keys in groups] for lg in leagues])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.80, bottom=0.20)
    y = np.arange(len(leagues))[::-1]
    left = np.zeros(len(leagues))
    for j, (name, _) in enumerate(groups):
        w = counts[:, j]
        ax.barh(y, w, left=left, height=0.62, color=SLOTS[j], edgecolor=SURFACE, linewidth=2, label=name)
        for i in range(len(leagues)):
            if w[i] >= 1:
                ax.text(left[i] + w[i] / 2, y[i], str(int(w[i])), ha="center", va="center", fontsize=9.5, color=TEXT)
        left += w
    ax.set_yticks(y, leagues)
    ax.set_xlim(0, 20.5)
    ax.set_xlabel("Number of first-division clubs, season 2026/27")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(-0.17, 1.13), frameon=False, fontsize=9, handlelength=1.2, columnspacing=1.2)
    title(fig, "Who controls the clubs", "114 first-division clubs by the kind of controller, big five leagues and Liga Portugal, 2026/27")
    source(fig, SOURCE_PANEL + " Domestic owners include companies, dispersed shareholders and, for Malaga, a court administrator.")
    fig.savefig(OUT / "fig1_who_controls.png")
    plt.close(fig)


def fig2(res: dict) -> None:
    """When the current controllers took control: one dot per club, rows by kind, filled dots for distress routes."""
    pts = res["timing"]["points"]
    rows = [
        ("Domestic owners", {"domestic private", "corporate", "court"}),
        ("Foreign private owners", {"foreign private"}),
        ("Funds and investor groups", {"funds and investor groups"}),
        ("State funds", {"state funds"}),
    ]
    lo = 1984
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.20, right=0.98, top=0.80, bottom=0.22)
    off_axis = []
    for i, (_name, kinds) in enumerate(rows):
        yy = len(rows) - 1 - i
        sel = [p for p in pts if p["group"] in kinds]
        years = [p["year"] for p in sel]
        by_year: dict[int, int] = {}
        for p in sorted(sel, key=lambda p: (p["year"], p["club"])):
            if p["year"] < lo:
                off_axis.append(f"{p['club']} {p['year']}")
                continue
            k = by_year.get(p["year"], 0)
            by_year[p["year"]] = k + 1
            dy = (k - 0) * 0.13 - 0.2
            if p["distress"]:
                ax.scatter(p["year"], yy + dy, s=58, color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            else:
                ax.scatter(p["year"], yy + dy, s=58, facecolor=SURFACE, edgecolor=INK, linewidth=1.4, zorder=3)
        med = float(np.median(years))
        ax.plot([med, med], [yy - 0.32, yy + 0.42], color=SLOTS[0], linewidth=2, zorder=2)
        ax.text(med, yy + 0.45, f"median {med:.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(lo, 2027.5)
    ax.set_xlabel("Season in which the current controller took control")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.scatter([], [], s=58, facecolor=SURFACE, edgecolor=INK, linewidth=1.4, label="bought in an ordinary sale")
    ax.scatter([], [], s=58, color=INK, label="arrived through insolvency, a creditor or administration")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.22, 1.12), ncol=2, frameon=False, fontsize=9)
    if off_axis:
        ax.text(lo + 0.3, -0.52, "Off the scale: " + ", ".join(off_axis), fontsize=8.5, color=MUTED, ha="left", va="bottom")
    title(
        fig,
        "Funds arrived last",
        f"Year the current controller took control, one dot per club; {len(pts)} clubs not controlled by members or dispersed shareholders",
    )
    source(fig, SOURCE_PANEL + " Distress routes are a lower bound: only documented cases are coded.")
    fig.savefig(OUT / "fig2_when_control_changed.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Left: share of simulated clubs whose members have lost the majority, by season. Right: share of a prize spent
    in a contest, by decisiveness, for two to four clubs."""
    grid = {(g["mu"], g["q"]): g for g in res["sim"]["grid"]}
    cases = [
        ((-30.0, 0.3), "loses EUR 15m a year on average"),
        ((-15.0, 0.3), "breaks even on average"),
        ((-15.0, 0.6), "earns EUR 15m a year on average"),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.22, wspace=0.28)
    t = np.arange(res["sim"]["years"] + 1)
    for j, (key, label) in enumerate(cases):
        yv = 100 * np.array(grid[key]["lost_by_year"])
        a.plot(t, yv, color=SLOTS[j], linewidth=2, label=f"club {label}")
        a.text(19.8, yv[-1] + 2.5, f"club {label}", color=TEXT, fontsize=8.8, ha="right", va="bottom")
    a.set_xlim(0, 20)
    a.set_ylim(0, 108)
    a.set_xticks([0, 5, 10, 15, 20])
    a.set_xlabel("Seasons from today")
    a.set_ylabel("Majority lost (% of simulated clubs)")
    a.set_title("A. Members pay EUR 5m into each recapitalisation", loc="left", fontsize=10.5, color=TEXT)

    r = np.array(res["contest"]["r"])
    for j, n in enumerate(["2", "3", "4"]):
        d = 100 * np.array(res["contest"]["dissipated"][n])
        bound = int(n) / (int(n) - 1)
        pure = r <= bound
        b.plot(r[pure], d[pure], color=SLOTS[j], linewidth=2, label=f"{n} clubs")
        b.plot(r[~pure], d[~pure], color=SLOTS[j], linewidth=2, linestyle=(0, (3, 2)))
    # direct labels where each line has room: (share level, side)
    for n, level, side in (("2", 40.0, "right"), ("3", 70.0, "right"), ("4", 90.0, "left")):
        nn = int(n)
        x = level / 100 * nn / (nn - 1)
        b.text(
            x + (0.05 if side == "right" else -0.05),
            level,
            f"{n} clubs",
            color=TEXT,
            fontsize=9,
            ha="left" if side == "right" else "right",
            va="center",
        )
    b.set_xlim(0, 2.5)
    b.set_ylim(0, 105)
    b.set_xlabel("How decisively spending buys the place (Tullock r)")
    b.set_ylabel("Share of the prize spent (%)")
    b.set_title("B. One place, several clubs bidding for it", loc="left", fontsize=10.5, color=TEXT)
    b.text(1.6, 52, "dashed: no symmetric pure\nequilibrium; the whole\nprize is spent", fontsize=8.3, color=MUTED, va="top")
    b.legend(loc="lower right", frameon=False, fontsize=9)
    title(
        fig,
        "How members lose clubs they never voted to sell",
        "Simulated club company with Benfica SAD's capital structure (left) and the contest for a Champions League place (right)",
    )
    source(
        fig,
        "Source: author's simulation, 20,000 paths, Champions League money EUR 50m, trading noise EUR 35m; chance of a Champions League season 0.3 (top two curves) or 0.6 (bottom curve).",
    )
    fig.savefig(OUT / "fig3_members_and_contest.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(res)
    fig2(res)
    fig3(res)


if __name__ == "__main__":
    main()
