"""Draw the four publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Categorical colours in a fixed order (blue, orange, aqua, yellow, magenta), validated for colour-vision deficiency
on adjacent pairs; every coloured mark carries a direct label or a legend entry.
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
INK, TEXT, MUTED, GRID, SURFACE, FAINT = "#4d4d4d", "#191919", "#666666", "#e6e6e6", "#ffffff", "#b3b3b3"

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
SOURCE = "Source: author's relocation panel, 1950-2025 (league histories; Wikipedia relocation record), data registry sports-franchise-relocation-1950-2025."


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def fig1(res: dict) -> None:
    """Relocation rate per 1,000 franchise-seasons, US leagues then European countries."""
    rows = res["by_league"]
    us = [r for r in rows if r["kind"] == "US"]
    eu = [r for r in rows if r["kind"] == "EU"]
    order = us + eu
    labels = [r["league"] for r in order]
    rates = [r["rate"] for r in order]
    colors = [SLOTS[1] if r["kind"] == "US" else SLOTS[0] for r in order]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.84, bottom=0.12)
    y = np.arange(len(order))
    ax.barh(y, rates, color=colors, edgecolor=SURFACE, linewidth=1.2, height=0.72)
    for yy, r in zip(y, order, strict=True):
        if r["rate"] > 0.05:
            ax.text(r["rate"] + 0.12, yy, f"{r['rate']:.1f}  ({r['relocations']} in {r['seasons']:,})", va="center", fontsize=9, color=TEXT)
        else:
            ax.text(0.12, yy, f"0  (0 in {r['seasons']:,} club-seasons)", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Metropolitan relocations per 1,000 franchise-seasons, 1950-2025")
    ax.set_xlim(0, 13)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.text(0.12, -0.72, "US major leagues", fontsize=9.5, color=SLOTS[1], fontweight="bold")
    ax.text(0.12, 4.52, "European top divisions", fontsize=9.5, color=SLOTS[0], fontweight="bold")
    title(
        fig,
        "US franchises move cities; European clubs do not",
        "Rate at which a top-tier team relocates to another metropolitan area, per 1,000 team-seasons",
    )
    source(fig, SOURCE, gap=0.66)
    fig.savefig(OUT / "fig1_relocation_rate.png")
    plt.close(fig)


def fig2(res: dict) -> None:
    """Timeline: every relocation as a tick by year and league."""
    relo = res["relocations"]
    us_leagues = ["NFL", "NBA", "MLB", "NHL", "MLS"]
    eu_row = "European\ntop flights"
    rows = us_leagues + [eu_row]
    ypos = {lg: i for i, lg in enumerate(rows)}
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.82, bottom=0.14)
    for lg in us_leagues:
        ax.axhline(ypos[lg], color=GRID, lw=1, zorder=0)
    ax.axhline(ypos[eu_row], color=GRID, lw=1, zorder=0)
    for r in relo:
        if r["league"] in us_leagues:
            ax.scatter([r["year"]], [ypos[r["league"]]], s=60, color=SLOTS[1], edgecolor=SURFACE, linewidth=1, zorder=3)
    # the one European case, flagged, on the European row
    eu = [r for r in relo if r["country"] == "GBR"]
    for r in eu:
        ax.scatter([r["year"]], [ypos[eu_row]], s=90, color=SLOTS[0], edgecolor=SURFACE, linewidth=1.5, zorder=3, marker="D")
        ax.annotate(
            "Wimbledon to\nMilton Keynes (2nd tier)",
            (r["year"], ypos[eu_row]),
            xytext=(-10, 18),
            textcoords="offset points",
            fontsize=8.5,
            color=SLOTS[0],
            ha="right",
            va="bottom",
        )
    ax.set_yticks(list(ypos.values()), rows)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(1948, 2027)
    ax.set_xlabel("Year of relocation")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    title(
        fig,
        "Fifty-five moves on one side, one contested move on the other",
        "Every metropolitan relocation of a top-tier franchise, 1950-2025 (orange: US major leagues; blue: European football)",
    )
    source(fig, SOURCE, gap=0.72)
    fig.savefig(OUT / "fig2_timeline.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Guardrail index: stacked bars, which structural features each league/country has."""
    guard = res["guardrails"]
    names = {
        "promotion_relegation": "Promotion and relegation",
        "no_territorial_monopoly": "No protected territory",
        "no_closed_membership": "Open membership",
        "local_licensing": "Licence tied to locality",
        "fan_member_ownership": "Member or 50+1 ownership",
        "identity_tied_to_place": "Identity bound to the town",
    }
    keys = list(names)
    palette = [SLOTS[0], SLOTS[2], SLOTS[3], SLOTS[1], SLOTS[4], "#7a5195"]
    order = [g for g in guard if g["kind"] == "US"] + [g for g in guard if g["kind"] == "EU"]
    labels = [g["entity"] for g in order]
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    fig.subplots_adjust(left=0.13, right=0.72, top=0.84, bottom=0.10)
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for k, col in zip(keys, palette, strict=True):
        vals = np.array([g[k] for g in order], dtype=float)
        ax.barh(y, vals, left=left, color=col, edgecolor=SURFACE, linewidth=1.5, height=0.72, label=names[k])
        left += vals
    for yy, g in zip(y, order, strict=True):
        ax.text(g["index"] + 0.12, yy, f"{g['index']}/6", va="center", fontsize=9.5, color=TEXT, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.3)
    ax.set_xlabel("Number of structural guardrails against relocation")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    title(
        fig, "Nothing holds a US franchise in place; six things hold a European club", "Which anti-relocation guardrails each league or country has"
    )
    source(fig, "Source: author's classification; see the companion README.", gap=0.60)
    fig.savefig(OUT / "fig3_guardrails.png")
    plt.close(fig)


def fig4(res: dict) -> None:
    """The erosion model: relocation surplus under four configurations."""
    er = res["erosion"]
    cfgs = er["configs"]
    short = [
        "US major league\n(closed, no veto)",
        "Europe today\n(open + member veto)",
        "Europe, veto bought out\n(open pyramid)",
        "Europe, closed Super League\n(no veto)",
    ]
    surpluses = [c["surplus"] for c in cfgs]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.82, bottom=0.18)
    x = np.arange(len(cfgs))
    cap = -0.75  # draw the veto (-inf) as a capped bar
    heights = [s if s is not None else cap for s in surpluses]
    colors = []
    for s in surpluses:
        if s is None or s <= 0:
            colors.append(SLOTS[0])
        else:
            colors.append(SLOTS[1])
    ax.bar(x, heights, color=colors, edgecolor=SURFACE, linewidth=1.2, width=0.62)
    ax.axhline(0, color=MUTED, lw=1)
    for xi, (s, h) in enumerate(zip(surpluses, heights, strict=True)):
        if s is None:
            ax.text(xi, cap - 0.06, "member veto\n(no deal)", ha="center", va="top", fontsize=9, color=SLOTS[0])
        else:
            ax.text(
                xi,
                h + (0.04 if h >= 0 else -0.04),
                f"{s:+.2f}",
                ha="center",
                va="bottom" if h >= 0 else "top",
                fontsize=10,
                color=TEXT,
                fontweight="bold",
            )
    ax.set_xticks(x, short, fontsize=9)
    ax.set_ylabel("Relocation surplus to the owner\n(units of a closed-league franchise premium)")
    ax.set_ylim(-0.95, 0.85)
    ax.grid(axis="x", visible=False)
    ax.text(0.02, 0.62, "relocation pays", fontsize=9, color=SLOTS[1], transform=ax.get_yaxis_transform(), ha="left")
    ax.text(0.02, -0.25, "relocation does not pay", fontsize=9, color=SLOTS[0], transform=ax.get_yaxis_transform(), ha="left")
    title(
        fig,
        "Both guardrails have to fall before a European club can be moved",
        "A stylized relocation surplus; it turns positive only when the league is closed and the member veto is gone",
    )
    source(
        fig,
        f"Source: author's stylized model (fan-equity loss {er['fan_equity']:.2f}, threshold g* = {er['g_star']:.2f}); illustrative, not an estimate.",
        gap=0.74,
    )
    fig.savefig(OUT / "fig4_erosion_model.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f(res)


if __name__ == "__main__":
    main()
