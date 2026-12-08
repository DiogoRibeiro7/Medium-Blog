"""Draw the five publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: orange for leading or for the richer group, blue for the comparison group or for leaving,
aqua for pioneers, near-black for medians and exits, grey for everything in the background. Every
coloured mark carries a direct label or a legend entry.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
RESULTS = HERE / "results" / "results.json"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, TEXT, MUTED, GRID, BACK = "#191919", "#191919", "#666666", "#e6e6e6", "#b8b8b8"
SOURCE = "pioneers-and-followers-2026-12-08 (DiogoRibeiro7/data), sources per row; Fortune 500 lists via cmusam/fortune500"
LAST_YEAR = 2026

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

# Short row labels for the lanes figure.
SHORT = {
    "polaroid-instant": "Polaroid",
    "kodak-instant": "Kodak",
    "fujifilm-instant": "Fujifilm",
    "xerox-copiers": "Xerox",
    "ibm-copiers": "IBM",
    "kodak-copiers": "Kodak",
    "canon-copiers": "Canon",
    "royalcrown-dietrite": "Royal Crown (Diet Rite)",
    "cocacola-tab-dietcoke": "Coca-Cola (Tab, Diet Coke)",
    "pepsico-dietpepsi": "PepsiCo (Diet Pepsi)",
    "rheingold-gablingers": "Rheingold (Gablinger's)",
    "meisterbrau-lite": "Meister Brau",
    "miller-lite": "Miller (Philip Morris)",
    "anheuserbusch-light": "Anheuser-Busch",
    "coors-light": "Coors",
    "emi-ct": "EMI",
    "ge-ct": "General Electric",
    "dehavilland-comet": "de Havilland (Comet)",
    "boeing-707": "Boeing",
    "douglas-dc8": "Douglas",
    "gd-convair880": "General Dynamics (Convair)",
    "airbus-a300": "Airbus",
    "visicorp-visicalc": "VisiCalc",
    "lotus-123": "Lotus 1-2-3",
    "microsoft-excel": "Microsoft Excel",
    "netscape-navigator": "Netscape",
    "microsoft-ie": "Internet Explorer",
    "mozilla-firefox": "Firefox",
    "google-chrome": "Chrome",
    "webcrawler-search": "WebCrawler",
    "dec-altavista": "AltaVista (DEC)",
    "yahoo-search": "Yahoo",
    "google-search": "Google",
    "microsoft-msn-bing": "MSN Search / Bing",
    "sixdegrees": "SixDegrees",
    "friendster": "Friendster",
    "myspace": "MySpace",
    "facebook": "Facebook",
    "google-orkut": "Orkut (Google)",
    "google-plus": "Google+",
    "mapquest": "MapQuest",
    "google-maps": "Google Maps",
    "saehan-mpman": "MPMan (Saehan)",
    "diamond-rio": "Rio (Diamond)",
    "creative-nomad": "Creative",
    "apple-ipod": "iPod",
    "microsoft-zune": "Zune",
    "ibm-simon": "IBM Simon",
    "nokia-smartphones": "Nokia",
    "apple-iphone": "iPhone",
    "samsung-galaxy": "Samsung",
    "amazon-firephone": "Fire Phone",
    "nuvomedia-rocket": "Rocket eBook",
    "sony-reader": "Sony Reader",
    "amazon-kindle": "Kindle",
    "bn-nook": "Nook",
    "microsoft-tabletpc": "Windows Tablet PC",
    "apple-ipad": "iPad",
    "samsung-galaxytab": "Galaxy Tab",
    "hp-touchpad": "HP TouchPad",
    "amazon-kindlefire": "Kindle Fire",
    "amazon-echo": "Amazon Echo",
    "google-home": "Google Home",
    "apple-homepod": "HomePod",
    "amazon-aws": "AWS",
    "google-cloud": "Google Cloud",
    "microsoft-azure": "Azure",
    "netflix-streaming": "Netflix",
    "hulu-plus": "Hulu",
    "amazon-primevideo": "Prime Video",
    "disney-plus": "Disney+",
    "rhapsody": "Rhapsody",
    "spotify": "Spotify",
    "apple-music": "Apple Music",
    "google-playmusic": "Google Play Music",
    "hipchat": "HipChat",
    "slack": "Slack",
    "microsoft-teams": "Microsoft Teams",
    "ebay": "eBay",
    "yahoo-auctions": "Yahoo Auctions",
    "amazon-auctions": "Amazon Auctions",
}


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str = SOURCE, y: float = -0.02) -> None:
    fig.text(
        0.0,
        y,
        f"Source: {text}. Diogo Ribeiro, Medium-Blog/pioneer-follower-survival.",
        fontsize=8,
        color=MUTED,
        ha="left",
        transform=fig.transFigure,
    )


def step(ax, x, y, **kw) -> None:
    ax.step(x, y, where="post", **kw)


def lanes_panel(ax, E: pd.DataFrame, x0: int, x1: int) -> None:
    """One horizontal lane per entry, grouped by category in order of the pioneer's entry."""
    order = E[E["role"] == "pioneer"].sort_values("entry_year")["category_id"].tolist()
    y, ticks, labels = 0, [], []
    for cat in order:
        g = E[E["category_id"] == cat].copy()
        g["is_pioneer"] = g["role"] == "pioneer"
        g = g.sort_values(["is_pioneer", "entry_year"], ascending=[False, True])
        ax.text(x0 + 0.3, y + 0.15, g["category"].iloc[0], fontsize=9.5, fontweight="bold", color=TEXT, va="center", ha="left")
        y += 1.15
        for _, r in g.iterrows():
            start = int(r["entry_year"])
            end = int(r["exit_year"]) if pd.notna(r["exit_year"]) else int(r["observed_until"])
            ax.plot([start, max(end, start + 0.35)], [y, y], color=BACK, lw=2.2, solid_capstyle="butt", zorder=2)
            if pd.notna(r["leader_year"]):
                lead_end = int(r["lost_lead_year"]) if pd.notna(r["lost_lead_year"]) else end
                ax.plot(
                    [int(r["leader_year"]), max(lead_end, int(r["leader_year"]) + 0.6)], [y, y], color=ORANGE, lw=5.0, solid_capstyle="butt", zorder=3
                )
            marker_color = AQUA if r["role"] == "pioneer" else INK
            ax.plot(start, y, "o", ms=5.5 if r["role"] == "pioneer" else 4.0, color=marker_color, zorder=4)
            if pd.notna(r["exit_year"]):
                ax.plot(int(r["exit_year"]), y, marker="x", ms=6, mew=1.6, color=INK, zorder=5)
            elif end >= LAST_YEAR - 1:
                ax.plot(end + 0.3, y, marker=">", ms=4, color=BACK, zorder=2)
            ticks.append(y)
            labels.append(SHORT.get(r["entry_id"], r["firm"]))
            y += 1.0
        y += 0.6
    ax.set_ylim(y, -0.6)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(x0, x1)
    ax.grid(axis="y", visible=False)


def fig1_lanes(res: dict) -> None:
    E = pd.DataFrame(res["entrants"])
    classic = E[E["domain"] == "classic"]
    tech = E[E["domain"] == "tech"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 13.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.42})
    fig.subplots_adjust(top=0.885)
    lanes_panel(axes[0], classic, 1945, 2027)
    lanes_panel(axes[1], tech, 1993, 2027)
    axes[0].set_title("Classic categories (first seller before 1990)", loc="left", fontsize=10.5, color=TEXT)
    axes[1].set_title("Tech categories", loc="left", fontsize=10.5, color=TEXT)
    handles = [
        plt.Line2D([], [], color=AQUA, marker="o", ls="", ms=6, label="Pioneer enters"),
        plt.Line2D([], [], color=INK, marker="o", ls="", ms=4.5, label="Follower enters"),
        plt.Line2D([], [], color=BACK, lw=2.5, label="Selling, not leading"),
        plt.Line2D([], [], color=ORANGE, lw=5, label="Leading the category"),
        plt.Line2D([], [], color=INK, marker="x", ls="", ms=6, mew=1.6, label="Left the category"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.928), ncol=5, frameon=False, fontsize=9.5)
    title(
        fig,
        "Who sold first, who led, who left: 81 entries in 21 product categories, 1948-2026",
        "Each lane is one firm in one category. Lanes end at the exit or at the last year a source confirms the firm's status.",
    )
    source(fig, y=0.075)
    fig.savefig(OUT / "fig1_market_lanes.png")
    plt.close(fig)


def fig2_pioneers(res: dict) -> None:
    km = pd.DataFrame(res["pioneer_km"])
    P = pd.DataFrame(res["pioneers"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.55})
    fig.subplots_adjust(top=0.82)
    ax = axes[0]
    t = np.concatenate([[0], km["time"].to_numpy()])
    s = np.concatenate([[1], km["survival"].to_numpy()])
    lo = np.concatenate([[1], km["lower"].to_numpy(dtype=float)])
    hi = np.concatenate([[1], km["upper"].to_numpy(dtype=float)])
    lo, hi = np.where(np.isnan(lo), s, lo), np.where(np.isnan(hi), s, hi)
    tmax = float(P["tenure"].max())
    t = np.append(t, tmax)
    s, lo, hi = np.append(s, s[-1]), np.append(lo, lo[-1]), np.append(hi, hi[-1])
    ax.fill_between(t, lo, hi, step="post", color=AQUA, alpha=0.18, lw=0)
    step(ax, t, s, color=AQUA, lw=2.4)
    cens = P[~P["lost"]]
    for _, r in cens.iterrows():
        sv = s[np.searchsorted(t, r["tenure"], side="right") - 1]
        ax.plot(r["tenure"], sv, marker="|", ms=12, mew=2, color=INK)
    med = km[km["survival"] <= 0.5]["time"].iloc[0]
    ax.plot([0, med], [0.5, 0.5], color=INK, lw=1, ls=":")
    ax.plot([med, med], [0, 0.5], color=INK, lw=1, ls=":")
    ax.text(med + 1.2, 0.52, f"median {med:.0f} years", fontsize=9.5, color=INK)
    ax.text(28, 0.30, "| still leading when last observed", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, tmax + 2)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("Years since the pioneer's entry")
    ax.set_ylabel("Pioneers still leading (Kaplan-Meier, 95% band)")
    ax.set_title("16 of 21 pioneers lost the lead", loc="left", fontsize=10.5, color=TEXT)

    ax = axes[1]
    P = P.sort_values("tenure")
    yy = np.arange(len(P))
    for y, (_, r) in zip(yy, P.iterrows(), strict=True):
        col = ORANGE if r["lost"] else BLUE
        ax.barh(y, max(r["tenure"], 0.4), color=col, height=0.62)
        if not r["lost"]:
            ax.plot(r["tenure"] + 0.9, y, marker=">", color=BLUE, ms=5)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r['category']} ({r['entry_year']})" for _, r in P.iterrows()], fontsize=8.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Years the pioneer led")
    ax.set_title("Tenure of each pioneer", loc="left", fontsize=10.5, color=TEXT)
    ax.text(P["tenure"].max() * 0.45, 2.0, "lost the lead", color=ORANGE, fontsize=9.5, fontweight="bold")
    ax.text(P["tenure"].max() * 0.45, 0.6, "still leading (censored)", color=BLUE, fontsize=9.5, fontweight="bold")
    title(
        fig,
        "How long the first seller kept its category",
        "Kaplan-Meier estimate over 21 pioneers, with the tenure of each one; years are whole calendar years.",
    )
    source(fig, y=-0.04)
    fig.savefig(OUT / "fig2_pioneer_tenure.png")
    plt.close(fig)


def cif_panel(ax, curves: dict, names: dict[str, str], colors: dict[str, str], horizon: float = 25) -> None:
    labels = []
    for key in ("1", "0"):
        c = pd.DataFrame(curves[key])
        c = c[c["time"] <= horizon]
        t = np.concatenate([[0], c["time"].to_numpy(), [horizon]])
        f1 = np.concatenate([[0], c["cif_1"].to_numpy(), [c["cif_1"].iloc[-1]]])
        f2 = np.concatenate([[0], c["cif_2"].to_numpy(), [c["cif_2"].iloc[-1]]])
        step(ax, t, f1, color=colors[key], lw=2.4)
        step(ax, t, f2, color=colors[key], lw=1.6, ls="--")
        labels.append([f1[-1], f"{names[key]}: led", colors[key], "bold"])
        labels.append([f2[-1], f"{names[key]}: left", colors[key], "normal"])
    labels.sort(key=lambda r: r[0])
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 0.04)
    for y, text, col, weight in labels:
        ax.text(horizon + 0.4, y, text, color=col, fontsize=9, va="center", fontweight=weight)
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("Years since the follower's entry")
    ax.set_ylabel("Cumulative incidence (Aalen-Johansen)")


def fig3_followers(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"wspace": 0.75})
    fig.subplots_adjust(top=0.80, right=0.86)
    cif_panel(axes[0], res["money_curves"], {"1": "richer", "0": "not richer"}, {"1": ORANGE, "0": BLUE})
    axes[0].set_title("By money: richer than the leader at entry", loc="left", fontsize=10.5, color=TEXT)
    cif_panel(axes[1], res["assets_curves"], {"1": "with assets", "0": "without"}, {"1": ORANGE, "0": BLUE})
    axes[1].set_title("By assets: a channel, default or catalogue", loc="left", fontsize=10.5, color=TEXT)
    title(
        fig,
        "Followers: share that took the lead (solid) or left without leading (dashed)",
        "Competing risks over 60 followers (53 with a money code); followers still in the race are censored at their last confirmed year.",
    )
    source(fig, y=-0.04)
    fig.savefig(OUT / "fig3_follower_cumulative_incidence.png")
    plt.close(fig)


def stacked(ax, rows: list[tuple[str, int, int, int]]) -> None:
    yy = np.arange(len(rows))[::-1]
    for y, (_label, led, racing, left) in zip(yy, rows, strict=True):
        n = led + racing + left
        x = 0
        for val, col in ((led, ORANGE), (racing, BACK), (left, BLUE)):
            if val:
                ax.barh(y, val / n, left=x, color=col, height=0.62, edgecolor="white", linewidth=1.5)
                tc = "white" if col != BACK else INK
                ax.text(x + val / n / 2, y, f"{val}", ha="center", va="center", fontsize=9.5, color=tc, fontweight="bold")
            x += val / n
        ax.text(1.02, y, f"n = {n}", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.grid(axis="y", visible=False)


def fig4_cells(res: dict) -> None:
    cells = {(c["money"], c["assets"]): c for c in res["cells"]}
    rows_a = []
    for m, a, label in (
        (1, 1, "Richer, with assets"),
        (1, 0, "Richer, no assets"),
        (0, 1, "Not richer, with assets"),
        (0, 0, "Not richer, no assets"),
    ):
        c = cells[(m, a)]
        rows_a.append((label, c["led"], c["racing"], c["left"]))
    F = pd.DataFrame(res["followers"])
    F = F[F["money"].notna()]
    rows_b = []
    for ap, m, label in (
        (True, 1, "Against the pioneer, richer"),
        (True, 0, "Against the pioneer, not richer"),
        (False, 1, "Against a later leader, richer"),
        (False, 0, "Against a later leader, not richer"),
    ):
        g = F[(F["against_pioneer"] == ap) & (F["money"] == m)]
        rows_b.append((label, int((g["cause"] == 1).sum()), int((g["cause"] == 0).sum()), int((g["cause"] == 2).sum())))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.85})
    fig.subplots_adjust(top=0.70)
    stacked(axes[0], rows_a)
    axes[0].set_title("Money and assets at entry", loc="left", fontsize=10.5, color=TEXT)
    stacked(axes[1], rows_b)
    axes[1].set_title("Money, by the leader they entered against", loc="left", fontsize=10.5, color=TEXT)
    for ax in axes:
        ax.set_xlabel("Share of followers in the group (counts in the bars)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="Took the lead"),
        plt.Rectangle((0, 0), 1, 1, color=BACK, label="Still in the race"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Left without leading"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.825), ncol=3, frameon=False, fontsize=9.5)
    title(
        fig,
        "Outcomes of 53 followers with a money code",
        "Richer: the entrant's parent had more revenue than the category leader's parent in the entry year.",
    )
    source(fig, y=-0.06)
    fig.savefig(OUT / "fig4_money_assets_outcomes.png")
    plt.close(fig)


def fig5_displacements(res: dict) -> None:
    D = pd.DataFrame(res["displacements"]).sort_values("pioneer_entry", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    fig.subplots_adjust(top=0.78, left=0.31)
    for y, r in D.iterrows():
        m = r["money"]
        col = MUTED if pd.isna(m) else (ORANGE if int(m) == 1 else BLUE)
        e, lead = r["entry_year"] - r["pioneer_entry"], r["leader_year"] - r["pioneer_entry"]
        ax.plot([0, lead], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(e, y, "o", ms=8, mfc="white", mec=col, mew=2, zorder=3)
        ax.plot(lead, y, "o", ms=8, color=col, zorder=4)
        ax.text(lead + 1.0, y, f"{r['displacer'].split(' (')[0]}", va="center", fontsize=8.8, color=col)
    ax.axvline(13, color=INK, lw=1, ls=":")
    ax.text(13.6, 7.0, "Golder & Tellis: early leaders entered\n13 years after the pioneer, on average", fontsize=8.5, color=INK, va="center")
    ax.set_yticks(range(len(D)))
    ax.set_yticklabels([f"{r['category']} (pioneer {r['pioneer_entry']})" for _, r in D.iterrows()], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.5, 66)
    ax.set_xlabel("Years after the pioneer's entry")
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=INK, mew=2, label="Displacer enters"),
        plt.Line2D([], [], marker="o", ls="", ms=8, color=INK, label="Displacer leads"),
        plt.Line2D([], [], marker="s", ls="", ms=8, color=ORANGE, label="Richer than the leader it entered against"),
        plt.Line2D([], [], marker="s", ls="", ms=8, color=BLUE, label="Not richer"),
        plt.Line2D([], [], marker="s", ls="", ms=8, color=MUTED, label="No comparison (pioneer gone or no figures)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.855), ncol=2, frameon=False, fontsize=9)
    title(
        fig,
        "The firm that took each category from its pioneer",
        "16 categories in which a follower led after the pioneer; colour shows money at the displacer's entry.",
    )
    source(fig, y=-0.03)
    fig.savefig(OUT / "fig5_displacements.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = json.loads(RESULTS.read_text())
    fig1_lanes(res)
    fig2_pioneers(res)
    fig3_followers(res)
    fig4_cells(res)
    fig5_displacements(res)


if __name__ == "__main__":
    main()
