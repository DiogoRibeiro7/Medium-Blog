"""Draw the article's figures from results/, once for Medium and once for print.

    python figures.py

Medium versions (PNG, with title, subtitle and credit) go to ``publication_figures/``. Print versions
(PDF, 4.6 inches wide, no title, marks that survive greyscale) go to ``figures/print/``; their captions belong to the
book's LaTeX source.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b0"
LIGHT_BLUE, LIGHT_ORANGE = "#cde2fb", "#fbd5c4"
CREDIT_DE = "Data: Bundesnetzagentur, onshore wind tender statistics and results (rounds May 2017 to Nov 2026)."
CREDIT_US = "Data: BOEM, offshore wind lease sale results, round-by-round results and lease table (Sep 2026)."
CREDIT_NY = "Data: NYSERDA, Large-scale Renewable Projects, data.ny.gov (data through 30 Sep 2026)."
CODE = "Code: Medium-Blog/wind-auctions-winners-curse. Figure: Diogo Ribeiro."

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


def frame(fig, title: str, subtitle: str, credit: str, top_in: float = 0.95, bottom_in: float = 0.95) -> None:
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.38 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.01, 0.1 / h, credit + "\n" + CODE, fontsize=6.8, color=MUTED, ha="left", va="bottom", linespacing=1.4)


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


def fig_selection(r: dict, medium: bool) -> None:
    """The lowest 40% of 2,000 normal estimates and how far their mean sits from the mean of all."""
    with plt.rc_context(MEDIUM if medium else PRINT):
        x = np.array(r["theory_draws"])
        cut = np.quantile(x, 0.4)
        fig, ax = plt.subplots(figsize=size(medium, 4.6, 2.6))
        bins = np.linspace(-3.6, 3.6, 49)
        ax.hist(x[x > cut], bins=bins, color=GREY, edgecolor="white", lw=0.5, label="bids that lose")
        ax.hist(x[x <= cut], bins=bins, color=BLUE, edgecolor="white", lw=0.5, label="bids that win (lowest 40%)")
        top = ax.get_ylim()[1]
        for v, lab, ls, ha, dx in (
            (x.mean(), "mean of all bids", "-", "left", 0.06),
            (x[x <= cut].mean(), "mean of winning bids", "--", "right", -0.06),
        ):
            ax.axvline(v, color=INK, lw=1.1, ls=ls)
            ax.text(v + dx, top * 0.97, lab, fontsize=8 if medium else 6.5, color=INK, va="top", ha=ha)
        ax.annotate(
            "",
            xy=(x[x <= cut].mean(), top * 0.86),
            xytext=(x.mean(), top * 0.86),
            arrowprops={"arrowstyle": "<->", "color": INK2, "lw": 0.9},
        )
        ax.text(
            (x.mean() + x[x <= cut].mean()) / 2,
            top * 0.79,
            "h(0.4) = 0.97 σ",
            ha="center",
            fontsize=8 if medium else 6.5,
            color=INK2,
        )
        ax.set_xlabel("estimation error of a bid, in standard deviations (negative: cost underestimated)")
        ax.set_ylabel("bids")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), fontsize=8 if medium else 6.5)
        grid(ax)
        if medium:
            frame(
                fig,
                "Selection on optimism: winners are the bids that erred low",
                "2,000 simulated bids with normal estimation errors; a procurement auction awards the lowest 40%."
                "\nThe winners' mean error is −h(s)σ, with h the inverse Mills ratio at the awarded share s.",
                "Simulation, seed 20261206.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig1_selection", medium)


def fig_de_rounds(r: dict, medium: bool) -> None:
    """Mean award and ceiling, and bid volume over tendered volume, for every German round."""
    de = r["de"]
    t = pd.to_datetime(de["date"])
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, (a1, a2) = plt.subplots(
            2, 1, figsize=size(medium, 6.4, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]}
        )
        a1.step(t, de["ceiling"], where="post", color=GREY, lw=1.4, label="ceiling price")
        a1.plot(t, de["award_mean"], color=BLUE, lw=1.8, marker="o", ms=3.5, label="volume-weighted mean award")
        a1.set_ylabel("ct/kWh")
        a1.set_ylim(3, 7.8)
        a1.legend(loc="lower left", fontsize=8 if medium else 6.5, ncol=2)
        grid(a1)
        comp = np.array(de["comp"])
        a2.bar(t, comp, width=55, color=[ORANGE if c > 1 else GREY for c in comp], edgecolor="white", lw=0.3)
        a2.axhline(1, color=INK2, lw=0.9)
        a2.set_ylabel("bid volume ÷\ntendered volume")
        a2.text(t[0], 1.05, "oversubscribed above 1", fontsize=7.5 if medium else 6, color=INK2, va="bottom")
        grid(a2)
        a2.xaxis.set_major_locator(mdates.YearLocator())
        a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if medium:
            frame(
                fig,
                "German onshore wind tenders: competition came back, and award values fell",
                "Every bidding date from May 2017 to November 2026. Orange bars: more volume bid than tendered,"
                "\nso the lowest bids were selected; grey bars: nearly every valid bid won, most at the ceiling.",
                CREDIT_DE,
            )
        else:
            fig.tight_layout()
        save(fig, "fig2_de_rounds", medium)


def fig_de_gap(r: dict, medium: bool) -> None:
    """Gap between the mean bid and the mean award against h(s), rounds with at most 90% awarded."""
    de = pd.DataFrame({k: v for k, v in r["de"].items() if k != "fit"})
    de["date"] = pd.to_datetime(de["date"])
    d = de[(de["s"] < 0.9) & de["gap"].notna()]
    groups = [
        ("2017 (citizens' privileges)", d["date"].dt.year == 2017, ORANGE, "s"),
        ("2018 to 2021", d["date"].dt.year.between(2018, 2021), MUTED, "o"),
        ("Nov 2024 to Aug 2026", d["date"] >= "2024-11-01", BLUE, "D"),
    ]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 5.0, 3.0))
        hh = np.linspace(0, 1.1, 50)
        for name, m, col, mk in groups:
            g = d[m]
            slope = r["de"]["fit"][name.replace("2018 to 2021", "2018-2021")]
            ax.plot(hh, slope * hh, color=col, lw=0.9, ls=":")
            ms = 34 if medium else 14
            ax.scatter(g["h"], g["gap"], s=ms, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3, label=name)
            nudge = {"2017 (citizens' privileges)": 0.012, "Nov 2024 to Aug 2026": -0.012}.get(name, 0.0)
            ax.text(
                1.12, slope * 1.1 + nudge, f"σ ≈ {slope:.2f} ct", color=col, fontsize=7.5 if medium else 6, va="center"
            )
        for _, x in d[d["gap"] > 0.1].iterrows():
            ax.annotate(
                f"{x['date']:%b %Y}",
                (x["h"], x["gap"]),
                xytext=(-6, 4),
                textcoords="offset points",
                ha="right",
                fontsize=7.5 if medium else 6,
                color=INK2,
            )
        ax.axhline(0, color=GREY, lw=0.8)
        ax.legend(loc="upper left", fontsize=8 if medium else 6.5)
        ax.set_xlim(0, 1.3)
        ax.set_xlabel("h(s): selection intensity at the awarded share s of the bid volume")
        ax.set_ylabel("mean bid − mean award (ct/kWh)")
        grid(ax)
        if medium:
            frame(
                fig,
                "The winner's curse gap, measured round by round",
                "Rounds in which at most 90% of the bid volume won. The normal model predicts gap = σ·h(s):"
                "\na line through the origin whose slope is the spread of the bids (dotted, fitted per period).",
                CREDIT_DE,
            )
        else:
            fig.tight_layout()
        save(fig, "fig3_de_gap", medium)


def fig_de_realisation(r: dict, medium: bool) -> None:
    """Realisation rate of each round from 2017 to 2021, by how much of the bid volume won."""
    de = pd.DataFrame({k: v for k, v in r["de"].items() if k != "fit"})
    de["date"] = pd.to_datetime(de["date"])
    d = de[de["realisation"].notna()].reset_index(drop=True)
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 4.8, 2.9))
        cols = [ORANGE if s < 0.9 else GREY for s in d["s"]]
        ax.bar(range(len(d)), d["realisation"], color=cols, edgecolor="white", lw=0.4)
        hatch_idx = [i for i, t in enumerate(d["date"]) if t.year == 2017]
        for i in hatch_idx:
            ax.bar(i, d.loc[i, "realisation"], color="none", edgecolor=INK2, hatch="///", lw=0)
        for i, v in enumerate(d["realisation"]):
            ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.8 if medium else 5.2, color=INK2)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels([t.strftime("%b\n%y") for t in d["date"]], fontsize=7 if medium else 5.2)
        ax.set_ylabel("realisation rate (%)")
        ax.set_ylim(0, 128)
        ax.set_yticks(range(0, 101, 20))
        ax.bar(-5, 0, color=ORANGE, label="at most 90% of the bid volume won (selection)")
        ax.bar(-5, 0, color=GREY, label="over 90% won")
        ax.bar(-5, 0, color="white", edgecolor=INK2, hatch="///", label="2017: citizens' energy privileges")
        ax.set_xlim(-0.7, len(d) - 0.3)
        ax.legend(loc="upper left", fontsize=7.5 if medium else 5.5, ncol=3, handlelength=1.2, columnspacing=1.0)
        grid(ax)
        if medium:
            frame(
                fig,
                "After 2017, the rounds with selection were built more often, not less",
                "Share of awarded capacity commissioned, by bidding date, as published by the Bundesnetzagentur"
                "\n(2018 rounds measured three months after the deadline). Later rounds are not yet due.",
                CREDIT_DE,
            )
        else:
            fig.tight_layout()
        save(fig, "fig4_de_realisation", medium)


def fig_bight(r: dict, medium: bool) -> None:
    """Each New York Bight bidder's highest offer per acre on any lease, and what the winners paid."""
    d = pd.DataFrame(r["bight_bidders"]).sort_values("top_per_acre").reset_index(drop=True)
    names = {
        "Bight Wind Holdings, LLC": "Bight Wind (RWE, National Grid)",
        "Attentive Energy LLC": "Attentive Energy (TotalEnergies)",
        "OW Ocean Winds East, LLC": "OW Ocean Winds East (Bluepoint)",
        "Atlantic Shores Offshore Wind Bight, LLC": "Atlantic Shores Bight",
        "Mid-Atlantic Offshore Wind LLC": "Mid-Atlantic Offshore Wind",
        "Invenergy Wind Offshore LLC": "Invenergy",
        "US Mainstream Offshore LLC": "US Mainstream Offshore",
        "SSE Renewables North America Offshore Wind LLC": "SSE Renewables",
        "Avangrid Renewables, LLC": "Avangrid",
        "Equinor Wind US LLC": "Equinor",
        "GW Offshore Wind LLC": "GW Offshore Wind",
        "CPV Offshore Wind LP": "CPV Offshore Wind",
        "547 Energy LLC": "547 Energy",
        "US Wind Inc.": "US Wind",
    }
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 5.0, 3.0))
        y = np.arange(len(d))
        cols = [BLUE if w else GREY for w in d["won"]]
        ax.hlines(y, 0, d["top_per_acre"], color=cols, lw=2.0 if medium else 1.2)
        ax.scatter(d["top_per_acre"], y, color=cols, s=34 if medium else 12, zorder=3)
        w = d[d["won"]]
        ax.scatter(
            w["paid_per_acre"],
            w.index,
            marker="|",
            s=160 if medium else 60,
            color=INK,
            lw=1.6,
            zorder=4,
            label="price paid (winners)",
        )
        ax.set_yticks(y)
        ax.set_yticklabels([names.get(b, b) for b in d["bidder"]], fontsize=7.5 if medium else 5.5)
        ax.scatter([], [], color=BLUE, s=30, label="highest offer, won a lease")
        ax.scatter([], [], color=GREY, s=30, label="highest offer, won nothing")
        ax.legend(loc="lower right", fontsize=7.5 if medium else 6)
        ax.set_xlabel("highest bid per acre on any lease, any round ($)")
        ax.set_xlim(0, 12000)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        grid(ax, "x")
        if medium:
            frame(
                fig,
                "New York Bight, February 2022: the losers offered as much as the winners",
                "Ascending clock auction for six leases, 14 bidders, 64 rounds. Each bar is a bidder's highest offer"
                "\nper acre; the tick is what each winner paid. Five winners paid less than the best losing offer.",
                CREDIT_US,
            )
        else:
            fig.tight_layout()
        save(fig, "fig5_bight_bidders", medium)


def fig_us_leases(r: dict, medium: bool) -> None:
    """Winning bid per acre of every lease sold from 2018 to 2024, and whether it survives."""
    d = pd.DataFrame(r["us_leases"]).sort_values(["date", "lease"]).reset_index(drop=True)
    gone = d["status"].isin(["Cancelled", "Relinquished"])
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 5.0, 3.0))
        y = np.arange(len(d))
        ax.scatter(d.loc[~gone, "per_acre"], y[~gone], s=36 if medium else 14, color=BLUE, zorder=3, label="active")
        ax.scatter(
            d.loc[gone, "per_acre"],
            y[gone],
            s=40 if medium else 16,
            facecolor="white",
            edgecolor=ORANGE,
            lw=1.5,
            zorder=3,
            label="cancelled or relinquished",
        )
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels(
            [
                f"{s} ({t[:4]})  {lz.replace('OCS-', '')}"
                for s, t, lz in zip(d["sale"], d["date"], d["lease"], strict=True)
            ]
        )
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.tick_params(axis="y", labelsize=6.8 if medium else 5)
        ax.invert_yaxis()
        for _sale, g in d.groupby("sale", sort=False):
            i = g.index.max()
            ax.axhline(i + 0.5, color=GRID, lw=0.6)
        ax.set_xlabel("winning bid per acre ($, log scale)")
        ax.legend(loc="lower right", fontsize=8 if medium else 6.5)
        grid(ax, "x")
        if medium:
            frame(
                fig,
                "US offshore wind leases: the 2022 vintage paid most and lost most",
                "All 23 leases sold in seven BOEM sales, December 2018 to October 2024, in sale order;"
                "\nstatus as BOEM's lease table gives it.",
                CREDIT_US,
            )
        else:
            fig.tight_layout()
        save(fig, "fig6_us_leases", medium)


def fig_ny_vintage(r: dict, medium: bool) -> None:
    """Share of NYSERDA's land-based renewable contracts cancelled, by solicitation."""
    v = r["ny_vintage"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 4.4, 2.7))
        share = 100 * np.array(v["cancelled"]) / np.array(v["n"])
        ax.bar(v["year"], share, color=[ORANGE if y <= 2022 else BLUE for y in v["year"]], edgecolor="white", width=0.7)
        for y, s, n, c in zip(v["year"], share, v["n"], v["cancelled"], strict=True):
            ax.text(y, s + 2, f"{c} of {n}", ha="center", fontsize=7.5 if medium else 6, color=INK2)
        ax.set_xticks(v["year"])
        ax.set_xticklabels([f"RESRFP\n{str(y)[2:]}-1" for y in v["year"]], fontsize=7.5 if medium else 5.5)
        ax.set_ylabel("contracts cancelled (%)")
        ax.set_ylim(0, 112)
        grid(ax)
        if medium:
            frame(
                fig,
                "New York: what decided cancellation was the year of the bid",
                "Land-based renewable (Tier 1) contracts NYSERDA awarded in each competitive solicitation,"
                "\nand how many are cancelled. Orange: bid before the 2022 cost and interest-rate shock had passed.",
                CREDIT_NY,
            )
        else:
            fig.tight_layout()
        save(fig, "fig7_ny_vintage", medium)


def fig_ny_pairs(r: dict, medium: bool) -> None:
    """The same project's strike price in its first and second winning bid."""
    p = pd.DataFrame(r["ny_pairs"]).sort_values("ratio").reset_index(drop=True)
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=size(medium, 4.2, 2.6))
        y = np.arange(len(p))
        for i, x in p.iterrows():
            ax.plot([x["p0"], x["p1"]], [i, i], color=GREY, lw=2.2 if medium else 1.4, zorder=1)
        ax.scatter(p["p0"], y, color=MUTED, s=34 if medium else 12, zorder=2, label="first award (cancelled)")
        again = p["status1"].str.startswith("Cancel")
        ax.scatter(
            p.loc[~again, "p1"], y[~again], color=BLUE, s=38 if medium else 14, zorder=3, label="second award, alive"
        )
        ax.scatter(
            p.loc[again, "p1"],
            y[again],
            facecolor="white",
            edgecolor=ORANGE,
            lw=1.5,
            s=38 if medium else 14,
            zorder=3,
            label="second award, cancelled again",
        )
        for i, x in p.iterrows():
            ax.text(
                x["p1"] + 1.5,
                i,
                f"{x['ratio'] - 1:+.0%}",
                va="center",
                fontsize=7.5 if medium else 6,
                color=INK2,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(p["project"], fontsize=7.5 if medium else 5.5)
        ax.set_xlabel("index REC strike price ($/MWh)")
        ax.set_xlim(35, 120)
        ax.legend(loc="lower left", fontsize=7.5 if medium else 6)
        grid(ax, "x")
        if medium:
            frame(
                fig,
                "The same projects, bid again: 20% to 88% dearer",
                "Projects whose first NYSERDA contract was cancelled and that won again in a later solicitation,"
                "\nwith both strike prices published. Five of the seven were cancelled a second time.",
                CREDIT_NY,
            )
        else:
            fig.tight_layout()
        save(fig, "fig8_ny_pairs", medium)


def main() -> None:
    r = json.loads((RES / "results.json").read_text())
    for medium in (True, False):
        fig_selection(r, medium)
        fig_de_rounds(r, medium)
        fig_de_gap(r, medium)
        fig_de_realisation(r, medium)
        fig_bight(r, medium)
        fig_us_leases(r, medium)
        fig_ny_vintage(r, medium)
        fig_ny_pairs(r, medium)


if __name__ == "__main__":
    main()
