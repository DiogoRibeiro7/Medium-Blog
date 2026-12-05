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
DE_COL, TX_COL = BLUE, ORANGE
CREDIT = (
    "Data: Energy-Charts, Fraunhofer ISE (prices: Bundesnetzagentur | SMARD.de); ERCOT public reports; ERA5"
    " (Copernicus) via Open-Meteo. Hours from 1 Jan 2015 to 30 Sep 2025.\n"
    "Code: Medium-Blog/merit-order-effect. Figure: Diogo Ribeiro."
)
NAMES = {"de": "Germany", "tx": "ERCOT (Texas)"}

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


def fig_first_stage(r: dict, medium: bool) -> None:
    fs = r["first_stage"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.3), sharey=True)
        for ax, m in zip(axes, ("de", "tx"), strict=True):
            col = DE_COL if m == "de" else TX_COL
            for y, c, ls in (("2016", GREY, "--"), ("2024", col, "-")):
                ax.plot(fs[m][y]["idx"], fs[m][y]["wind"], ls, color=c, marker="o", ms=3 if medium else 2, label=y)
            ax.set_title(NAMES[m], loc="left", fontsize=10 if medium else 7.5, color=INK)
            ax.set_xlabel("Weather wind index")
            grid(ax, "both")
            ax.legend(loc="upper left", fontsize=8.5 if medium else 6)
        axes[0].set_ylabel("Wind output (GW, mean of the bin)")
        if medium:
            frame(
                fig,
                "Weather moves wind output a lot, and by more each year",
                "Hours of 2016 and 2024 in twenty equal bins of the weather index: a generic power curve applied"
                " to ERA5 wind at 100 m, averaged\nover the wind cells. The same weather moves more output once more"
                " turbines stand in it, so the instrument is interacted with the year.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig1_first_stage", medium)


def fig_shortfall(r: dict, medium: bool) -> None:
    sf = r["shortfall"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.4), sharey=True)
        for ax, m in zip(axes, ("de", "tx"), strict=True):
            rows = [x for x in sf[m] if x["hours"] >= 100]
            labels = [
                x["band"].replace("[-inf, ", "< ").replace("[", "").replace(")", "").replace(", inf", "+") for x in rows
            ]
            labels = [lb.replace(".0", "").replace(", ", " to ") for lb in labels]
            vals = [x["resid"] for x in rows]
            cols = [ORANGE if v < -1 else (DE_COL if m == "de" else GREY) for v in vals]
            ax.bar(range(len(vals)), vals, color=cols, width=0.7)
            for i, x in enumerate(rows):
                y = x["resid"]
                ax.text(
                    i,
                    y + (0.15 if y >= 0 else -0.15),
                    f"{x['hours']:,}",
                    ha="center",
                    va="bottom" if y >= 0 else "top",
                    fontsize=7 if medium else 5,
                    color=INK2,
                )
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_ylim(-4.2, 0.9)
            ax.set_xticks(range(len(vals)), labels, rotation=35, ha="right")
            ax.set_title(NAMES[m], loc="left", fontsize=10 if medium else 7.5, color=INK)
            ax.set_xlabel("Day-ahead price band (per MWh)")
            grid(ax)
        axes[0].set_ylabel("Shortfall against the weather (GW)")
        if medium:
            frame(
                fig,
                "When the German price is negative, wind output falls short of what the weather allows",
                "Mean gap between realised wind output and the mean output of hours of the same year with the same"
                " weather, by price. Numbers on the bars\nare hours (bands with fewer than 100 hours are left out)."
                " The German gap at negative prices is consistent with curtailment, the price acting on output.",
                bottom_in=1.35,
            )
        else:
            fig.tight_layout()
        save(fig, "fig2_shortfall", medium)


def fig_ols_iv(r: dict, medium: bool) -> None:
    by = r["by_year"]
    fc = {x["year"]: x for x in r["forecast"]["by_year"]}
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(7.6, 6.0) if medium else (3.4, 3.0))
        lim = (-9.0, 0.0)
        ax.plot(lim, lim, color=GREY, lw=1, ls="--", zorder=1)
        for m in ("de", "tx"):
            col = DE_COL if m == "de" else TX_COL
            o = np.array([x["ols_wind"][0] for x in by[m]])
            v = np.array([x["iv_wind"][0] for x in by[m]])
            se = np.array([x["iv_wind"][1] for x in by[m]])
            ax.errorbar(o, v, yerr=1.96 * se, fmt="o", color=col, ms=5 if medium else 3, lw=0.8, label=NAMES[m])
            for x, a, b in zip(by[m], o, v, strict=True):
                if (m, x["year"]) in {("de", 2015), ("de", 2022), ("tx", 2015), ("tx", 2023)}:
                    ax.annotate(
                        str(x["year"]),
                        (a, b),
                        textcoords="offset points",
                        xytext=(6, -10 if m == "tx" else 4),
                        fontsize=7.5 if medium else 5.5,
                        color=col,
                    )
        f_o = np.array([fc[y]["ols_fc"][0] for y in sorted(fc)])
        de_iv = np.array([x["iv_wind"][0] for x in by["de"]])
        ax.plot(f_o, de_iv, "x", color=INK2, ms=5 if medium else 3, label="Germany, OLS on the day-ahead forecast")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xlabel("OLS: price change per GW of wind (per MWh)")
        ax.set_ylabel("2SLS with weather: price change per GW of wind (per MWh)")
        ax.text(-5.6, -5.2, "OLS = 2SLS", fontsize=8 if medium else 6, color=MUTED, rotation=45)
        grid(ax, "both")
        ax.legend(loc="lower right", fontsize=8.5 if medium else 6)
        if medium:
            frame(
                fig,
                "Instrumenting changes the wind effect by a few percent",
                "Each point is one market and year, 2015 to 2025: OLS against 2SLS with weather as the instrument,"
                " with 95% intervals\nfor 2SLS. Crosses: German OLS on the operators' day-ahead forecast instead of"
                " realised output. Euros for Germany, dollars for ERCOT.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig3_ols_iv", medium)


def fig_scale(r: dict, medium: bool) -> None:
    by = r["by_year"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6) if medium else (4.6, 2.3))
        for m in ("de", "tx"):
            col = DE_COL if m == "de" else TX_COL
            yr = np.array([x["year"] for x in by[m]]) + (-0.12 if m == "de" else 0.12)
            b = np.array([x["iv_wind"][0] for x in by[m]])
            se = np.array([x["iv_wind"][1] for x in by[m]])
            p = np.array([x["mean_price"] for x in by[m]])
            kw = {"fmt": "o-", "color": col, "ms": 4 if medium else 2.5, "lw": 1, "capsize": 0}
            axes[0].errorbar(yr, -b, yerr=1.96 * se, label=NAMES[m], **kw)
            axes[1].errorbar(yr, -100 * b / p, yerr=196 * se / p, label=NAMES[m], **kw)
        axes[0].set_ylabel("EUR or USD per MWh, per GW")
        axes[1].set_ylabel("% of the year's mean price, per GW")
        for ax in axes:
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(2015, 2026, 2))
            grid(ax)
        axes[0].legend(loc="upper left", fontsize=8.5 if medium else 6)
        axes[0].annotate(
            "2022: gas crisis",
            (2021.88, 7.08),
            xytext=(2016.5, 6.6),
            fontsize=8 if medium else 6,
            color=INK2,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8},
        )
        if medium:
            frame(
                fig,
                "In euros the German effect swings with fuel prices, in percent it barely moves",
                "2SLS effect of one more GW of wind on the day-ahead price, estimated year by year, with 95%"
                " intervals. Left: in currency per MWh.\nRight: as a share of that year's mean price. ERCOT's"
                " February 2021 emergency (10 to 20 February) is set aside.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig4_scale", medium)


def fig_load(r: dict, medium: bool) -> None:
    lb = r["load_bands"]
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, ax = plt.subplots(figsize=(9.5, 4.8) if medium else (4.6, 2.5))
        for m in ("de", "tx"):
            col = DE_COL if m == "de" else TX_COL
            x = np.arange(5) + (-0.1 if m == "de" else 0.1)
            b = np.array([row["iv"][0] for row in lb[m]])
            se = np.array([row["iv"][1] for row in lb[m]])
            ax.errorbar(x, -b, yerr=1.96 * se, fmt="o-", color=col, ms=5 if medium else 3, lw=1, label=NAMES[m])
        ax.set_xticks(range(5), ["lowest fifth", "second", "middle", "fourth", "highest fifth"])
        ax.set_xlabel("Hours ranked by load within each year, 2023 to 2025")
        ax.set_ylabel("Price drop per GW of wind (per MWh)")
        ax.set_ylim(bottom=0)
        grid(ax)
        ax.legend(loc="upper left", fontsize=8.5 if medium else 6)
        if medium:
            frame(
                fig,
                "In Texas the wind effect lives in the highest-load hours, in Germany it is flat",
                "2SLS effect of one more GW of wind on the day-ahead price, estimated separately in each fifth of the"
                " hours ranked by load within\neach year, 2023 to January-September 2025, with 95% intervals. Euros"
                " for Germany, dollars for ERCOT (hub average).",
            )
        else:
            fig.tight_layout()
        save(fig, "fig5_load", medium)


def fig_checks(r: dict, medium: bool) -> None:
    p, c, sites = r["pooled"], r["checks"], r["sites"]
    labels_de = {
        "de_sh": "only Nordfriesland",
        "de_ni": "only Emsland",
        "de_bb": "only Uckermark",
        "de_st": "only Magdeburger Boerde",
        "de_nw": "only Paderborn",
        "de_ns": "only German Bight (offshore)",
    }
    labels_tx = {
        "tx_wc": "only Nolan-Taylor",
        "tx_pb": "only Permian Basin",
        "tx_ph": "only Panhandle",
        "tx_nc": "only Baylor-Throckmorton",
        "tx_cs": "only Kenedy-Willacy coast",
    }
    rows = {
        "de": [("baseline: all cells, load controls", p["de"]["iv"][0], True)]
        + [("temperature instead of load", p["de"]["iv_temp"][0], False)]
        + [("Danish and Dutch wind held fixed", c["de_neighbour"], False)]
        + [("day-ahead forecast instrumented", r["forecast"]["iv"], False)]
        + [(labels_de[x["site"]], x["iv"], False) for x in sites["de"]],
        "tx": [("baseline: all cells, load controls", p["tx"]["iv"][0], True)]
        + [("temperature instead of load", p["tx"]["iv_temp"][0], False)]
        + [("West hub price", c["tx_price_west"], False)]
        + [("Houston hub price", c["tx_price_houston"], False)]
        + [("February 2021 emergency kept", c["tx_with_uri"], False)]
        + [(labels_tx[x["site"]], x["iv"], False) for x in sites["tx"]],
    }
    with plt.rc_context(MEDIUM if medium else PRINT):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.4) if medium else (4.6, 3.0), sharex=True)
        for ax, m in zip(axes, ("de", "tx"), strict=True):
            col = DE_COL if m == "de" else TX_COL
            rr = rows[m]
            y = np.arange(len(rr))[::-1]
            base = rr[0][1][0]
            ax.axvline(-base, color=col, lw=0.8, ls=":")
            for yi, (_, (b, se), is_base) in zip(y, rr, strict=True):
                ax.errorbar(
                    -b,
                    yi,
                    xerr=1.96 * se,
                    fmt="o" if is_base else "s",
                    color=col if is_base else INK2,
                    ms=5 if medium else 3,
                    lw=0.9,
                )
            ax.set_yticks(y, [lab for lab, _, _ in rr], fontsize=8 if medium else 5.5)
            ax.set_title(NAMES[m], loc="left", fontsize=10 if medium else 7.5, color=INK)
            ax.set_xlabel("Price drop per GW of wind (per MWh)")
            ax.set_xlim(0, 7)
            grid(ax, "x")
        if medium:
            frame(
                fig,
                "Different instruments and controls tell the same story",
                "Pooled 2SLS effect of one more GW of wind over 2015 to September 2025 (instruments and controls"
                " interacted with year), with 95% intervals,\nunder the baseline and under alternative instruments,"
                " controls and samples. Each 'only' row uses one ERA5 grid cell as the wind instrument.",
            )
        else:
            fig.tight_layout()
        save(fig, "fig6_checks", medium)


def main() -> None:
    r = json.loads((RES / "results.json").read_text())
    for medium in (True, False):
        fig_first_stage(r, medium)
        fig_shortfall(r, medium)
        fig_ols_iv(r, medium)
        fig_scale(r, medium)
        fig_load(r, medium)
        fig_checks(r, medium)


if __name__ == "__main__":
    main()
