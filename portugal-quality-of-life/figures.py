"""Draw the five publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Categorical colours in a fixed order (blue, orange, aqua, yellow, magenta), validated for colour-vision deficiency
on adjacent pairs; Portugal is always the first slot, and every coloured mark carries a direct label or a legend entry.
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
NAMES = {
    "BE": "Belgium", "BG": "Bulgaria", "CZ": "Czechia", "DK": "Denmark", "DE": "Germany", "EE": "Estonia",
    "IE": "Ireland", "EL": "Greece", "ES": "Spain", "FR": "France", "HR": "Croatia", "IT": "Italy", "CY": "Cyprus",
    "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "HU": "Hungary", "MT": "Malta", "NL": "Netherlands",
    "AT": "Austria", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SI": "Slovenia", "SK": "Slovakia",
    "FI": "Finland", "SE": "Sweden", "NO": "Norway", "CH": "Switzerland", "IS": "Iceland", "EU27_2020": "EU 27",
}  # fmt: skip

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
SOURCE = "Source: Eurostat (prc_ppp_ind, ilc_di03, demo_mlexpec, hlth_hlye, crim_off_cat, ilc_mddw03, nrg_chdd_a, sdg_11_52, ilc_pw01, ilc_pw03, demo_gind, tour_occ_ninat, nrg_ind_ren), retrieved 1 Dec 2026."


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def table_by_geo(res: dict) -> dict:
    return {row["geo"]: row for row in res["table"]}


GROUPS = [
    ("Money", ["gdp_pc", "aic_pc", "median_income"]),
    ("Prices", ["pli", "pli_restaurants", "pli_housing"]),
    ("Health", ["life_exp", "healthy_years"]),
    ("Safety", ["homicide", "crime_area"]),
    ("Climate and air", ["degree_days", "pm25_deaths", "renewable_electricity"]),
    ("How people feel", ["life_sat", "trust"]),
    ("Who chooses it", ["net_migration", "foreign_nights_pc"]),
]
SHORT = {
    "gdp_pc": "GDP per head",
    "aic_pc": "Consumption per head",
    "median_income": "Median disposable income",
    "pli": "Prices, all household spending (low = good)",
    "pli_restaurants": "Prices, restaurants and hotels (low = good)",
    "pli_housing": "Prices, housing and energy (low = good)",
    "life_exp": "Life expectancy",
    "healthy_years": "Healthy life years",
    "homicide": "Homicides per head (low = good)",
    "crime_area": "Crime or vandalism nearby (low = good)",
    "degree_days": "Heating plus cooling need (low = good)",
    "pm25_deaths": "Deaths from fine particles (low = good)",
    "renewable_electricity": "Renewable share of electricity",
    "life_sat": "Life satisfaction",
    "trust": "Trust in others",
    "net_migration": "Net migration rate",
    "foreign_nights_pc": "Foreign tourist nights per resident",
}


def fig1(res: dict) -> None:
    """Portugal's rank on seventeen indicators, grouped."""
    ranks = res["ranks"]
    rows, ylabels, group_rows = [], [], []
    y = 0
    for g, cols in GROUPS:
        group_rows.append((g, y))
        for c in cols:
            rows.append((y, ranks[c][0], ranks[c][1]))
            ylabels.append(SHORT[c])
            y += 1
        y += 0.6
    fig, ax = plt.subplots(figsize=(10, 8.2))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.86, bottom=0.10)
    ax.axvspan(0.5, 10.5, color=SLOTS[0], alpha=0.07, lw=0)
    ax.text(5.5, -1.3, "top third", ha="center", va="center", fontsize=9, color=MUTED)
    for yy, r, n in rows:
        ax.plot([1, n], [yy, yy], color=GRID, lw=1.2, zorder=1, solid_capstyle="round")
        ax.scatter([r], [yy], s=90, color=SLOTS[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(r + (0.9 if r < 27 else -0.9), yy, f"{r}", va="center", ha="left" if r < 27 else "right", fontsize=9.5, color=TEXT)
    ax.set_yticks([yy for yy, _, _ in rows], ylabels)
    for g, yy in group_rows:
        ax.text(
            -0.02, yy - 0.75, g.upper(), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=MUTED, fontweight="bold"
        )
    ax.set_ylim(y - 0.4, -1.9)
    ax.set_xlim(0.5, 30.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Portugal's rank among 30 European countries (1 = best; some measures cover 28 or 29)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    title(
        fig,
        "Twenty-first on GDP per head, second on climate and on people moving in",
        "Portugal's rank on seventeen Eurostat measures among the EU 27, Norway, Switzerland and Iceland, latest year",
    )
    source(fig, SOURCE, gap=0.72)
    fig.savefig(OUT / "fig1_where_portugal_ranks.png")
    plt.close(fig)


def fig2(res: dict) -> None:
    """Life satisfaction, 2013 and 2025, slope chart with Portugal and the EU highlighted."""
    rows = res["life_sat"]
    tb = table_by_geo(res)
    fig, ax = plt.subplots(figsize=(8, 7.2))
    fig.subplots_adjust(left=0.10, right=0.80, top=0.86, bottom=0.10)
    for r in rows:
        if r["geo"] == "PT":
            continue
        ax.plot([0, 1], [r["life_sat_2013"], r["life_sat"]], color=FAINT, lw=1.2, zorder=1)
    eu = tb["EU27_2020"]
    ax.plot([0, 1], [eu["life_sat_2013"], eu["life_sat"]], color=SLOTS[1], lw=2.5, zorder=3, ls=(0, (4, 2)))
    pt = tb["PT"]
    ax.plot([0, 1], [pt["life_sat_2013"], pt["life_sat"]], color=SLOTS[0], lw=3, zorder=4)
    ax.scatter([0, 1], [pt["life_sat_2013"], pt["life_sat"]], s=60, color=SLOTS[0], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.text(1.03, pt["life_sat"] + 0.02, f"Portugal {pt['life_sat']:.1f}", va="bottom", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.text(-0.03, pt["life_sat_2013"], f"Portugal {pt['life_sat_2013']:.1f}", va="center", ha="right", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.text(1.03, eu["life_sat"] - 0.02, f"EU 27 {eu['life_sat']:.1f}", va="top", fontsize=10, color=TEXT)
    ax.text(-0.03, eu["life_sat_2013"] + 0.05, f"EU 27 {eu['life_sat_2013']:.1f}", va="bottom", ha="right", fontsize=10, color=TEXT)
    for g in ["BG", "FI", "DK"]:
        r = next(x for x in rows if x["geo"] == g)
        ax.text(1.03, r["life_sat"], f"{NAMES[g]} {r['life_sat']:.1f}", va="center", fontsize=9, color=MUTED)
    ax.set_xlim(-0.35, 1.35)
    ax.set_xticks([0, 1], ["2013", "2025"])
    ax.set_ylabel("Average life satisfaction, 0 to 10, people aged 16 and over")
    ax.grid(axis="x", visible=False)
    title(
        fig,
        "From near the bottom to above the EU average",
        "Life satisfaction in 29 European countries, 2013 and 2025 (Switzerland 2024); grey lines are the other countries",
    )
    source(fig, "Source: Eurostat, EU-SILC well-being module (ilc_pw01), retrieved 1 Dec 2026.")
    fig.savefig(OUT / "fig2_life_satisfaction.png")
    plt.close(fig)


def fig3(res: dict) -> None:
    """Price level against heating plus cooling degree days."""
    tb = table_by_geo(res)
    pts = [
        (g, r["pli"], r["degree_days"]) for g, r in tb.items() if g != "EU27_2020" and r["degree_days"] is not None and not np.isnan(r["degree_days"])
    ]
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.11)
    eu = tb["EU27_2020"]
    ax.axvline(100, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.axhline(eu["degree_days"], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(101, 5250, "EU 27 price level", fontsize=8.5, color=MUTED, va="top")
    ax.text(188, eu["degree_days"] + 70, "EU 27 heating plus cooling need", fontsize=8.5, color=MUTED, va="bottom", ha="right")
    ax.fill_between([50, 100], 0, eu["degree_days"], color=SLOTS[0], alpha=0.06, lw=0, zorder=0)
    ax.text(52, 300, "cheaper and milder than the EU", fontsize=9, color=MUTED)
    offsets = {
        "PT": (6, -4), "MT": (6, -2), "CY": (6, 4), "EL": (6, 2), "ES": (6, -10), "IT": (6, 6), "BG": (6, 4), "HR": (6, -6),
        "FI": (-6, 0), "CZ": (4, 9), "SK": (6, -7), "DK": (-6, -9), "BE": (-6, 6), "NL": (6, -7), "LU": (6, -7),
    }  # fmt: skip
    for g, x, y in pts:
        is_pt = g == "PT"
        ax.scatter(
            [x],
            [y],
            s=110 if is_pt else 45,
            color=SLOTS[0] if is_pt else FAINT,
            edgecolor=SURFACE,
            linewidth=2 if is_pt else 1,
            zorder=4 if is_pt else 2,
        )
        dx, dy = offsets.get(g, (5, 0))
        ax.annotate(
            NAMES[g],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10 if is_pt else 8.5,
            color=TEXT if is_pt else MUTED,
            fontweight="bold" if is_pt else "normal",
            va="center",
            ha="left" if dx > 0 else "right",
        )
    ax.set_xlim(50, 190)
    ax.set_ylim(0, 5600)
    ax.set_xlabel("Price level of household consumption, EU 27 = 100 (2024)")
    ax.set_ylabel("Heating plus cooling degree days, 2016-2025 average")
    title(
        fig,
        "Few places are both cheaper and milder",
        "Price level against the energy a climate demands for heating and cooling, 29 European countries",
    )
    source(fig, "Source: Eurostat (prc_ppp_ind, nrg_chdd_a), retrieved 1 Dec 2026. Iceland has no degree-day series.")
    fig.savefig(OUT / "fig3_prices_and_climate.png")
    plt.close(fig)


def fig4(res: dict) -> None:
    """Share of weightings won, two frames; and Portugal's share across variants of the incomer frame."""
    fr = res["frames"]
    shares = {k: fr[k]["first_share"] for k in ("resident", "incomer")}
    geos = sorted(
        {g for k in shares for g, v in shares[k].items() if v >= 0.02}, key=lambda g: -(shares["incomer"].get(g, 0) + shares["resident"].get(g, 0))
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 6.6), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.75})
    fig.subplots_adjust(left=0.10, right=0.97, top=0.82, bottom=0.10)
    y = np.arange(len(geos))
    h = 0.38
    for i, (k, lab) in enumerate([("resident", "Living on a local income"), ("incomer", "Bringing an income from elsewhere")]):
        v = [100 * shares[k].get(g, 0) for g in geos]
        ax.barh(y + (i - 0.5) * (h + 0.04), v, height=h, color=SLOTS[i], label=lab, edgecolor=SURFACE, linewidth=1)
        for yy, vv in zip(y, v, strict=True):
            if vv >= 1:
                ax.text(vv + 0.6, yy + (i - 0.5) * (h + 0.04), f"{vv:.0f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [NAMES[g] for g in geos])
    ax.invert_yaxis()
    ax.set_xlabel("Share of all possible weightings in which the country ranks first (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_title("Who comes first, by how you weigh the measures", loc="left", fontsize=10.5, color=TEXT)
    var = res["variants"]
    yv = np.arange(len(var))
    vals = [100 * v["pt_first"] for v in var]
    bx.barh(yv, vals, height=0.6, color=SLOTS[0], edgecolor=SURFACE, linewidth=1)
    for yy, v in zip(yv, var, strict=True):
        bx.text(
            100 * v["pt_first"] + 0.8,
            yy,
            f"{100 * v['pt_first']:.0f}%  (equal weights: {v['equal_rank']}{'st' if v['equal_rank'] == 1 else 'nd' if v['equal_rank'] == 2 else 'rd' if v['equal_rank'] == 3 else 'th'})",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    bx.set_yticks(yv, [v["label"].capitalize() for v in var])
    bx.invert_yaxis()
    bx.set_xlim(0, 75)
    bx.set_xlabel("Share of weightings in which Portugal ranks first (%)")
    bx.grid(axis="y", visible=False)
    bx.set_title("Bringing an income: other choices of measure", loc="left", fontsize=10.5, color=TEXT)
    title(
        fig,
        "With an income from elsewhere, Portugal wins more weightings than any other country",
        "200,000 random weightings of five measures (prices, life expectancy, homicide, climate, fine-particle deaths), 29 countries",
    )
    source(
        fig,
        "Source: Eurostat, retrieved 1 Dec 2026; author's calculation. Local-income frame uses consumption per head and life satisfaction in place of prices.",
    )
    fig.savefig(OUT / "fig4_weightings.png")
    plt.close(fig)


def fig5(res: dict) -> None:
    """Net migration against GDP per head, with the cross-country line."""
    tb = table_by_geo(res)
    fit = res["migration_fit"]
    pts = [(g, r["gdp_pc"], r["net_migration"]) for g, r in tb.items() if g != "EU27_2020"]
    fig, ax = plt.subplots(figsize=(10, 6.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.11)
    xs = np.linspace(60, 250, 100)
    ax.plot(xs, fit["intercept"] + fit["slope"] * np.log(xs), color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.text(175, fit["intercept"] + fit["slope"] * np.log(175) - 1.0, "line across countries", fontsize=8.5, color=MUTED, ha="left", va="top")
    offsets = {"PT": (8, 0), "MT": (8, 0), "LU": (-8, 6), "IE": (-6, 8), "CY": (8, 0), "PL": (6, -6)}
    for g, x, y in pts:
        is_pt = g == "PT"
        ax.scatter(
            [x],
            [y],
            s=110 if is_pt else 45,
            color=SLOTS[0] if is_pt else FAINT,
            edgecolor=SURFACE,
            linewidth=2 if is_pt else 1,
            zorder=4 if is_pt else 2,
        )
        if is_pt or g in ("MT", "LU", "IE", "CY", "CH", "NO", "PL", "BG", "EL", "DE", "ES", "RO"):
            dx, dy = offsets.get(g, (6, 0))
            ax.annotate(
                NAMES[g],
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=10 if is_pt else 8.5,
                color=TEXT if is_pt else MUTED,
                fontweight="bold" if is_pt else "normal",
                va="center",
                ha="left" if dx > 0 else "right",
            )
    ax.set_xscale("log")
    ax.set_xticks([60, 80, 100, 150, 200, 250], ["60", "80", "100", "150", "200", "250"])
    ax.minorticks_off()
    ax.set_xlabel("GDP per head in purchasing power, EU 27 = 100 (2024, log scale)")
    ax.set_ylabel("Net migration per 1,000 residents, 2019-2024 average")
    ax.axhline(0, color=MUTED, lw=0.8)
    title(fig, "People move to Portugal far more than its GDP predicts", "Net migration against GDP per head, 30 European countries")
    source(fig, "Source: Eurostat (demo_gind, prc_ppp_ind), retrieved 1 Dec 2026; line fitted by least squares on log GDP per head.")
    fig.savefig(OUT / "fig5_who_moves_in.png")
    plt.close(fig)


def main() -> None:
    res = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(res)


if __name__ == "__main__":
    main()
