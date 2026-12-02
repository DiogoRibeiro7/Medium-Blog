"""Draw the seven publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: United States blue, United Kingdom orange, the European average dark grey, each European
country light grey. Every coloured line carries a direct label, so no figure depends on colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import panel  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
US, UK, AQUA = "#257de0", "#f47230", "#00b894"
EU, COUNTRY, TEXT, MUTED, GRID = "#4d4d4d", "#cfcfcf", "#191919", "#666666", "#e6e6e6"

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


def turn_lines(ax, first: int = 1950) -> None:
    """Dashed lines at 1964 (Civil Rights Act), 1979 (Thatcher) and 1981 (Reagan), labelled on either side."""
    for x, lab, ha, dx in ((1964, "1964", "left", 3), (1979, "1979", "right", -3), (1981, "1981", "left", 3)):
        if x < first:
            continue
        ax.axvline(x, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.annotate(
            lab, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, -2), textcoords="offset points", fontsize=8.5, color=MUTED, va="top", ha=ha
        )


def end_label(ax, x, y, text, color, dy=0.0) -> None:
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=TEXT, fontsize=9.5, va="center")
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.2, zorder=5)


def title(fig, main: str, sub: str, extra: float = 0.0) -> None:
    """Title and subtitle a fixed distance (in inches) above the top of the axes; `extra` clears panel titles."""
    h = fig.get_figheight()
    top = fig.subplotpars.top + extra / h
    fig.text(0.0, top + 0.78 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - 0.62 / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def country_panel(ax, res: dict, var: str, ylabel: str, dy=(0, 0, 0)) -> None:
    p = panel.build_panel()
    years = np.array(res["years"])
    w = p[var].unstack("c").reindex(years)
    for c in res["group"]:
        ax.plot(years, w[c], color=COUNTRY, lw=1.0, zorder=2)
    eu = np.array(res["europe"], dtype=float)
    ax.plot(years, eu, color=EU, lw=2.2, zorder=3)
    for c, col in (("USA", US), ("GBR", UK)):
        lv = np.array(res["countries"][c]["level"], dtype=float)
        mask = ~np.isnan(lv)
        ax.plot(years[mask], lv[mask], color=col, lw=2.2, zorder=4)
    for name, y, col, d in (
        ("United States", res["countries"]["USA"]["level"][-1], US, dy[0]),
        ("United Kingdom", res["countries"]["GBR"]["level"][-1], UK, dy[1]),
        ("Europe, average", eu[-1], EU, dy[2]),
    ):
        ax.annotate(name, (years[-1], y), xytext=(8, d), textcoords="offset points", fontsize=9.5, color=TEXT, va="center")
        ax.plot([years[-1]], [y], "o", ms=5, color=col, mec="white", mew=1.2, zorder=6)
    ax.set_ylabel(ylabel)
    ax.set_xlim(years[0] - 1, years[-1] + 1)
    turn_lines(ax, years[0])


def fig1(r: dict) -> None:
    pol = r["political"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    tr = pol["trust_gov"]
    ax.plot(tr["years"], 100 * np.array(tr["values"]), color=US, lw=2.2, marker="o", ms=4.5, mec="white", mew=1)
    ax.set_ylim(0, 100)
    ax.set_ylabel("per cent of adults")
    ax.set_title("Trusts the government in Washington\n'most of the time' or 'just about always'", fontsize=10.5, loc="left", color=TEXT)
    turn_lines(ax)
    for y in (1964, 1980, 1984, 2012):
        i = tr["years"].index(y)
        v = 100 * tr["values"][i]
        ax.annotate(f"{v:.0f}%", (y, v), xytext=(0, 9 if y != 1980 else -14), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax = axes[1]
    series = [
        ("dem_black", "Black Americans:\nDemocratic identification", US, 0),
        ("vote_white_south", "White Southerners:\nDemocratic presidential vote", AQUA, -16),
        ("dem_white_south", "White Southerners:\nDemocratic identification", UK, 14),
    ]
    s_all = pol["series"]
    for key, lab, col, dy in series:
        if key in pol:
            yrs, vals = pol[key]["years"], pol[key]["values"]
        else:
            d = s_all[key]
            yrs = [int(y) for y in d]
            vals = list(d.values())
        v = 100 * np.array(vals)
        ax.plot(yrs, v, color=col, lw=2.0, marker="o", ms=4, mec="white", mew=1)
        ax.annotate(lab, (yrs[-1], v[-1]), xytext=(8, dy), textcoords="offset points", fontsize=8.8, color=TEXT, va="center")
    ax.set_ylim(0, 100)
    ax.set_xlim(1950, 2018)
    ax.set_ylabel("per cent")
    ax.set_title("Party and vote, by group", fontsize=10.5, loc="left", color=TEXT)
    turn_lines(ax)
    title(
        fig,
        "Figure 1. What moved in American politics after 1964",
        "American National Election Studies, cumulative file 1948-2016, weighted",
        extra=0.45,
    )
    source(
        fig,
        "Source: ANES time-series cumulative file (via the anesr package). 'South' is the ANES political South. Dashed lines: 1964 Civil Rights Act; 1979 Thatcher; 1981 Reagan.",
    )
    fig.savefig(OUT / "fig1_trust_and_realignment.png")
    plt.close(fig)


def fig_country(r: dict, var: str, fname: str, ttl: str, sub: str, ylabel: str, src: str, dy=(0, 0, 0)) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    country_panel(ax, r["economic"][var], var, ylabel, dy)
    title(fig, ttl, sub)
    source(fig, src)
    fig.savefig(OUT / fname)
    plt.close(fig)


def fig4(r: dict) -> None:
    res = r["economic"]["life"]
    years = np.array(res["years"])
    us = res["countries"]["USA"]
    gap = np.array(us["gap"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(years, gap, color=US, lw=2.2, label="United States minus European average")
    # the two-kink fit
    k = us["gap_kinks"]["kinks2"]
    x = np.column_stack([np.ones_like(years), years, np.clip(years - k[0], 0, None), np.clip(years - k[1], 0, None)]).astype(float)
    beta, *_ = np.linalg.lstsq(x, gap, rcond=None)
    ax.plot(years, x @ beta, color=TEXT, lw=1.2, ls=(0, (5, 3)))
    ax.annotate(
        f"fitted kinks: {k[0]}, {k[1]}",
        (k[1], (x @ beta)[list(years).index(k[1])]),
        xytext=(8, 14),
        textcoords="offset points",
        fontsize=9,
        color=TEXT,
    )
    uk = np.array(res["countries"]["GBR"]["level"], dtype=float) - np.array(res["europe"], dtype=float)
    m = ~np.isnan(uk)
    ax.plot(years, uk, color=UK, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.8)
    ax.annotate(
        "United Kingdom\n(OECD years only)", (years[m][-1], uk[m][-1]), xytext=(8, 6), textcoords="offset points", fontsize=9, color=TEXT, va="center"
    )
    ax.annotate("United States", (years[-1], gap[-1]), xytext=(8, -4), textcoords="offset points", fontsize=9, color=TEXT, va="center")
    ax.set_xlim(1959, 2026)
    ax.set_ylabel("years of life expectancy at birth,\nminus the European average")
    turn_lines(ax)
    title(
        fig,
        "Figure 4. The American life-expectancy gap closed in the 1970s and opened after 1979",
        "Life expectancy at birth, both sexes, minus the average of eight continental and Nordic countries",
    )
    source(
        fig,
        "Source: OECD Health Statistics (DF_LE). Europe: Austria, Belgium, France, Germany, Netherlands, Norway, Sweden, Switzerland. Dashed: two-kink least-squares fit.",
    )
    fig.savefig(OUT / "fig4_life_expectancy_gap.png")
    plt.close(fig)


def fig5(r: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"wspace": 0.62})
    for ax, var, ylabel, ttl, dy in (
        (axes[0], "wage", "per cent of GDP", "Adjusted wage share", (-1, 10, -10)),
        (axes[1], "unemp", "per cent of the labour force", "Unemployment rate", (-8, 6, 0)),
    ):
        country_panel(ax, r["economic"][var], var, ylabel, dy)
        ax.set_title(ttl, fontsize=10.5, loc="left", color=TEXT)
    title(
        fig,
        "Figure 5. Where the conjecture does not fit: labour's share and jobs",
        "United States, United Kingdom, and continental and Nordic Europe (grey lines; dark grey their average)",
        extra=0.25,
    )
    source(
        fig,
        "Source: European Commission AMECO, autumn 2026 (ALCD0, ZUTN); West Germany to 1990. Europe: AUT BEL DNK FIN FRA DEU ITA NLD NOR SWE (wage share); "
        "AUT BEL DNK FIN FRA DEU ITA NLD SWE CHE (unemployment, from 1971).",
    )
    fig.savefig(OUT / "fig5_wage_share_unemployment.png")
    plt.close(fig)


def fig6(r: dict) -> None:
    groups = []
    pol_names = {
        "dem_black": "Black Democratic identification",
        "vote_white_south": "White Southern Democratic vote",
        "south_gap": "White South minus non-South, Democratic ID",
        "trust_gov": "Trust in government",
    }
    groups.append(("United States, politics", [(lab, r["political"][k]) for k, lab in pol_names.items()]))
    eco_names = {"top1": "Top 1% share", "union": "Union density", "life": "Life expectancy", "wage": "Wage share", "unemp": "Unemployment"}
    for c, cname in (("USA", "United States minus Europe"), ("GBR", "United Kingdom minus Europe")):
        rows = []
        for var, lab in eco_names.items():
            e = r["economic"][var]["countries"][c]
            if e.get("testable"):
                rows.append((lab, e["gap_kinks"]))
        groups.append((cname, rows))
    groups.append(("Europe, own average level", [(lab, r["economic"][var]["europe_kinks"]) for var, lab in eco_names.items()]))
    n_rows = sum(len(g[1]) + 1 for g in groups)
    fig, ax = plt.subplots(figsize=(10, 0.36 * n_rows + 0.6))
    years = np.arange(1952, 2017)
    ax.axvspan(1964, 1970, color=AQUA, alpha=0.14, lw=0)
    ax.axvspan(1977, 1985, color=US, alpha=0.11, lw=0)
    y = 0
    ticks, labels = [], []
    for gname, rows in groups:
        ax.annotate(gname, (1952, y + 0.2), fontsize=9.5, fontweight="bold", color=TEXT, va="center")
        y += 1
        for lab, k in rows:
            d = np.array(k["boot_kinks2"]).ravel()
            counts = np.array([(d == yy).sum() for yy in years]) / len(k["boot_kinks2"])
            scale = 0.75 / max(counts.max(), 1e-9)
            ax.bar(years, -counts * scale, bottom=y + 0.38, width=0.85, color="#6b8fc2", lw=0)
            for kk in k["kinks2"]:
                ax.plot([kk, kk], [y + 0.42, y - 0.42], color=TEXT, lw=1.6)
            ticks.append(y)
            labels.append(lab)
            y += 1
    ax.text(1967, -1.0, "1964-1970", ha="center", fontsize=9, color=TEXT)
    ax.text(1981, -1.0, "1977-1985", ha="center", fontsize=9, color=TEXT)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(y - 0.4, -1.5)
    ax.set_xlim(1951, 2017)
    ax.grid(axis="y", visible=False)
    title(
        fig,
        "Figure 6. Where the turns are: kink dates of a two-kink trend, with their bootstrap spread",
        "Bars: how often each year is picked as a kink in 999 bootstrap samples. Black ticks: the estimates on the actual data.",
    )
    source(
        fig,
        "Political series: respondent bootstrap of the ANES. Economic series: sieve bootstrap with AR errors. Gaps are country minus the European average.",
    )
    fig.savefig(OUT / "fig6_kink_dates.png")
    plt.close(fig)


def fig7(r: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.35})
    for ax, var, c, col, ttl, unit in (
        (axes[0], "union", "GBR", UK, "Union density: United Kingdom against a synthetic Europe", "points"),
        (axes[1], "life", "USA", US, "Life expectancy: United States against a synthetic Europe", "years"),
    ):
        res = r["economic"][var]
        years = np.array(res["years"])
        sy = res["countries"][c]["synth"]
        finals = {g: path[-1] for g, path in sy["placebo_paths"].items()}
        extremes = {max(finals, key=finals.get), min(finals, key=finals.get)}
        for g, path in sy["placebo_paths"].items():
            ax.plot(years, path, color=COUNTRY, lw=1.0, zorder=2)
            if g in extremes:
                ax.annotate(panel.NAMES[g], (years[-1], path[-1]), xytext=(3, 0), textcoords="offset points", fontsize=8, color=MUTED, va="center")
        ax.plot(years, sy["gap_path"], color=col, lw=2.4, zorder=4)
        name = "United Kingdom" if c == "GBR" else "United States"
        ax.annotate(name, (years[-1], sy["gap_path"][-1]), xytext=(4, -12), textcoords="offset points", fontsize=9.5, color=TEXT, va="center")
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(sy["turn"], color=MUTED, lw=0.9, ls=(0, (3, 3)))
        ax.set_title(ttl, fontsize=10.5, loc="left", color=TEXT)
        ax.set_ylabel(f"actual minus synthetic, {unit}")
        ax.set_xlim(years[0] - 1, years[-1] + 9)
    title(
        fig,
        "Figure 7. The two clearest divergences, and the placebo test that judges them",
        "Coloured: the treated country. Grey: each European country given the same treatment year and matched with the others.",
        extra=0.25,
    )
    source(fig, "Synthetic Europe fitted on 1960-1978 (United Kingdom) and 1960-1980 (United States). Sources: OECD DF_TUD and DF_LE.")
    fig.savefig(OUT / "fig7_synthetic_placebos.png")
    plt.close(fig)


def main() -> None:
    r = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    fig1(r)
    fig_country(
        r,
        "top1",
        "fig2_top1_share.png",
        "Figure 2. The top 1% share turned in the late 1970s, first and hardest in the United States",
        "Share of pre-tax national income received by the top 1% of adults, per cent",
        "per cent of pre-tax income",
        "Source: World Inequality Database, pre-tax distributional national accounts (Our World in Data mirror). Europe: Denmark, Finland, France, Norway, Sweden.",
        dy=(0, 4, -4),
    )
    fig_country(
        r,
        "union",
        "fig3_union_density.png",
        "Figure 3. Union density: an old American decline and a sudden British one",
        "Trade union members as a share of employees, per cent",
        "per cent of employees",
        "Source: OECD/AIAS ICTWSS via OECD DF_TUD. United States 1981-82 interpolated. Europe: ten continental and Nordic countries.",
        dy=(0, 0, 0),
    )
    fig4(r)
    fig5(r)
    fig6(r)
    fig7(r)


if __name__ == "__main__":
    main()
