"""Draw the seven publication figures from results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: blue for the United States, orange for Germany; aqua, violet, yellow and magenta for the four
parts of the decomposition (real GDP per head, population, prices, exchange rate), near-black for totals.
Every coloured mark carries a direct label or a legend entry. Forecast years are drawn dashed.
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
US, DE = "#257de0", "#f47230"
PARTS = {"real_per_head": "#00b894", "population": "#6a4ce2", "prices": "#f2a600", "exchange_rate": "#ee7fac"}
PART_LABELS = {
    "real_per_head": "Real GDP per head",
    "population": "Population",
    "prices": "GDP deflators",
    "exchange_rate": "Exchange rate",
}
INK, TEXT, MUTED, GRID = "#191919", "#191919", "#666666", "#e6e6e6"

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
AMECO = "European Commission, AMECO (autumn 2026 release, 2026 is a forecast)"


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str, gap: float = 0.62) -> None:
    h = fig.get_figheight()
    fig.text(0.0, fig.subplotpars.bottom - gap / h, text, fontsize=8.5, color=MUTED, ha="left", transform=fig.transFigure)


def spread(values: list[float], min_gap: float) -> list[float]:
    """Label positions: the values themselves, pushed apart so neighbours are at least min_gap apart."""
    order = np.argsort(values)
    pos = np.array(values, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (np.array(values, float)[order] - pos).mean()
    pos = pos + shift
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def split_forecast(ax, years, values, first_forecast: int, **kw) -> None:
    """Solid line to the last outturn year, dashed into the forecast."""
    years = np.asarray(years)
    values = np.asarray(values, float)
    hist = years < first_forecast
    ax.plot(years[hist], values[hist], **kw)
    tail = years >= first_forecast - 1
    kw2 = {k: v for k, v in kw.items() if k != "label"}
    ax.plot(years[tail], values[tail], linestyle=(0, (3, 2)), **kw2)


def fig1(r: dict) -> None:
    d = r["ratios"]
    y = np.array(d["years"])
    ff = d["forecast_from"]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.18})
    fig.subplots_adjust(top=0.86, bottom=0.12)
    split_forecast(ax, y, d["usd"], ff, color=US, lw=2.2)
    split_forecast(ax, y, d["pps"], ff, color=INK, lw=2.0)
    ax.text(y[-1] + 0.6, d["usd"][-1], "At market exchange rates\n(the viral chart)", color=TEXT, va="center", fontsize=9.5)
    ax.text(y[-1] + 0.6, d["pps"][-1], "At purchasing power\nstandards", color=TEXT, va="center", fontsize=9.5)
    ax.set_ylabel("US GDP / German GDP")
    ax.set_ylim(2.5, 6.6)
    for yr in (1991, 2025):
        i = list(y).index(yr)
        ax.annotate(
            f"{d['usd'][i]:.2f}",
            (yr, d["usd"][i]),
            textcoords="offset points",
            xytext=(0, -15 if yr == 1991 else 8),
            ha="center",
            fontsize=9,
            color=TEXT,
        )
        ax.annotate(
            f"{d['pps'][i]:.2f}",
            (yr, d["pps"][i]),
            textcoords="offset points",
            xytext=(0, 8 if yr == 1991 else -15),
            ha="center",
            fontsize=9,
            color=TEXT,
        )
    split_forecast(bx, y, d["usd_per_eur"], ff, color=MUTED, lw=1.8)
    bx.set_ylabel("Dollars per euro")
    bx.text(y[-1] + 0.6, d["usd_per_eur"][-1], "Deutsche Mark in\neuro units to 1998", color=MUTED, va="center", fontsize=9)
    bx.set_xlim(1990, 2026.5)
    title(
        fig,
        "In dollars the ratio swings with the currency, at equal prices it climbs slowly",
        "US GDP divided by German GDP, 1991-2026, dashed lines are forecasts",
    )
    source(fig, f"Source: {AMECO}. Author's calculations.")
    fig.savefig(OUT / "fig1_three_rulers.png")
    plt.close(fig)


def fig2(r: dict) -> None:
    d = r["path"]
    y = np.array(d["years"])
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    fig.subplots_adjust(top=0.84, bottom=0.14, right=0.78)
    ax.axhline(0, color=MUTED, lw=0.8)
    for k, c in PARTS.items():
        vals = 100 * np.array(d[k])
        split_forecast(ax, y, vals, 2026, color=c, lw=2.0)
        ax.text(y[-1] + 0.5, vals[-1], f"{PART_LABELS[k]} {vals[-2]:+.0f}", color=TEXT, va="center", fontsize=9.5)
    tot = 100 * np.array(d["total"])
    split_forecast(ax, y, tot, 2026, color=INK, lw=2.6)
    ax.text(y[-1] + 0.5, tot[-1], f"Total {tot[-2]:+.0f}", color=TEXT, va="center", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Log points since 1991")
    ax.set_xlim(1991, 2026.5)
    title(
        fig,
        "Population, not output per person, is the largest part of the change",
        "Change in log(US GDP / German GDP in dollars) since 1991, split exactly into four parts, labels give 1991-2025",
    )
    source(fig, f"Source: {AMECO}. Author's calculations. 100 log points is a factor of 2.72, so the 2025 total of 61 is a factor of 1.84.")
    fig.savefig(OUT / "fig2_decomposition_path.png")
    plt.close(fig)


def fig3(r: dict) -> None:
    d = r["start_years"]
    x = np.array(d["start"])
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig.subplots_adjust(top=0.84, bottom=0.14, right=0.78)
    ax.axhline(0, color=MUTED, lw=0.8)
    keys = [*PARTS, "total"]
    ends = [100 * d[k][-1] for k in keys]
    where = dict(zip(keys, spread(ends, 5.5), strict=True))
    for k, c in PARTS.items():
        vals = 100 * np.array(d[k])
        ax.plot(x, vals, color=c, lw=2.0)
        ax.text(x[-1] + 0.4, where[k], PART_LABELS[k], color=TEXT, va="center", fontsize=9.5)
    tot = 100 * np.array(d["total"])
    ax.plot(x, tot, color=INK, lw=2.6)
    ax.text(x[-1] + 0.4, where["total"], "Total", color=TEXT, va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Start year (end year 2025)")
    ax.set_ylabel("Log points")
    ax.set_xlim(1991, 2021.5)
    title(
        fig,
        "Pick another start year and the currency tells a different story",
        "Change in log(US GDP / German GDP in dollars) from each start year to 2025, by part",
    )
    source(fig, f"Source: {AMECO}. Author's calculations.", gap=0.70)
    fig.savefig(OUT / "fig3_start_year.png")
    plt.close(fig)


def fig4(r: dict) -> None:
    d = r["household"]
    y = np.array(d["years"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw={"wspace": 0.32})
    fig.subplots_adjust(top=0.80, bottom=0.16)
    for a, key, lab in ((ax, "equity_funds_to_income", "% of disposable income"), (bx, "deposits_share", "% of financial assets")):
        for area, c, name in (("USA", US, "United States"), ("DEU", DE, "Germany")):
            v = np.array([np.nan if z is None else z for z in d[f"{area}_{key}"]], float)
            a.plot(y, v, color=c, lw=2.2)
            last = np.where(np.isfinite(v))[0][-1]
            a.text(y[last] + 0.5, v[last], name, color=TEXT, va="center", fontsize=9.5)
        a.set_ylabel(lab)
        a.set_xlim(1995, 2029)
        a.set_ylim(0, None)
    ax.set_title("Shares and fund units held", fontsize=10.5, loc="left", color=TEXT)
    bx.set_title("Currency and deposits", fontsize=10.5, loc="left", color=TEXT)
    title(
        fig,
        "American households hold about three times their income in shares",
        "Households and non-profits, 1995-2025, excluding pension and life insurance entitlements",
    )
    source(
        fig,
        "Source: OECD, Financial Dashboard (retrieved 4 December 2026). Author's calculations. Germany's equity share steps up in 2016.",
        gap=0.66,
    )
    fig.savefig(OUT / "fig4_household_exposure.png")
    plt.close(fig)


def fig5(r: dict) -> None:
    d = r["added_variable"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharex=True, sharey=True, gridspec_kw={"wspace": 0.10})
    fig.subplots_adjust(top=0.80, bottom=0.18)
    label_years = {
        "USA": {2008: (6, -2), 2009: (-30, 6), 2002: (4, 4), 2020: (4, 4), 2021: (4, 4), 2022: (4, 4), 1999: (4, 4)},
        "DEU": {2001: (4, 4), 2002: (4, 4), 2020: (4, 4), 2022: (4, 4), 2009: (4, 4)},
    }
    for ax, area, c, name in ((axes[0], "USA", US, "United States"), (axes[1], "DEU", DE, "Germany")):
        x = 100 * np.array(d[area]["x"])
        yv = 100 * np.array(d[area]["y"])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.scatter(x, yv, s=36, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        xs = np.linspace(x.min(), x.max(), 2)
        ax.plot(xs, d[area]["slope"] * xs, color=INK, lw=1.6)
        for yr, xi, yi in zip(d[area]["years"], x, yv, strict=True):
            if yr in label_years[area]:
                ax.annotate(str(yr), (xi, yi), textcoords="offset points", xytext=label_years[area][yr], fontsize=8, color=MUTED)
        ax.set_title(f"{name}: slope {d[area]['slope']:.3f}", fontsize=10.5, loc="left", color=TEXT)
        ax.set_xlabel("Real share prices, % (net of controls)")
    axes[0].set_ylabel("Real consumption growth, pp (net of controls)")
    title(
        fig,
        "American spending moves with the stock market, German spending does not",
        "Added-variable plots, 1982-2024, both variables net of real disposable income growth and last year's share prices",
    )
    source(
        fig,
        "Sources: AMECO (autumn 2026), OECD share prices and consumer prices. Germany before 1991 is West Germany. Author's calculations.",
        gap=0.72,
    )
    fig.savefig(OUT / "fig5_consumption_share_prices.png")
    plt.close(fig)


def fig7(r: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    fig.subplots_adjust(top=0.84, bottom=0.14, right=0.76)
    ax.axhline(0, color=MUTED, lw=0.8)
    su, sd, va = r["saving_usa"], r["saving_deu"], r["valuation"]
    ax.plot(su["years"], su["gross"], color=US, lw=2.2)
    ax.plot(sd["years"], sd["gross"], color=DE, lw=2.2)
    ax.plot(va["years"], va["pct_gdp"], color=US, lw=2.0, linestyle=(0, (3, 2)))
    ax.text(su["years"][-1] + 0.5, su["gross"][-1], "US: saving rate\nbelow its 1991 level", color=TEXT, va="center", fontsize=9.5)
    ax.text(sd["years"][-1] + 0.5, sd["gross"][-1], "Germany: saving rate\nbelow its 1991 level", color=TEXT, va="center", fontsize=9.5)
    ax.text(va["years"][-1] + 0.5, va["pct_gdp"][-1] + 0.4, "US: CAPE above its\n1991 level (model)", color=TEXT, va="center", fontsize=9.5)
    ax.set_ylabel("Extra household spending, % of GDP")
    ax.set_xlim(1991, 2025)
    title(
        fig,
        "Two measures of asset-financed spending land in the same range",
        "Consumption above what 1991 saving behaviour or 1991 valuations would give, % of GDP",
    )
    source(
        fig, "Sources: AMECO (autumn 2026), Shiller via Datahub. Static accounting, with no feedback from spending to income. Author's calculations."
    )
    fig.savefig(OUT / "fig7_level_counterfactuals.png")
    plt.close(fig)


def fig6(r: dict) -> None:
    d = r["contribution"]
    years = np.array(d["years"])
    us_c = 100 * np.array(d["USA"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.bar(years, us_c, width=0.72, color=[US if v >= 0 else "#9cc3f0" for v in us_c], edgecolor="white", linewidth=1.0)
    for yr in (1997, 2002, 2009, 2021):
        i = list(years).index(yr)
        ax.annotate(
            f"{us_c[i]:+.1f}",
            (yr, us_c[i]),
            textcoords="offset points",
            xytext=(0, 4 if us_c[i] >= 0 else -12),
            ha="center",
            fontsize=8.5,
            color=TEXT,
        )
    ax.set_ylabel("Percentage points of US GDP growth")
    ax.set_xlim(1991, 2025)
    title(
        fig,
        "The market's share of American growth came in bursts",
        "Consumption growth associated with real share prices, times consumption's share of GDP, 1992-2024 (upper bound)",
    )
    source(
        fig,
        "Sources: AMECO (autumn 2026), OECD share prices and consumer prices. Coefficients from the 1982-2024 US regression. Author's calculations.",
    )
    fig.savefig(OUT / "fig6_share_price_term.png")
    plt.close(fig)


def main() -> None:
    r = json.loads((HERE / "results" / "results.json").read_text())
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f(r)


if __name__ == "__main__":
    main()
