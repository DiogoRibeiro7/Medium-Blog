"""Draw the six publication figures into publication_figures/.

    python figures.py     # after analysis.py; reads the pinned inputs again

Colours: blue and orange for the two things compared in a figure, greys for context, and one blue ramp (light to
dark) for the three wealth groups; every series is also named in text on the chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measures
import panel
import panelreg

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
SRC_AMECO = "European Commission, AMECO (autumn 2026)"
SRC_DWA = "ECB, Distributional Wealth Accounts (to 2026-Q2)"
SRC_OECD = "OECD, financial dashboard and distributional household accounts"
SRC_ICW = "Eurostat, icw_sr_10 (experimental statistics)"

INK = "#1f2933"
SUB = "#52606d"
GREY = "#9aa5b1"
LIGHT = "#cbd2d9"
PALE = "#e4e7eb"
BLUE = "#2f6db3"
ORANGE = "#c76f1c"
RAMP = {"B50": "#a9c4e8", "MID40": "#5b8fd1", "D10": "#1f4e8c"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.dpi": 150,
    }
)


def finish(fig, name: str, title: str, subtitle: str, source: str) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=9.5, color=SUB)
    fig.text(0.01, -0.02, f"Source: {source}; author's calculations. Diogo Ribeiro.", ha="left", va="top", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALE, lw=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, dy=0.0):
    ax.text(x + 0.8, y + dy, text, va="center", fontsize=8.5, color=INK)


def spread(values: list[float], gap: float) -> list[float]:
    """Move label positions apart so that neighbours are at least ``gap`` apart, keeping their order."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (np.array(values)[order] - pos).mean()
    pos = pos + shift
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def fig1():
    w = analysis.wage_share()
    c = analysis.consumption_share()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(top=0.80, wspace=0.30)
    for ax, df, title, _ylab in [(a1, w, "Adjusted wage share, % of GDP at factor cost", "%"), (a2, c, "Private consumption, % of GDP", "%")]:
        grid(ax)
        ax.plot(df.index, df["EA"], color=BLUE, lw=2)
        ax.plot(df.index, df["US"], color=ORANGE, lw=2)
        end_label(ax, 2025, df["EA"].dropna().iloc[-1], f"Euro area {df['EA'].dropna().iloc[-1]:.1f}")
        end_label(ax, 2025, df["US"].dropna().iloc[-1], f"United States {df['US'].dropna().iloc[-1]:.1f}")
        ax.set_xlim(1958, 2040)
        ax.set_xticks(range(1960, 2030, 10))
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    a1.annotate(f"1975: {w.loc[1975, 'EA']:.1f}", (1975, w.loc[1975, "EA"]), xytext=(4, 6), textcoords="offset points", fontsize=8.5, color=INK)
    finish(
        fig,
        "fig1_wages_consumption",
        "Both wage shares fell, but only in the United States did consumption keep rising",
        "Left: compensation of employees, adjusted for the self-employed, as a share of GDP at factor cost. Right: private consumption as a share of GDP.\n"
        "Euro area: the 12 founding members, with West Germany before 1991, spliced in 1991.",
        SRC_AMECO,
    )


def fig2():
    s = panel.wealth_shares("I10")
    x = np.arange(len(s))
    labels = s.index.tolist()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(top=0.82, wspace=0.42)
    grid(a1)
    for col, colour, lab in [("T10", BLUE, "Top 10%"), ("T5", GREY, "Top 5%"), ("B50", ORANGE, "Bottom 50%")]:
        a1.plot(x, s[col], color=colour, lw=2)
        a1.text(x[-1] + 1.5, s[col].iloc[-1], f"{lab} {s[col].iloc[-1]:.1f}", va="center", fontsize=8.5, color=INK)
    ticks = [i for i, p in enumerate(labels) if p.endswith("Q1") and int(p[:4]) % 3 == 0]
    a1.set_xticks(ticks)
    a1.set_xticklabels([labels[i][:4] for i in ticks])
    a1.set_xlim(-2, len(x) + 16)
    a1.set_ylim(0, 65)
    a1.set_ylabel("% of household net wealth")
    a1.set_title("Euro area (21 countries), quarterly", loc="left", fontsize=10.5, color=INK)

    dw = panel.dwa()
    t10 = dw[(dw["instr"] == "NWA") & (dw["unit"] == "PT") & (dw["group"] == "T10")].pivot_table(index="period", columns="area", values="value")
    rows = []
    for a in t10.columns.drop(["I9", "I10", "HU"]):
        ser = t10[a].dropna()
        rows.append((panel.NAMES[a], ser.iloc[0], ser.iloc[-1], ser.index[0][:4]))
    rows.sort(key=lambda r: r[2] - r[1])
    grid(a2, "x")
    for i, (name, v0, v1, y0) in enumerate(rows):
        colour = ORANGE if v1 > v0 else BLUE
        a2.annotate("", xy=(v1, i), xytext=(v0, i), arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
        a2.text(min(v0, v1) - 0.6, i, f"{name} ({y0})", ha="right", va="center", fontsize=8, color=INK)
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    a2.set_xlim(25, 68)
    a2.set_ylim(-1, len(rows))
    a2.set_xlabel("Top 10% share, first available quarter to 2026-Q2 (%)")
    a2.set_title("Top 10% share by country", loc="left", fontsize=10.5, color=INK)
    finish(
        fig,
        "fig2_wealth_shares",
        "Euro area wealth concentrated from 2009 to 2015 and has stayed there",
        "Left: shares of household net wealth held by the top 10%, the top 5% and the bottom 50%, euro area at its 2026 composition.\n"
        "Right: change in the top 10% share in each euro area country since its first published quarter; orange arrows rose, blue arrows fell.",
        SRC_DWA,
    )


def fig3():
    apc = panel.propensity_to_consume()
    qs = ["QU1", "QU2", "QU3", "QU4", "QU5"]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    fig.subplots_adjust(top=0.80)
    grid(ax)
    xs = np.arange(len(qs))
    for k, (y, colour) in enumerate([("2015", GREY), ("2020", BLUE)]):
        vals = apc.loc[("EA", y), qs].to_numpy()
        ax.bar(xs + (k - 0.5) * 0.36, vals, width=0.34, color=colour, label=y)
        for xi, v in zip(xs, vals, strict=True):
            ax.text(xi + (k - 0.5) * 0.36, v + 2, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(100, color=INK, lw=0.9, ls="--")
    ax.text(4.45, 101.5, "spends all its income", ha="right", fontsize=8.5, color=SUB)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Lowest fifth", "Second", "Third", "Fourth", "Highest fifth"])
    ax.set_ylabel("Consumption, % of disposable income")
    ax.set_xlabel("Households by disposable income")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 150)
    finish(
        fig,
        "fig3_propensity_by_income",
        "The richest fifth of euro area households consumes little more than half of its income",
        "Aggregate propensity to consume by income quintile, euro area, 2015 and 2020: household consumption as a share of disposable income,\n"
        "from Eurostat's joint statistics on income, consumption and wealth (statistics under development).",
        SRC_ICW,
    )


def fig4():
    items = [("NWA", "N", "Net wealth"), ("F2M", "A", "Deposits"), ("F3", "A", "Debt securities"), ("F5", "A", "Equity and fund shares"),
             ("F62", "A", "Pensions and life insurance"), ("NUN", "A", "Housing"), ("NUB", "A", "Business wealth"),
             ("F4B", "L", "Loans for house purchase"), ("F4X", "L", "Other loans")]  # fmt: skip
    q = "2026-Q2"
    rows = [(lab, measures.group_shares(panel.holdings("I10", ins, ent).loc[q].abs())) for ins, ent, lab in items]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(top=0.80)
    for i, (_lab, sh) in enumerate(rows):
        left = 0.0
        for g in ["B50", "MID40", "D10"]:
            ax.barh(i, sh[g], left=left, color=RAMP[g], height=0.62, edgecolor="white", linewidth=1.5)
            if sh[g] >= 6:
                ax.text(left + sh[g] / 2, i, f"{sh[g]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if g != "B50" else INK)
            left += sh[g]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.axhline(6.5, color=INK, lw=0.8)
    ax.text(101, 7.0, "owed", fontsize=8.5, color=SUB, va="center")
    ax.text(101, 3.5, "owned", fontsize=8.5, color=SUB, va="center")
    ax.set_xlim(0, 108)
    ax.set_xlabel("% of the euro area total held (or owed) by each group, 2026-Q2")
    handles = [plt.Rectangle((0, 0), 1, 1, color=RAMP[g]) for g in ["B50", "MID40", "D10"]]
    ax.legend(
        handles, ["Bottom 50% by wealth", "Middle 40%", "Top 10%"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9
    )
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finish(
        fig,
        "fig4_claims_and_loans",
        "The top 10% own most of the claims, the bottom 90% owe most of the loans",
        "Euro area households (21 countries), 2026-Q2: share of each asset and liability held by the bottom 50%, the middle 40% and the top 10% of\n"
        "households ranked by net wealth.",
        SRC_DWA,
    )


def fig5():
    sb = analysis.sector_balances()
    debt = analysis.sector_debt()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), sharey="row")
    fig.subplots_adjust(top=0.86, hspace=0.38, wspace=0.12)
    styles = {"households": (BLUE, "-"), "corporations": (SUB, "-"), "government": (ORANGE, "-"), "rest of world": (GREY, "--")}
    for col, (area, start, title) in enumerate([("EA", 1999, "Euro area (20)"), ("US", 1980, "United States")]):
        ax = axes[0, col]
        p = sb[area]["pct"].loc[start:].dropna(how="all")
        grid(ax)
        ax.axhline(0, color=INK, lw=0.9)
        ends = {}
        for k, (colour, ls) in styles.items():
            ser = p[k].dropna()
            ax.plot(ser.index, ser, color=colour, ls=ls, lw=1.8)
            ends[k] = (ser.index[-1], ser.iloc[-1])
        ys = spread([v[1] for v in ends.values()], 1.3)
        for (k, (x0, _)), yy in zip(ends.items(), ys, strict=True):
            ax.text(x0 + 0.6, yy, k.capitalize(), va="center", fontsize=8, color=INK)
        ax.set_xlim(start - 1, 2034)
        ax.set_title(f"{title}: net lending by sector, % of GDP", loc="left", fontsize=10, color=INK)
        ax = axes[1, col]
        t = debt[area]
        grid(ax)
        keys = ["households", "corporations", "government"]
        for k in keys:
            colour, ls = styles[k]
            ax.plot(t.index, t[k], color=colour, ls=ls, lw=1.8)
        ys = spread([t[k].iloc[-1] for k in keys], 9)
        for k, yy in zip(keys, ys, strict=True):
            ax.text(t.index[-1] + 0.6, yy, k.capitalize(), va="center", fontsize=8, color=INK)
        ax.set_xlim(1994, 2032)
        ax.set_ylim(0, 180)
        ax.set_title(
            f"{'Euro area (17 OECD members)' if area == 'EA' else 'United States'}: debt by sector, % of GDP", loc="left", fontsize=10, color=INK
        )
    axes[0, 0].set_ylabel("Lending (+) or borrowing (-)")
    axes[1, 0].set_ylabel("Debt")
    finish(
        fig,
        "fig5_sectors",
        "Somebody must borrow what others save: in the euro area, governments and the rest of the world did",
        "Top: net lending (+) or borrowing (-) of households, corporations, government and the rest of the world (the current account with the sign reversed).\n"
        "Bottom: debt of households, non-financial corporations and general government. Euro area debt is the GDP-weighted aggregate of 17 countries.",
        f"{SRC_AMECO}; {SRC_OECD}",
    )


def fig6():
    debt = analysis.sector_debt()
    p = analysis.regression_panel(debt)
    xs = ["d_households", "d_corporations", "d_government"]
    m = panelreg.fit(p, "growth", xs)
    z = panelreg.demean(p, ["growth", *xs], ["country"])
    # partial residual: growth net of the other two debt changes, against household debt change, both within country
    other = z[["d_corporations", "d_government"]].to_numpy() @ m.loc[["d_corporations", "d_government"], "coef"].to_numpy()
    yv = z["growth"] - other
    xv = z["d_households"]
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    fig.subplots_adjust(top=0.80)
    grid(ax, "both")
    us = (p["country"] == "USA").to_numpy()
    ax.scatter(xv[~us], yv[~us], s=18, color=GREY, alpha=0.7, edgecolor="none", label="Euro area country-years")
    ax.scatter(xv[us], yv[us], s=26, color=ORANGE, edgecolor="white", linewidth=0.6, label="United States")
    gx = np.linspace(xv.min(), xv.max(), 50)
    b = m.loc["d_households", "coef"]
    ax.plot(gx, b * gx, color=BLUE, lw=2.2)
    ax.text(gx[-1], b * gx[-1] - 1.2, f"slope {b:.2f}", ha="right", va="top", fontsize=9, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Change in household debt, previous three years, points of GDP (vs the country's average)")
    ax.set_ylabel("Real GDP growth, next three years, %\n(vs the country's average)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    finish(
        fig,
        "fig6_debt_and_growth",
        "Household debt build-ups were followed by slower growth",
        f"Each dot is a country and a starting year, 1998-2022, for 17 euro area countries and the United States, after removing each country's average\n"
        f"and the part explained by corporate and government debt. Line: the fixed-effects regression slope ({len(p)} observations).",
        f"{SRC_OECD}; {SRC_AMECO}",
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
