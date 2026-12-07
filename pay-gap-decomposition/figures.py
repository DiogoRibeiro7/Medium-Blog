"""Publication figures, drawn from results/ (run pay_gap_numbers.py first).

python figures.py   # publication_figures/fig1 ... fig6
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import decompose as dc  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "publication_figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TERM_COLOR = dict(zip(dc.TERMS, SERIES, strict=False))
SOURCE = "Source: European Commission AMECO (autumn 2026), OECD earnings database, Penn World Table 10.01, World Bank WDI. Author's calculations."

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def footer(fig: plt.Figure, text: str = SOURCE) -> None:
    fig.text(0.01, -0.02, text, fontsize=7.5, color=INK2, ha="left", va="top")


def diverging_bars(ax: plt.Axes, df: pd.DataFrame, terms: list[str], labels: dict[str, str], gap_col: str) -> None:
    """Horizontal stacked bars, positive terms to the right and negative to the left, with the gap as a dot."""
    y = np.arange(len(df))
    pos = np.zeros(len(df))
    neg = np.zeros(len(df))
    for t in terms:
        v = 100 * df[t].fillna(0).to_numpy()
        left = np.where(v >= 0, pos, neg + v)
        ax.barh(y, np.abs(v), left=left, height=0.72, color=TERM_COLOR[t], edgecolor="white", linewidth=1.0, label=labels[t])
        pos = np.where(v >= 0, pos + v, pos)
        neg = np.where(v < 0, neg + v, neg)
    ax.scatter(100 * df[gap_col], y, s=34, color=INK, zorder=5, label="Gap (sum of the terms)", edgecolor="white", linewidth=1.2)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.set_xlim(min(neg.min(), 0) - 3, max(pos.max(), 0) + 3)
    ax.set_yticks(y, df.index)
    ax.grid(axis="y", visible=False)


def fig1_us_staircase() -> None:
    p = pd.read_csv(RESULTS / "us_paths.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    series = [
        ("productivity", "Output per worker (GDP prices)", INK, 2.4),
        ("pay_mean_gdp_deflator", "Mean pay, GDP prices", SERIES[0], 2.0),
        ("pay_mean_consumption_deflator", "Mean pay, consumption prices", SERIES[2], 2.0),
        ("pay_mean_cpi", "Mean pay, CPI prices", SERIES[1], 2.0),
        ("pay_median_cpi", "Median pay, CPI prices", "#6a4ce2", 2.0),
    ]
    for col, label, color, lw in series:
        ax.plot(p.index, p[col], color=color, linewidth=lw, label=label)
        nudge = {"pay_mean_gdp_deflator": 5, "pay_mean_consumption_deflator": -5}.get(col, 0)
        ax.annotate(
            f"{p[col].iloc[-1]:.0f}",
            (p.index[-1], p[col].iloc[-1]),
            xytext=(6, nudge),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yscale("log")
    ticks = [90, 100, 120, 140, 160, 180, 200, 220]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1973, 2025)
    ax.set_ylabel("Index, 1973 = 100 (log scale)")
    ax.set_title("United States, 1973–2025: one output line, four pay lines", loc="left", pad=24)
    ax.text(
        0,
        1.01,
        "Each step down adds one term: the labour share, output vs consumer prices, CPI vs deflator, median vs mean",
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va="bottom",
    )
    ax.legend(loc="upper left", fontsize=8.5)
    footer(
        fig, "Source: AMECO autumn 2026 (total economy, per person employed), OECD earnings database (median-to-mean ratio). Author's calculations."
    )
    fig.savefig(OUT / "fig1_us_staircase.png")
    plt.close(fig)


def fig2_us_periods() -> None:
    d = pd.read_csv(RESULTS / "us_periods.csv")
    d.index = [f"{a}–{b}" for a, b in zip(d["t0"], d["t1"], strict=True)]
    d = d.loc[["2015–2025", "2000–2025", "1995–2025", "1973–1995", "1973–2025"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    diverging_bars(ax, d, list(dc.TERMS), dc.LABELS, "gap")
    ax.set_xlabel("Contribution to the gap, natural-log points (positive widens the gap)")
    ax.set_title("United States: what the productivity–pay gap is made of", loc="left")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    footer(fig, "Gap = growth of output per worker minus growth of median pay in CPI prices. Source: AMECO autumn 2026, OECD earnings database.")
    fig.savefig(OUT / "fig2_us_periods.png")
    plt.close(fig)


def fig3_specifications() -> None:
    s = pd.read_csv(RESULTS / "us_specifications.csv")
    s["label"] = s["productivity"] + " output · " + s["deflator"] + " · " + s["pay"] + " pay"
    a = s[s["window"] == "1973-2025"].set_index("label")["gap"]
    b = s[s["window"] == "2000-2025"].set_index("label")["gap"]
    order = a.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.hlines(y, 0, 100 * a[order], color=GRID, linewidth=1.5, zorder=1)
    ax.scatter(100 * a[order], y, s=60, color=SERIES[0], zorder=3, label="1973–2025", edgecolor="white", linewidth=1.5)
    ax.scatter(100 * b[order], y, s=60, color=SERIES[1], marker="D", zorder=3, label="2000–2025", edgecolor="white", linewidth=1.5)
    for yi, lab in zip(y, order, strict=True):
        ax.text(100 * max(a[lab], b[lab]) + 1.5, yi, f"{100 * a[lab]:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, order, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Productivity–pay gap, natural-log points")
    ax.set_title("Same economy, same years: the gap under twelve common choices", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    footer(
        fig,
        "United States, total economy. Gross or net output per worker; pay deflated by the CPI, the consumption deflator"
        " or the GDP deflator. Source: AMECO, OECD.",
    )
    fig.savefig(OUT / "fig3_us_specifications.png")
    plt.close(fig)


def fig4_ameco_panel() -> None:
    p = pd.read_csv(RESULTS / "ameco_panel_2000_2025.csv", index_col=0)
    agg = pd.read_csv(RESULTS / "ameco_aggregates_2000_2025.csv", index_col=0).rename(
        index={"EU27": "EU27 (aggregate)", "EA20": "Euro area (aggregate)"}
    )
    d = pd.concat([p, agg]).sort_values("gap_mean")
    terms = list(dc.TERMS[:4])
    fig, ax = plt.subplots(figsize=(9, 10.5))
    diverging_bars(ax, d, terms, dc.LABELS, "gap_mean")
    for lab in ax.get_yticklabels():
        if "aggregate" in lab.get_text():
            lab.set_fontweight("bold")
    ax.set_xlabel("Contribution to the gap to mean pay in CPI prices, natural-log points")
    ax.set_title("32 economies and the EU and euro-area aggregates, 2000–2025", loc="left", pad=22)
    ax.text(
        0,
        1.005,
        "Sorted by the gap; left of zero, pay in consumer prices grew faster than output per worker",
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va="bottom",
    )
    ax.legend(loc="lower right", fontsize=8)
    footer(fig, "Total economy, per person employed. Source: AMECO autumn 2026 (outturns to 2025). Author's calculations.")
    fig.savefig(OUT / "fig4_ameco_panel.png")
    plt.close(fig)


def fig5_gap_vs_labour_share() -> None:
    a = pd.read_csv(RESULTS / "ameco_panel_2000_2025.csv", index_col=0)
    b = pd.read_csv(RESULTS / "broad_panel_2000_2016.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=False)
    panels = [
        (
            axes[0],
            a,
            "32 AMECO economies, 2000–2025",
            "Labour-share term (net output)",
            ["USA", "IRL", "JPN", "ROU", "BGR", "EST", "LUX", "POL", "DEU", "PRT"],
        ),
        (
            axes[1],
            b,
            f"{len(b)} economies in the Penn World Table, 2000–2016",
            "Labour-share term (GDP)",
            ["CHN", "IND", "USA", "BRA", "RUS", "ZAF", "MEX", "TUR", "KOR", "JPN"],
        ),
    ]
    for ax, d, title, xlabel, show in panels:
        x, yv = 100 * d["labour_share"], 100 * d["gap_mean"]
        lim = max(abs(x).max(), abs(yv).max()) * 1.08
        ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=1, linestyle="--", zorder=1)
        ax.axhline(0, color=GRID, linewidth=1)
        ax.axvline(0, color=GRID, linewidth=1)
        ax.scatter(x, yv, s=34, color=SERIES[0], edgecolor="white", linewidth=1.0, zorder=3)
        for iso in show:
            if iso in d.index:
                ax.annotate(iso, (x[iso], yv[iso]), xytext=(4, 3), textcoords="offset points", fontsize=8, color=INK)
        r = d["gap_mean"].corr(d["labour_share"])
        ax.text(0.02, 0.97, f"correlation {r:.2f}, R² {r * r:.2f}", transform=ax.transAxes, fontsize=9, color=INK, va="top")
        ax.text(-lim * 0.62, -lim * 0.55, "gap = labour-share term", fontsize=8, color=INK2, rotation=45, ha="center", va="center")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(f"{xlabel}, log points")
    axes[0].set_ylabel("Gap to mean pay in CPI prices, log points")
    fig.suptitle(
        "If the gap measured the shift from labour to capital, the dots would sit on the dashed line",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    footer(fig)
    fig.savefig(OUT / "fig5_gap_vs_labour_share.png")
    plt.close(fig)


def fig6_china() -> None:
    s = pd.read_csv(RESULTS / "china_series.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    base = s.loc[1995]
    w = s.loc[1995:2016]
    q = 100 * w["q_pwt"] / base["q_pwt"]
    pay = 100 * (w["q_pwt"] * w["labsh_pwt"] * w["py_pc"] * w["pc_cpi"]) / (base["q_pwt"] * base["labsh_pwt"] * base["py_pc"] * base["pc_cpi"])
    ax = axes[0]
    ax.plot(q.index, q, color=INK, linewidth=2.2, label="Output per worker")
    ax.plot(pay.index, pay, color=SERIES[1], linewidth=2.0, label="Implied mean pay, CPI prices")
    ax.set_yscale("log")
    ticks = [100, 150, 200, 300, 400]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title("Pay outran output per worker", loc="left", fontsize=11)
    ax.set_ylabel("Index, 1995 = 100 (log scale)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax = axes[1]
    ax.plot(w.index, 100 * w["labsh_pwt"], color=SERIES[0], linewidth=2.0)
    ax.set_title("Labour share of GDP (PWT), %", loc="left", fontsize=11)
    lo = w["labsh_pwt"].idxmin()
    ax.annotate(
        f"{100 * w['labsh_pwt'].min():.1f}% in {lo}",
        (lo, 100 * w["labsh_pwt"].min()),
        xytext=(8, 2),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.5,
    )
    ax = axes[2]
    r = 100 * s["py_pc"] / base["py_pc"]
    ax.plot(r.index, r, color=SERIES[2], linewidth=2.0)
    ax.axvline(2016, color=GRID, linewidth=1)
    ax.set_title("GDP deflator ÷ consumption deflator", loc="left", fontsize=11)
    ax.set_ylabel("Index, 1995 = 100")
    for a in axes:
        a.set_xlim(1995, a.get_xlim()[1])
    fig.suptitle("China, 1995–2016: most of the 'negative gap' is a price wedge", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    footer(
        fig,
        "Source: Penn World Table 10.01 (labour share, output per worker, to 2016), World Bank WDI (deflators and CPI, to 2024)."
        " Author's calculations.",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig6_china.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig1_us_staircase()
    fig2_us_periods()
    fig3_specifications()
    fig4_ameco_panel()
    fig5_gap_vs_labour_share()
    fig6_china()


if __name__ == "__main__":
    main()
