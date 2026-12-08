"""Draw the six publication figures from the panel and results/results.json (run analysis.py first).

    python figures.py            # writes publication_figures/fig*.png

Colours: blue for the record setters and the main estimate, orange for the comparison or the cheapest
staircase, aqua for a third series, near-black for medians, grey for everything in the background.
Every coloured mark carries a direct label or a legend entry.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import methods as M  # noqa: E402
import panel  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, TEXT, MUTED, GRID, BACK = "#191919", "#191919", "#666666", "#e6e6e6", "#b8b8b8"
EPOCH = "Epoch AI, llm-benchmark-efficiency (Artificial Analysis prices and scores), commit 34b9233"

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


def title(fig, main: str, sub: str) -> None:
    h = fig.get_figheight()
    top = fig.subplotpars.top
    fig.text(0.0, top + 0.80 / h, main, fontsize=13, fontweight="bold", color=TEXT, ha="left", transform=fig.transFigure)
    fig.text(0.0, top + 0.52 / h, sub, fontsize=10, color=MUTED, ha="left", transform=fig.transFigure)


def source(fig, text: str) -> None:
    fig.text(
        0.0, -0.02, f"Source: {text}. Diogo Ribeiro, Medium-Blog/second-mover-cost.", fontsize=8, color=MUTED, ha="left", transform=fig.transFigure
    )


def price_axis(ax) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))


def fig1_records(P: pd.DataFrame, res: dict) -> None:
    bench = "GPQA Diamond"
    p = P.dropna(subset=[bench])
    recs = M.records(P, bench)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(top=0.84)
    ax.scatter(p["date"], p["price"], s=30, color=BACK, edgecolor="white", linewidth=0.8, zorder=2, label="Any other model")
    ax.scatter(recs["date"], recs["price"], s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4, label="Record: best GPQA score so far")
    st = pd.DataFrame(res["staircase_gpqa50"])
    st["date"] = pd.to_datetime(st["date"])
    xs = list(st["date"]) + [pd.Timestamp(res["end"])]
    ys = list(st["price"]) + [st["price"].iloc[-1]]
    ax.step(xs, ys, where="post", color=ORANGE, linewidth=2, zorder=3, label="Cheapest model scoring 50 or more")
    for _, r in recs.iterrows():
        left = r["model"] == "o1-preview"
        ax.annotate(
            f"{r['model']} ({r['score']:.0f})",
            (r["date"], r["price"]),
            xytext=(-6 if left else 6, 6),
            textcoords="offset points",
            ha="right" if left else "left",
            fontsize=8.5,
            color=TEXT,
        )
    for name in ("Gemini-1.5-Pro-2024-09", "DeepSeek-R1", "Phi 4", "DeepSeek-V3"):
        r = p[p["model"] == name].iloc[0]
        ax.annotate(f"{name} ({r[bench]:.0f})", (r["date"], r["price"]), xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=MUTED)
    price_axis(ax)
    ax.set_ylabel("Blended price, US$ per million tokens (log scale)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2025-03-15"))
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    title(
        fig,
        "The first model at a level is the expensive one",
        "GPQA Diamond score (in brackets) and price of every model in the panel, March 2023 to February 2025",
    )
    source(fig, EPOCH)
    fig.savefig(OUT / "fig1_records_and_staircase.png")
    plt.close(fig)


def fig2_km(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(top=0.84)
    spec = (
        ("rival_parity", BLUE, "Another lab matches the score"),
        ("half_price", ORANGE, "Same score at half the price"),
        ("tenth_price", AQUA, "Same score at a tenth of the price"),
    )
    for ev, col, lab in spec:
        km = pd.DataFrame(res["km_curves"][ev])
        t = np.r_[0, km["months"].to_numpy()]
        s = np.r_[1, km["survival"].to_numpy()]
        lo = np.r_[1, km["lower"].fillna(km["survival"]).to_numpy()]
        hi = np.r_[1, km["upper"].fillna(km["survival"]).to_numpy()]
        t, s, lo, hi = np.r_[t, 24], np.r_[s, s[-1]], np.r_[lo, lo[-1]], np.r_[hi, hi[-1]]
        ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.12, linewidth=0)
        ax.step(t, s, where="post", color=col, linewidth=2)
        med = res["km"][ev]["median_months"]
        ax.plot([], [], color=col, linewidth=2, label=f"{lab} (median {med:.1f} months)")
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, 25, 3))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Months after a model first set the record")
    ax.set_ylabel("Records still waiting (Kaplan-Meier)")
    title(
        fig,
        "Most frontier records are matched, and halved in price, within five months",
        "25 records on MMLU, GPQA Diamond, MATH-500 and MATH level 5, 2021-2025; shaded: 95% Greenwood intervals",
    )
    source(fig, EPOCH + "; records still waiting in February 2025 are censored")
    fig.savefig(OUT / "fig2_kaplan_meier.png")
    plt.close(fig)


def fig3_discount(res: dict) -> None:
    pts = pd.DataFrame(res["discount_points"])
    cur = pd.DataFrame(res["discount_curve"])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(top=0.84)
    for _, g in pts.groupby(["benchmark", "record_model"]):
        g = g.sort_values("lag")
        ax.plot(g["lag"], g["ratio"], color=BACK, linewidth=1, alpha=0.8, zorder=2)
    cur = cur[cur["n"] >= 5]
    ax.plot(cur["lag"], cur["median"], color=INK, linewidth=2.2, marker="o", markersize=7, markeredgecolor="white", zorder=4)
    for _, r in cur.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["lag"], r["median"]), xytext=(4, 8), textcoords="offset points", fontsize=8, color=MUTED)
    lag = np.linspace(0, 24, 100)
    ax.plot(lag, 13 ** (-lag / 12), color=ORANGE, linestyle="--", linewidth=1.8, zorder=3)
    ax.plot(lag, 75 ** (-lag / 12), color=AQUA, linestyle="--", linewidth=1.8, zorder=3)
    ax.text(24.3, 13**-2, "13x a year\n(Epoch, all levels)", fontsize=8.5, color=TEXT, va="center")
    ax.text(24.3, 75**-2, "75x a year\n(Epoch, new state of the art)", fontsize=8.5, color=TEXT, va="center")
    ax.text(14.5, 0.35, "Black: median across the records\nfollowed this long (n of them shown)", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Months after the record")
    ax.set_ylabel("Cheapest price at the record score / record price")
    title(
        fig,
        "A year after a record, the same score costs a twenty-fifth as much",
        "Each grey line is one record; the black line is the median across records still in the panel",
    )
    source(fig, EPOCH + "; reference rates from Epoch AI, The plunging price of thought (2026)")
    fig.savefig(OUT / "fig3_follower_discount.png")
    plt.close(fig)


def fig4_who(res: dict) -> None:
    fb = pd.DataFrame(res["first_by_org"])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(top=0.84)
    hi = {"Google": BLUE, "DeepSeek": ORANGE, "Anthropic": AQUA}
    other = fb[~fb["organization"].isin(hi)]
    ax.scatter(
        other["months"],
        other["price_ratio"],
        s=34,
        color=BACK,
        edgecolor="white",
        linewidth=0.8,
        zorder=2,
        label="Meta, Microsoft, Mistral and others",
    )
    for org, col in hi.items():
        g = fb[fb["organization"] == org]
        ax.scatter(
            g["months"],
            g["price_ratio"],
            s=52,
            color=col,
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
            label=f"{org} (median 1/{1 / g['price_ratio'].median():.0f} of the price)",
        )
    ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(0.3, 1.15, "pioneer's price", fontsize=8.5, color=MUTED)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Months after the record")
    ax.set_ylabel("Follower's price / record price (log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)
    title(
        fig,
        "In 2024 Google was the cheap follower",
        "First model of each other lab to reach each of the 25 records: how late, and at what share of the record price",
    )
    fig.text(
        0.0, -0.13, f"Source: {EPOCH}. Diogo Ribeiro, Medium-Blog/second-mover-cost.", fontsize=8, color=MUTED, ha="left", transform=fig.transFigure
    )
    fig.savefig(OUT / "fig4_who_follows.png")
    plt.close(fig)


def fig5_google(res: dict) -> None:
    pairs = res["google_pairs"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    fig.subplots_adjust(top=0.78, left=0.28)
    y = np.arange(len(pairs))[::-1]
    for yi, q in zip(y, pairs, strict=True):
        ax.plot([q["trend_ratio_75x"], q["trend_ratio_13x"]], [yi, yi], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
        ax.scatter([q["trend_ratio_13x"]], [yi], s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, zorder=3)
        ax.scatter([q["trend_ratio_75x"]], [yi], s=60, facecolor="white", edgecolor=AQUA, linewidth=2, zorder=3)
        ax.scatter([q["cost_ratio"]], [yi], s=80, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
        lab = f"x{q['cost_ratio']:.2f}" if q["cost_ratio"] < 4 else f"x{q['cost_ratio']:.0f} or more"
        ax.annotate(lab, (q["cost_ratio"], yi), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{q['pair']}\n{q['days']} days, {q['score_change']:+.0f} index points" for q in pairs], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 8)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"x{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(1, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlabel("Cost to run the Artificial Analysis index, relative to the earlier model (log scale)")
    ax.scatter([], [], s=80, color=BLUE, label="Measured")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, label="Trend over the same days, 13x a year")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=AQUA, linewidth=2, label="Trend, 75x a year (new state of the art)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    title(
        fig,
        "Neon is on the trend line, Flash beat it, 3.5 Flash bought capability",
        "Google's later model against the earlier one, measured against what the price trend alone would give",
    )
    fig.text(
        0.0,
        -0.2,
        "Source: Artificial Analysis articles of 17 Dec 2025, 19 May 2026 and 18 Nov 2026 (data registry, frontier-model-price-anchors-2026-12-08). Diogo Ribeiro, Medium-Blog/second-mover-cost.",
        fontsize=8,
        color=MUTED,
        ha="left",
        transform=fig.transFigure,
    )
    fig.savefig(OUT / "fig5_google_pairs.png")
    plt.close(fig)


def fig6_compute(res: dict) -> None:
    g = pd.DataFrame(res["compute_gap"])
    yrs = np.linspace(0, 2, 100)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.82)
    ax.plot(yrs, 5**yrs, color=BLUE, linewidth=2.2)
    ax.plot(yrs, 3 ** (-yrs), color=ORANGE, linewidth=2.2)
    ax.text(2.03, 25, "Pioneer's next frontier run\n(training compute 5x a year)", fontsize=9, color=TEXT, va="center")
    ax.text(2.03, 1 / 9, "Follower matching the old frontier\n(efficiency 3x a year)", fontsize=9, color=TEXT, va="center")
    for _, r in g[g["years"].isin([1.0, 2.0])].iterrows():
        ax.annotate(
            "", xy=(r["years"], r["pioneer_next"]), xytext=(r["years"], r["follower"]), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1}
        )
        ax.text(r["years"] + 0.03, np.sqrt(r["pioneer_next"] * r["follower"]), f"{r['ratio']:.0f}x", fontsize=10, color=INK, fontweight="bold")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Years behind the pioneer")
    ax.set_ylabel("Training compute, pioneer's original run = 1")
    title(
        fig,
        "Being a year behind is fifteen times cheaper in compute",
        "Stylized: Epoch AI trend rates for frontier training compute and pre-training efficiency",
    )
    source(fig, "Epoch AI, AI and compute (updated 5 February 2026)")
    fig.savefig(OUT / "fig6_compute_gap.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results" / "results.json").read_text())
    P = panel.epoch_panel()
    fig1_records(P, res)
    fig2_km(res)
    fig3_discount(res)
    fig4_who(res)
    fig5_google(res)
    fig6_compute(res)


if __name__ == "__main__":
    main()
