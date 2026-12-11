"""Draw the seven publication figures from the panel and results/results.json (run analysis.py first).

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
import matplotlib.lines  # noqa: E402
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
    released = panel.BENCHMARK_RELEASED[bench]
    seen = recs[recs["date"] >= released]
    unseen = recs[recs["date"] < released]
    ax.scatter(seen["date"], seen["price"], s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4, label="Record: best GPQA score so far")
    ax.scatter(
        unseen["date"],
        unseen["price"],
        s=70,
        facecolor="white",
        edgecolor=BLUE,
        linewidth=2,
        zorder=4,
        label="Record set before GPQA existed (scored later)",
    )
    ax.axvline(released, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.text(released, 45, " GPQA published\n 20 Nov 2023", fontsize=8.5, color=MUTED, va="top", ha="left")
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
        "On GPQA Diamond, the first model at each level was the expensive one",
        "GPQA Diamond score (in brackets, measured after release) and price of every model in the panel, March 2023 to February 2025",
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
        d = res["km_data"][ev]
        cens = np.asarray(d["months"])[~np.asarray(d["observed"], dtype=bool)]
        at_cens = [M.km_survival_at(km, c) for c in cens]
        ax.scatter(cens, at_cens, marker="|", s=120, color=col, linewidths=2, zorder=5)
        med = res["km"][ev]["median_months"]
        obs = res["km"][ev]["observed"]
        ax.plot([], [], color=col, linewidth=2, label=f"{lab}: median {med:.1f} months, {obs} of 25 observed")
    ax.scatter([], [], marker="|", s=120, color=MUTED, linewidths=2, label="Censored: still waiting when the panel ends")
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(res["risk_times"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Months after a model first set the record")
    ax.set_ylabel("Records still waiting (Kaplan-Meier)")
    # Numbers at risk under the axis, one row per curve, aligned with the ticks.
    fig.text(0.0, -0.075, "Number at risk", fontsize=9, color=TEXT, fontweight="bold", transform=fig.transFigure)
    short = {"rival_parity": "Rival", "half_price": "Half", "tenth_price": "Tenth"}
    for i, (ev, col, _) in enumerate(spec):
        y = -0.115 - 0.045 * i
        fig.lines.append(
            matplotlib.lines.Line2D([0.0, 0.02], [y + 0.012, y + 0.012], color=col, linewidth=2.5, transform=fig.transFigure, figure=fig)
        )
        fig.text(0.026, y, short[ev], fontsize=9, color=TEXT, transform=fig.transFigure)
        for tm, n in zip(res["risk_times"], res["km_data"][ev]["at_risk"], strict=True):
            x = ax.transData.transform((tm, 0))[0]
            xf = fig.transFigure.inverted().transform((x, 0))[0]
            fig.text(xf, y, f"{n}", fontsize=9, color=TEXT, ha="center", transform=fig.transFigure)
    title(
        fig,
        "Pooled over 2021-2025, half the records were matched and halved in price within five months",
        "25 records on MMLU, GPQA Diamond, MATH-500 and MATH level 5, 2021-2025, pooled (exploratory). Shaded: 95% Greenwood intervals",
    )
    fig.text(
        0.0,
        -0.31,
        f"Source: {EPOCH}.\nRecords still waiting on 5 Feb 2025 are censored. The pooled curves mix records set in different years. Diogo Ribeiro, Medium-Blog/second-mover-cost.",
        fontsize=8,
        color=MUTED,
        ha="left",
        transform=fig.transFigure,
    )
    fig.savefig(OUT / "fig2_kaplan_meier.png")
    plt.close(fig)


def fig3_calendar(res: dict) -> None:
    pts = pd.DataFrame(res["calendar"]["points"])
    pts["date"] = pd.to_datetime(pts["date"])
    end = pd.Timestamp(res["end"])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(top=0.84)
    dates = pd.date_range("2021-10-01", end, freq="7D")
    ax.plot(dates, [M.months_between(d, end) for d in dates], color=MUTED, linewidth=1.2, linestyle="--", zorder=1)
    ax.text(pd.Timestamp("2021-12-15"), 39.5, "Longest follow-up possible before the panel ends", fontsize=8.5, color=MUTED, va="bottom")
    obs = pts[pts["rival_parity_observed"]]
    cen = pts[~pts["rival_parity_observed"]]
    ax.scatter(
        obs["date"], obs["rival_parity_months"], s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Rival matched the record"
    )
    ax.scatter(
        cen["date"],
        cen["rival_parity_months"],
        s=60,
        facecolor="white",
        edgecolor=BLUE,
        linewidth=2,
        zorder=3,
        label="Still waiting when the panel ends (censored)",
    )
    ax.axvline(pd.Timestamp("2024-01-01"), color=GRID, linewidth=6, zorder=0)
    ax.annotate(
        "o1, on three benchmarks",
        (pd.Timestamp("2024-12-17"), M.months_between(pd.Timestamp("2024-12-17"), end)),
        xytext=(pd.Timestamp("2025-03-10"), 10.5),
        textcoords="data",
        ha="right",
        fontsize=8.5,
        color=MUTED,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    eras = res["calendar"]["eras"]
    e0, e1 = eras["before 2024"]["rival_parity"], eras["2024-2025"]["rival_parity"]
    ax.text(
        pd.Timestamp("2022-01-15"),
        2.5,
        f"Records set before 2024\n{e0['observed']} of {e0['records']} matched, none censored\nmedian {e0['median_months']:.1f} months",
        fontsize=9,
        color=INK,
    )
    ax.text(
        pd.Timestamp("2024-01-20"),
        27,
        f"Records of 2024-2025\n{e1['observed']} of {e1['records']} matched, {e1['records'] - e1['observed']} censored\nKaplan-Meier median {e1['median_months']:.1f} months",
        fontsize=9,
        color=INK,
    )
    ax.set_ylim(0, 42)
    ax.set_ylabel("Months until another lab matched the score")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_xlim(pd.Timestamp("2021-10-01"), pd.Timestamp("2025-03-15"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9)
    title(
        fig,
        "Recent records were matched faster, and they are the ones cut short",
        "Each dot is one of the 25 records, placed at the date it was set; the dashed line is the follow-up the panel allows",
    )
    fig.text(
        0.0, -0.12, f"Source: {EPOCH}. Diogo Ribeiro, Medium-Blog/second-mover-cost.", fontsize=8, color=MUTED, ha="left", transform=fig.transFigure
    )
    fig.savefig(OUT / "fig3_calendar_time.png")
    plt.close(fig)


def fig4_discount(res: dict) -> None:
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
        "A year after a record set before 2024, the same score cost a twenty-fifth as much",
        "Each grey line is one record; the black line is the median across records still in the panel (from 9 months on, records set before 2024)",
    )
    source(fig, EPOCH + "; reference rates from Epoch AI, The plunging price of thought (2026)")
    fig.savefig(OUT / "fig4_follower_discount.png")
    plt.close(fig)


def fig5_who(res: dict) -> None:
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
    fig.savefig(OUT / "fig5_who_follows.png")
    plt.close(fig)


def fig6_google(res: dict) -> None:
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
    ax.set_xlabel("Ratio to the earlier model (log scale)")
    ax.scatter([], [], s=80, color=BLUE, label="Measured: cost per index task")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, label="Reference: per-token price, 13x a year")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=AQUA, linewidth=2, label="Reference: per-token price, 75x a year")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=3, frameon=False, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    title(
        fig,
        "Google's follower pairs beside per-token price trends: an illustration, not a test",
        "Measured: cost per Artificial Analysis index task. Reference: per-token price decline at a fixed benchmark score. Units and benchmarks differ",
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
    fig.savefig(OUT / "fig6_google_pairs.png")
    plt.close(fig)


def fig7_compute(res: dict) -> None:
    g = pd.DataFrame(res["compute_gap"])
    yrs = np.linspace(0, 2, 100)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(top=0.82)
    ax.plot(yrs, 5**yrs, color=BLUE, linewidth=2.2)
    ax.plot(yrs, 3 ** (-yrs), color=ORANGE, linewidth=2.2)
    ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(2.03, 25, "Pioneer's next frontier run:\na higher capability\n(training compute 5x a year)", fontsize=9, color=TEXT, va="center")
    ax.text(2.03, 1 / 9, "Matching the old frontier:\nthe same capability\n(efficiency 3x a year)", fontsize=9, color=TEXT, va="center")
    ax.text(1.55, 1.1, "pioneer's original run", fontsize=8.5, color=MUTED)
    ax.annotate("", xy=(0.95, 3**-0.95), xytext=(0.95, 1.0), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.6})
    ax.text(0.72, 0.55, "same capability:\n3x less compute", fontsize=9.5, color=INK, fontweight="bold", ha="center")
    for _, r in g[g["years"].isin([1.0, 2.0])].iterrows():
        ax.annotate(
            "", xy=(r["years"], r["pioneer_next"]), xytext=(r["years"], r["follower"]), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1}
        )
        ax.text(r["years"] + 0.03, np.sqrt(r["pioneer_next"] * r["follower"]) * 1.6, f"{r['ratio']:.0f}x", fontsize=10, color=INK, fontweight="bold")
    ax.text(1.03, 1.3, "between two\ncapability levels", fontsize=8.5, color=MUTED)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Years after the pioneer's run")
    ax.set_ylabel("Training compute, pioneer's original run = 1")
    title(
        fig,
        "A year on, last year's frontier takes a third of the compute",
        "Stylized, Epoch AI central rates. The 15x gap compares the old frontier with the next one, not the same capability",
    )
    source(fig, "Epoch AI, AI and compute (updated 5 February 2026)")
    fig.savefig(OUT / "fig7_compute_gap.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results" / "results.json").read_text())
    P = panel.epoch_panel()
    fig1_records(P, res)
    fig2_km(res)
    fig3_calendar(res)
    fig4_discount(res)
    fig5_who(res)
    fig6_google(res)
    fig7_compute(res)


if __name__ == "__main__":
    main()
