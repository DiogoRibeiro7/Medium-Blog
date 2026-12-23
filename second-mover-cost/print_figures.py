"""Print versions of the seven publication figures, for the book (run fetch.py and analysis.py first).

    python print_figures.py      # writes figures/print/fig*.pdf

Each figure is drawn again from the same panel and results/results.json as the Medium PNG in
publication_figures/, 117 mm wide (the book's text width) and without the title, subtitle and
source line, which the book's caption carries. The drawing uses UltraPlot in the house style of
medium-research-lab, the shared figure module pinned in requirements.txt, so the print figures
match the rest of the book. The Medium PNGs are unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from medium_research.visualisation import (
    HOUSE_PALETTE,
    HOUSE_TEXT,
    HOUSE_TEXT_SECONDARY,
    FigureProfile,
    export_print,
    house_axes,
    house_figure,
)

import methods as M
import panel

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "print"
BLUE, ORANGE, AQUA = HOUSE_PALETTE[:3]
INK, MUTED = HOUSE_TEXT, HOUSE_TEXT_SECONDARY
SHADE, WHITE, BACK = "#e6e6e6", "#ffffff", "#b8b8b8"


def dollars(ax: Any) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))


def plain_log(ax: Any, axis: str = "y") -> None:
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"{axis}axis").set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def half_years(ax: Any) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))


def fig1_records(profile: FigureProfile, P: pd.DataFrame, res: dict) -> Any:
    small = profile.font_points - 1
    bench = "GPQA Diamond"
    p = P.dropna(subset=[bench])
    recs = M.records(P, bench)
    fig, ax = house_figure(profile)
    dollars(ax)
    ax.scatter(p["date"], p["price"], s=9, color=BACK, edgecolor=WHITE, linewidth=0.4, zorder=2, label="any other model")
    released = panel.BENCHMARK_RELEASED[bench]
    seen = recs[recs["date"] >= released]
    unseen = recs[recs["date"] < released]
    ax.scatter(seen["date"], seen["price"], s=20, color=BLUE, edgecolor=WHITE, linewidth=0.6, zorder=4, label="record: best GPQA score so far")
    ax.scatter(
        unseen["date"], unseen["price"], s=20, facecolor=WHITE, edgecolor=BLUE, linewidth=0.9, zorder=4, label="record set before GPQA existed"
    )
    ax.axvline(released, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    ax.text(released, 45, " GPQA published\n 20 Nov 2023", fontsize=small, color=MUTED, va="top", ha="left")
    st = pd.DataFrame(res["staircase_gpqa50"])
    st["date"] = pd.to_datetime(st["date"])
    xs = list(st["date"]) + [pd.Timestamp(res["end"])]
    ys = list(st["price"]) + [st["price"].iloc[-1]]
    ax.plot(xs, ys, drawstyle="steps-post", color=ORANGE, linewidth=1.4, zorder=3, label="cheapest model scoring 50 or more")
    for _, r in recs.iterrows():
        left = r["model"] == "o1-preview"
        ax.annotate(
            f"{r['model']} ({r['score']:.0f})",
            (r["date"], r["price"]),
            xytext=(-4 if left else 4, 4),
            textcoords="offset points",
            ha="right" if left else "left",
            fontsize=small - 0.5,
            color=INK,
        )
    for name in ("Gemini-1.5-Pro-2024-09", "DeepSeek-R1", "Phi 4", "DeepSeek-V3"):
        r = p[p["model"] == name].iloc[0]
        ax.annotate(
            f"{name} ({r[bench]:.0f})", (r["date"], r["price"]), xytext=(4, -8), textcoords="offset points", fontsize=small - 0.5, color=MUTED
        )
    ax.set_ylabel("blended price, US$ per million tokens")
    half_years(ax)
    ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2025-03-15"))
    ax.legend(loc="lower left", ncols=1, frameon=False, fontsize=small)
    return fig


def fig2_km(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    fig, ax = house_figure(profile)
    spec = (
        ("rival_parity", BLUE, "another lab matches the score", "Rival"),
        ("half_price", ORANGE, "same score at half the price", "Half"),
        ("tenth_price", AQUA, "same score at a tenth of the price", "Tenth"),
    )
    for ev, col, lab, _ in spec:
        km = pd.DataFrame(res["km_curves"][ev])
        t = np.r_[0, km["months"].to_numpy()]
        s = np.r_[1, km["survival"].to_numpy()]
        lo = np.r_[1, km["lower"].fillna(km["survival"]).to_numpy()]
        hi = np.r_[1, km["upper"].fillna(km["survival"]).to_numpy()]
        t, s, lo, hi = np.r_[t, 24], np.r_[s, s[-1]], np.r_[lo, lo[-1]], np.r_[hi, hi[-1]]
        ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.12, linewidth=0)
        ax.plot(t, s, drawstyle="steps-post", color=col, linewidth=1.4)
        d = res["km_data"][ev]
        cens = np.asarray(d["months"])[~np.asarray(d["observed"], dtype=bool)]
        at_cens = [M.km_survival_at(km, c) for c in cens]
        ax.scatter(cens, at_cens, marker="|", s=40, color=col, linewidths=1.2, zorder=5)
        med = res["km"][ev]["median_months"]
        obs = res["km"][ev]["observed"]
        ax.plot([], [], color=col, linewidth=1.4, label=f"{lab}: median {med:.1f} months, {obs} of 25 observed")
    ax.scatter([], [], marker="|", s=40, color=MUTED, linewidths=1.2, label="censored: still waiting when the panel ends")
    ax.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
    ax.legend(loc="t", ncols=1, frameon=False, fontsize=small)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(res["risk_times"], [str(t) for t in res["risk_times"]])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("months after a model first set the record")
    ax.set_ylabel("records still waiting (Kaplan-Meier)")
    # Numbers at risk under the axis, one row per curve, aligned with the ticks.
    rows = [-0.36 - 0.075 * i for i in range(len(spec) + 1)]
    ax.annotate("number at risk", (0, rows[0]), xycoords=("axes fraction", "axes fraction"), fontsize=small, color=INK, fontweight="bold", ha="left")
    for (ev, col, _, short), y in zip(spec, rows[1:], strict=True):
        ax.annotate(short, (-0.02, y), xycoords=("axes fraction", "axes fraction"), fontsize=small, color=col, ha="right", fontweight="bold")
        for tm, n in zip(res["risk_times"], res["km_data"][ev]["at_risk"], strict=True):
            ax.annotate(f"{n}", (tm, y), xycoords=("data", "axes fraction"), fontsize=small, color=INK, ha="center")
    return fig


def fig3_calendar(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    pts = pd.DataFrame(res["calendar"]["points"])
    pts["date"] = pd.to_datetime(pts["date"])
    end = pd.Timestamp(res["end"])
    fig, ax = house_figure(profile)
    dates = pd.date_range("2021-10-01", end, freq="7D")
    ax.plot(dates, [M.months_between(d, end) for d in dates], color=MUTED, linewidth=0.9, linestyle="--", zorder=1)
    ax.text(pd.Timestamp("2021-12-15"), 39.5, "longest follow-up possible before the panel ends", fontsize=small, color=MUTED, va="bottom")
    obs = pts[pts["rival_parity_observed"]]
    cen = pts[~pts["rival_parity_observed"]]
    ax.scatter(obs["date"], obs["rival_parity_months"], s=16, color=BLUE, edgecolor=WHITE, linewidth=0.6, zorder=3, label="rival matched the record")
    ax.scatter(
        cen["date"],
        cen["rival_parity_months"],
        s=16,
        facecolor=WHITE,
        edgecolor=BLUE,
        linewidth=0.9,
        zorder=3,
        label="still waiting when the panel ends (censored)",
    )
    ax.axvline(pd.Timestamp("2024-01-01"), color=SHADE, linewidth=4, zorder=0)
    ax.annotate(
        "o1, on three benchmarks",
        (pd.Timestamp("2024-12-17"), M.months_between(pd.Timestamp("2024-12-17"), end)),
        xytext=(pd.Timestamp("2025-03-10"), 10.5),
        textcoords="data",
        ha="right",
        fontsize=small,
        color=MUTED,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
    )
    eras = res["calendar"]["eras"]
    e0, e1 = eras["before 2024"]["rival_parity"], eras["2024-2025"]["rival_parity"]
    ax.text(
        pd.Timestamp("2021-11-15"),
        2.5,
        f"records set before 2024\n{e0['observed']} of {e0['records']} matched, none censored\nmedian {e0['median_months']:.1f} months",
        fontsize=small,
        color=INK,
    )
    ax.text(
        pd.Timestamp("2024-01-20"),
        26,
        f"records of 2024-2025\n{e1['observed']} of {e1['records']} matched, {e1['records'] - e1['observed']} censored\n"
        f"Kaplan-Meier median {e1['median_months']:.1f} months",
        fontsize=small,
        color=INK,
    )
    ax.set_ylim(0, 42)
    ax.set_ylabel("months until another lab matched the score")
    half_years(ax)
    ax.set_xlim(pd.Timestamp("2021-10-01"), pd.Timestamp("2025-03-15"))
    ax.legend(loc="b", ncols=2, frameon=False, fontsize=small)
    return fig


def fig4_discount(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    pts = pd.DataFrame(res["discount_points"])
    cur = pd.DataFrame(res["discount_curve"])
    fig, ax = house_figure(profile)
    plain_log(ax)
    for _, g in pts.groupby(["benchmark", "record_model"]):
        g = g.sort_values("lag")
        ax.plot(g["lag"], g["ratio"], color=BACK, linewidth=0.7, alpha=0.8, zorder=2)
    cur = cur[cur["n"] >= 5]
    ax.plot(cur["lag"], cur["median"], color=INK, linewidth=1.5, marker="o", markersize=3.5, markeredgecolor=WHITE, markeredgewidth=0.5, zorder=4)
    for _, r in cur.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["lag"], r["median"]), xytext=(3, 5), textcoords="offset points", fontsize=small - 0.5, color=MUTED)
    lag = np.linspace(0, 24, 100)
    ax.plot(lag, 13 ** (-lag / 12), color=ORANGE, linestyle="--", linewidth=1.2, zorder=3)
    ax.plot(lag, 75 ** (-lag / 12), color=AQUA, linestyle="--", linewidth=1.2, zorder=3)
    ax.text(24.3, 13**-2, "13x a year\n(Epoch, all levels)", fontsize=small, color=INK, va="center")
    ax.text(24.3, 75**-2, "75x a year\n(Epoch, new state\nof the art)", fontsize=small, color=INK, va="center")
    ax.text(12.5, 0.3, "black: median across the records\nfollowed this long (n shown)", fontsize=small, color=INK)
    ax.set_ylim(1e-4, 2)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [str(m) for m in range(0, 25, 3)])
    ax.set_xlabel("months after the record")
    ax.set_ylabel("cheapest price at the record score / record price")
    return fig


def fig5_who(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    fb = pd.DataFrame(res["first_by_org"])
    fig, ax = house_figure(profile)
    plain_log(ax)
    hi = {"Google": BLUE, "DeepSeek": ORANGE, "Anthropic": AQUA}
    other = fb[~fb["organization"].isin(hi)]
    ax.scatter(
        other["months"], other["price_ratio"], s=10, color=BACK, edgecolor=WHITE, linewidth=0.4, zorder=2, label="Meta, Microsoft, Mistral and others"
    )
    for org, col in hi.items():
        g = fb[fb["organization"] == org]
        ax.scatter(
            g["months"],
            g["price_ratio"],
            s=15,
            color=col,
            edgecolor=WHITE,
            linewidth=0.5,
            zorder=3,
            label=f"{org} (median 1/{1 / g['price_ratio'].median():.0f} of the price)",
        )
    ax.axhline(1, color=MUTED, linewidth=0.6, linestyle=":")
    ax.text(0.3, 1.15, "pioneer's price", fontsize=small, color=MUTED)
    ax.set_xlabel("months after the record")
    ax.set_ylabel("follower's price / record price")
    ax.legend(loc="b", ncols=2, order="F", frameon=False, fontsize=small)
    return fig


def fig6_google(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    pairs = res["google_pairs"]
    fig, ax = house_figure(profile)
    plain_log(ax, "x")
    y = np.arange(len(pairs))[::-1]
    for yi, q in zip(y, pairs, strict=True):
        ax.plot([q["trend_ratio_75x"], q["trend_ratio_13x"]], [yi, yi], color=SHADE, linewidth=4, solid_capstyle="round", zorder=1)
        ax.scatter([q["trend_ratio_13x"]], [yi], s=16, facecolor=WHITE, edgecolor=ORANGE, linewidth=0.9, zorder=3)
        ax.scatter([q["trend_ratio_75x"]], [yi], s=16, facecolor=WHITE, edgecolor=AQUA, linewidth=0.9, zorder=3)
        ax.scatter([q["cost_ratio"]], [yi], s=22, color=BLUE, edgecolor=WHITE, linewidth=0.6, zorder=4)
        lab = f"x{q['cost_ratio']:.2f}" if q["cost_ratio"] < 4 else f"x{q['cost_ratio']:.0f} or more"
        ax.annotate(lab, (q["cost_ratio"], yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=small, color=INK)
    ax.set_yticks(y, [f"{q['pair']}\n{q['days']} days, {q['score_change']:+.0f} index points" for q in pairs])
    ax.set_xlim(0.1, 8)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], ["x0.1", "x0.2", "x0.5", "x1", "x2", "x5"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.axvline(1, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlabel("ratio to the earlier model")
    house_axes(ax, "x")
    ax.scatter([], [], s=22, color=BLUE, label="measured: cost per index task")
    ax.scatter([], [], s=16, facecolor=WHITE, edgecolor=ORANGE, linewidth=0.9, label="reference: per-token price, 13x a year")
    ax.scatter([], [], s=16, facecolor=WHITE, edgecolor=AQUA, linewidth=0.9, label="reference: per-token price, 75x a year")
    ax.legend(loc="b", ncols=1, frameon=False, fontsize=small)
    return fig


def fig7_compute(profile: FigureProfile, res: dict) -> Any:
    small = profile.font_points - 1
    g = pd.DataFrame(res["compute_gap"])
    yrs = np.linspace(0, 2, 100)
    fig, ax = house_figure(profile)
    plain_log(ax)
    ax.plot(yrs, 5**yrs, color=BLUE, linewidth=1.5)
    ax.plot(yrs, 3 ** (-yrs), color=ORANGE, linewidth=1.5)
    ax.axhline(1, color=MUTED, linewidth=0.6, linestyle=":")
    ax.text(2.03, 25, "pioneer's next frontier run:\na higher capability\n(training compute 5x a year)", fontsize=small, color=INK, va="center")
    ax.text(2.03, 1 / 9, "matching the old frontier:\nthe same capability\n(efficiency 3x a year)", fontsize=small, color=INK, va="center")
    ax.text(1.5, 1.12, "pioneer's original run", fontsize=small, color=MUTED)
    ax.annotate("", xy=(0.95, 3**-0.95), xytext=(0.95, 1.0), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.1})
    ax.text(0.7, 0.55, "same capability:\n3x less compute", fontsize=small, color=INK, fontweight="bold", ha="center")
    for _, r in g[g["years"].isin([1.0, 2.0])].iterrows():
        ax.annotate(
            "", xy=(r["years"], r["pioneer_next"]), xytext=(r["years"], r["follower"]), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 0.7}
        )
        ax.text(
            r["years"] + 0.03,
            np.sqrt(r["pioneer_next"] * r["follower"]) * 1.6,
            f"{r['ratio']:.0f}x",
            fontsize=profile.font_points,
            color=INK,
            fontweight="bold",
        )
    ax.text(1.03, 1.3, "between two\ncapability levels", fontsize=small, color=MUTED)
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    ax.set_xlabel("years after the pioneer's run")
    ax.set_ylabel("training compute, pioneer's original run = 1")
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((HERE / "results" / "results.json").read_text())
    P = panel.epoch_panel()
    figures: dict[str, tuple[Callable[[FigureProfile], Any], float]] = {
        "fig1_records_and_staircase": (lambda p: fig1_records(p, P, res), 0.68),
        "fig2_kaplan_meier": (lambda p: fig2_km(p, res), 0.8),
        "fig3_calendar_time": (lambda p: fig3_calendar(p, res), 0.66),
        "fig4_follower_discount": (lambda p: fig4_discount(p, res), 0.62),
        "fig5_who_follows": (lambda p: fig5_who(p, res), 0.62),
        "fig6_google_pairs": (lambda p: fig6_google(p, res), 0.55),
        "fig7_compute_gap": (lambda p: fig7_compute(p, res), 0.58),
    }
    for name, (draw, ratio) in figures.items():
        path = OUT / f"{name}.pdf"
        path.unlink(missing_ok=True)
        export_print(path, draw, height_ratio=ratio)
        print(f"Saved {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
