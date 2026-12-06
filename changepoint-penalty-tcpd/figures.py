"""The five figures of the article, from results/ (run analysis.py first).

python figures.py            # from results/
python figures.py --quick    # from results/quick/, written to figures/quick/
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA, MAGENTA = "#257de0", "#f47230", "#00b894", "#c2378f"
VARIANT_LABEL = {
    "mean-global": "Change in mean, whole-series scale",
    "mean-robust": "Change in mean, robust noise scale",
    "mean-longrun": "Change in mean, long-run noise scale",
    "meanvar": "Change in mean and variance",
}
RULE_COLOUR = {"AIC": MAGENTA, "HQ": AQUA, "BIC": ORANGE, "MBIC": BLUE}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def note(fig, text: str, y: float = 0.012) -> None:
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def best_single(res: list[dict], key: str) -> int:
    g = np.array([r[key]["grid"] for r in res], dtype=float)
    return int(np.argmax(g[:, :, 0].mean(axis=0)))


def fig1_examples(res: list[dict], cfg: dict, out: Path) -> None:
    series = {s.name: s for s in A.load_all(A.fetch())}
    gridv = np.array(cfg["grid"])
    key = "meanvar|exact"
    jbest = best_single(res, key)
    by_name = {r["name"]: r for r in res}
    fig, axes = plt.subplots(len(A.EXAMPLES), 1, figsize=(10.5, 8.6))
    for ax, name in zip(axes, A.EXAMPLES, strict=True):
        s, r = series[name], by_name[name]
        x = s.x[:, 0]
        ax.plot(np.arange(s.n), x, color=INK2, linewidth=1.0)
        bic = r[key]["BIC"][3]
        best = A.exact_search(A.make_cost(s, "meanvar"), gridv[jbest] * math.log(s.n))
        for c in bic:
            ax.axvline(c, color=ORANGE, linewidth=1.4, alpha=0.9)
        for c in best:
            ax.axvline(c, color=BLUE, linewidth=2.6, alpha=0.9)
        top = x.max() + 0.25 * np.ptp(x)
        step = 0.09 * np.ptp(x)
        for k, a in enumerate(s.annotations):
            ax.plot(a, [top + k * step] * len(a), "v", color=INK, markersize=5)
        ax.set_ylim(x.min() - 0.08 * np.ptp(x), top + (len(s.annotations) + 0.5) * step)
        ax.set_xlim(0, s.n - 1)
        ax.set_title(
            f"{name}: annotators marked {', '.join(str(len(a)) for a in s.annotations)} changes, BIC finds "
            f"{len(bic)}, the best single penalty {len(best)}",
            fontsize=10,
            loc="left",
        )
        ax.set_ylabel("standardised value")
        grid(ax, "y")
    axes[-1].set_xlabel("index")
    handles = [
        plt.Line2D([], [], color=ORANGE, linewidth=1.4, label="BIC"),
        plt.Line2D([], [], color=BLUE, linewidth=2.6, label=f"best single penalty (c = {gridv[jbest]:.1f})"),
        plt.Line2D([], [], color=INK, marker="v", linestyle="none", label="one row per annotator"),
    ]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc="lower right", ncol=3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    note(
        fig,
        "Change in mean and variance, exact search (the optimum PELT finds). Series from the Turing Change Point "
        "Dataset (van den Burg and Williams 2020).",
    )
    fig.savefig(out / "fig1_examples.png", dpi=170)
    plt.close(fig)


def fig2_penalty_curves(res: list[dict], cfg: dict, out: Path) -> None:
    gridv = np.array(cfg["grid"])
    zero = np.mean([r["zero"][0] for r in res])
    human = np.mean([r["human"][0] for r in res])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharex=True, sharey=True)
    for ax, v in zip(axes.ravel(), A.VARIANTS, strict=True):
        for search, style in (("exact", "-"), ("binseg", "--")):
            g = np.array([r[f"{v}|{search}"]["grid"] for r in res], dtype=float)
            label = "exact search" if search == "exact" else "binary segmentation"
            ax.plot(gridv, g[:, :, 0].mean(axis=0), style, color=INK, linewidth=1.6, label=label)
        for rule in A.RULES:
            f = np.mean([r[f"{v}|exact"][rule][0] for r in res])
            c = np.median([r[f"{v}|exact"][rule][4] for r in res])
            ax.plot(c, f, "o", color=RULE_COLOUR[rule], markersize=8, markeredgecolor=SURFACE, label=rule)
        ax.axhline(zero, color=MUTED, linestyle=":", linewidth=1.5, label="no change point")
        ax.axhline(human, color=AQUA, linestyle="-.", linewidth=1.3, label="annotators against each other")
        ax.set_xscale("log")
        ax.set_ylim(0.15, 0.9)
        ax.set_title(VARIANT_LABEL[v], fontsize=10, loc="left")
        grid(ax)
    for ax in axes[1]:
        ax.set_xlabel("penalty multiplier c (penalty per change = c log n)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean F1 over the 27 series")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(
        fig,
        "Dots: the classical penalties with exact search, placed at their median c over the series (their c depends "
        "on n and on the cost). F1 with a margin of 5 points,",
        0.025,
    )
    note(fig, "against five annotators per series, as in the TCPD benchmark.", 0.005)
    fig.savefig(out / "fig2_penalty_curves.png", dpi=170)
    plt.close(fig)


def fig3_search_vs_penalty(res: list[dict], out: Path) -> None:
    rng = np.random.default_rng(A.SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    labels = [
        "binary segmentation\ninstead of exact, at BIC",
        "binary segmentation\ninstead of exact, at MBIC",
        "MBIC instead of BIC",
        "AIC instead of BIC",
        "best single penalty\ninstead of BIC",
    ]
    for ax, v in zip(axes, ("mean-robust", "meanvar"), strict=True):
        ex, bs = A.arrays(res, f"{v}|exact"), A.arrays(res, f"{v}|binseg")
        j = int(np.argmax(ex["grid"][:, :, 0].mean(axis=0)))
        diffs = [
            bs["BIC"][:, 0] - ex["BIC"][:, 0],
            bs["MBIC"][:, 0] - ex["MBIC"][:, 0],
            ex["MBIC"][:, 0] - ex["BIC"][:, 0],
            ex["AIC"][:, 0] - ex["BIC"][:, 0],
            ex["grid"][:, j, 0] - ex["BIC"][:, 0],
        ]
        y = np.arange(len(labels))[::-1]
        for yy, d, k in zip(y, diffs, range(len(labels)), strict=True):
            colour = MUTED if k < 2 else BLUE
            jitter = rng.uniform(-0.18, 0.18, d.size)
            ax.scatter(d, yy + jitter, s=14, color=colour, alpha=0.6, linewidth=0)
            lo, hi = A.boot_ci(d, rng)
            ax.plot([lo, hi], [yy, yy], color=INK, linewidth=2.2)
            ax.plot(d.mean(), yy, "o", color=INK, markersize=6)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(y, labels, fontsize=8.5)
        ax.set_xlabel("change in F1 for one series")
        ax.set_title(VARIANT_LABEL[v], fontsize=10, loc="left")
        grid(ax, "x")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(
        fig,
        "Dots: the 27 series. Black: the mean, with a 95% bootstrap interval over series. Grey rows change the search, "
        "blue rows change the penalty.",
    )
    fig.savefig(out / "fig3_search_vs_penalty.png", dpi=170)
    plt.close(fig)


def fig4_why(res: list[dict], cfg: dict, out: Path) -> None:
    gridv = np.array(cfg["grid"])
    rho = np.array([r["residual_rho"] for r in res])
    g = A.arrays(res, "meanvar|exact")["grid"]
    oc = A.oracle_c(g, gridv)
    ann = np.array([np.median(r["annotators"]) for r in res])
    bic = np.array([r["meanvar|exact"]["BIC"][2] for r in res])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax = axes[0]
    ax.scatter(rho, oc, s=30, color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    ax.axhline(3.0, color=ORANGE, linestyle="--", linewidth=1.3, label="BIC (c = 3)")
    for r, x, y in zip(res, rho, oc, strict=True):
        if r["name"] in ("nile", "well_log", "us_population", "bank", "jfk_passengers", "run_log"):
            ax.annotate(r["name"], (x, y), textcoords="offset points", xytext=(5, 3), fontsize=7.5, color=INK2)
    ax.set_yscale("log")
    ax.set_xlabel("lag-1 autocorrelation of the residuals around the annotators' segments")
    ax.set_ylabel("best penalty multiplier c for the series")
    ax.set_title("Autocorrelated noise needs a larger penalty", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    grid(ax)
    ax = axes[1]
    ax.scatter(ann + 1, bic + 1, s=30, color=ORANGE, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    lim = (0.8, max(bic.max(), ann.max()) * 1.6 + 1)
    ax.plot(lim, lim, color=INK2, linestyle="--", linewidth=1.2, label="as many as the annotators")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("changes marked by the median annotator, plus 1")
    ax.set_ylabel("changes found with BIC, plus 1")
    ax.set_title("BIC finds more changes than the annotators", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    grid(ax)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(
        fig,
        "Change in mean and variance, exact search, 27 series. Best c: the middle of the grid penalties with the "
        "highest F1 for that series.",
    )
    fig.savefig(out / "fig4_why.png", dpi=170)
    plt.close(fig)


def fig5_simulation(sims: list[dict], cfg: dict, out: Path) -> None:
    gs = np.array(cfg["grid_sim"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    titles = {"iid": "Independent Gaussian noise", "ar1": f"AR(1) noise, phi = {A.SIM_PHI}", "t3": "Student t3 noise"}
    for ax, noise in zip(axes, A.SIM_NOISES, strict=True):
        rs = [x for x in sims if x["noise"] == noise]
        k = np.array([x["grid"] for x in rs], dtype=float)[:, :, 0]
        ax.fill_between(gs, np.percentile(k, 25, axis=0) + 1, np.percentile(k, 75, axis=0) + 1, color=GRID)
        ax.plot(gs, np.median(k, axis=0) + 1, color=INK, linewidth=1.6, label="median, with quartiles")
        ax.axhline(A.SIM_CHANGES + 1, color=INK2, linestyle="--", linewidth=1.1, label=f"the true {A.SIM_CHANGES}")
        for rule in A.RULES:
            kk = np.median([x[rule][0] for x in rs]) + 1
            c = A.rule_penalty(rule, 1, A.SIM_N) / math.log(A.SIM_N)
            ax.plot(c, kk, "o", color=RULE_COLOUR[rule], markersize=8, markeredgecolor=SURFACE, label=rule)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titles[noise], fontsize=10, loc="left")
        ax.set_xlabel("penalty multiplier c")
        grid(ax)
    axes[0].set_ylabel("changes found, plus 1")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note(
        fig,
        f"{len(sims) // 3} simulated series per panel: {A.SIM_N} points, {A.SIM_CHANGES} changes in mean of 1 to 2 "
        "noise SDs, noise of unit variance. Change-in-mean cost with the robust noise scale, exact search.",
    )
    fig.savefig(out / "fig5_simulation.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    r = json.loads((src / "results.json").read_text())
    fig1_examples(r["series"], r["cfg"], out)
    fig2_penalty_curves(r["series"], r["cfg"], out)
    fig3_search_vs_penalty(r["series"], out)
    fig4_why(r["series"], r["cfg"], out)
    fig5_simulation(r["sims"], r["cfg"], out)


if __name__ == "__main__":
    main()
