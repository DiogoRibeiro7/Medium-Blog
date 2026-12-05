"""The six figures of the article, from results/ (run analysis.py first).

python figures.py            # from results/
python figures.py --quick    # from results/quick/, written to figures/quick/
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_STEPS = ("#c5ddf7", "#6fa9ea", "#1a5fb4")  # one hue, light to dark, for the size of the planted effect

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


def fig1_funnel(real: dict, out: Path) -> None:
    beta, se = np.array(real["beta"], dtype=float), np.array(real["se"], dtype=float)
    overall = np.array(real["overall"])[:, 0]
    gap = beta - overall[None, :]
    one = np.array([len(c["families"]) == 1 for c in real["cells"]])
    ok = ~np.isnan(gap)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    s = np.linspace(0, np.nanmax(se) * 1.05, 50)
    ax.fill_between(s, -1.96 * s, 1.96 * s, color=GRID, linewidth=0, label="±1.96 standard errors (roughly)")
    two_ok = ok & ~one[:, None]
    one_ok = ok & one[:, None]
    ax.scatter(se[two_ok], gap[two_ok], s=9, color=MUTED, alpha=0.55, linewidth=0, label="two-way subgroups")
    ax.scatter(se[one_ok], gap[one_ok], s=20, color=BLUE, edgecolor=SURFACE, linewidth=0.6, label="one-way subgroups")
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xlim(0, s[-1])
    ax.set_xlabel("standard error of the subgroup effect (SD)")
    ax.set_ylabel("subgroup effect minus all-student effect (SD)")
    ax.set_title("Every subgroup effect, against its precision", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    grid(ax)
    ax = axes[1]
    t = np.array(real["t"], dtype=float)
    t = t[~np.isnan(t)]
    bins = np.linspace(-4.5, 4.5, 37)
    ax.hist(t, bins=bins, density=True, color=BLUE, alpha=0.75, edgecolor=SURFACE, label="observed")
    xx = np.linspace(-4.5, 4.5, 200)
    ax.plot(xx, stats.norm.pdf(xx), color=INK, linewidth=1.8, label="standard normal")
    ax.set_xlabel("t statistic: subgroup's effect minus the rest's")
    ax.set_ylabel("density")
    ax.set_title(f"The {t.size:,} differences, standardised", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    grid(ax, "y")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(
        fig,
        f"{int(ok.sum())} effects of a small class: {len(real['cells'])} subgroups of the {real['n']} kindergarten "
        "entrants of Project STAR, eight test scores. Effects in control-group SDs, school fixed effects,",
        0.035,
    )
    note(fig, "standard errors clustered by school. Data: Achilles et al. (2008), via the AER package.")
    fig.savefig(out / "fig1_funnel.png", dpi=170)
    plt.close(fig)


def fig2_pvalues(real: dict, perms: list[dict], out: Path) -> None:
    p = np.array(real["p"], dtype=float)
    p = p[~np.isnan(p)]
    obs = np.histogram(p, bins=20, range=(0, 1))[0]
    hist = np.array([x["p_hist"] for x in perms])
    lo, mid, hi = (np.percentile(hist, q, axis=0) for q in (5, 50, 95))
    edges = np.linspace(0, 1, 21)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.fill_between(
        np.repeat(edges, 2)[1:-1],
        np.repeat(lo, 2),
        np.repeat(hi, 2),
        color=GRID,
        linewidth=0,
        zorder=1,
        label="no differences: 5th to 95th percentile",
    )
    ax.bar(centres, obs, width=0.03, color=BLUE, zorder=2, label="real assignment")
    ax.step(
        edges, np.r_[mid, mid[-1]], where="post", color=INK, linewidth=1.3, zorder=3, label="no differences: median"
    )
    ax.set_ylim(0, max(hi.max(), obs.max()) * 1.25)
    ax.set_xlim(0, 1)
    ax.set_xlabel("p-value of the difference between a subgroup's effect and the rest's")
    ax.set_ylabel("interaction tests per bin of 0.05")
    ax.set_title(
        f"{p.size:,} interaction p-values, and what {len(perms):,} searches with no differences produce",
        fontsize=10.5,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    grid(ax, "y")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(
        fig,
        "No differences: the classrooms that were small are relabelled at random within each school and every score "
        "is given the all-student effect, then",
        0.035,
    )
    note(fig, "the same search is run again. Interaction tests: cluster-robust by school.")
    fig.savefig(out / "fig2_pvalues.png", dpi=170)
    plt.close(fig)


def fig3_null_world(real: dict, perms: list[dict], out: Path) -> None:
    p = np.array(real["p"], dtype=float)
    n_tests = int((~np.isnan(p)).sum())
    obs_naive = int(np.nansum(p < 0.05))
    obs_mt = float(np.nanmax(np.abs(np.array(real["t"], dtype=float))))
    naive = np.array([x["naive"] for x in perms])
    mt = np.array([x["max_abs_t"] for x in perms])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax = axes[0]
    ax.hist(naive, bins=30, color=MUTED, alpha=0.6, edgecolor=SURFACE)
    ax.axvline(0.05 * n_tests, color=INK, linestyle="--", linewidth=1.3, label=f"5% of {n_tests:,} tests")
    ax.axvline(obs_naive, color=ORANGE, linewidth=2.2, label=f"real assignment: {obs_naive}")
    ax.set_xlabel("interaction tests with p < 0.05 in one search")
    ax.set_ylabel("searches with no differences")
    ax.set_title("How many differences reach p < 0.05", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8)
    grid(ax, "y")
    ax = axes[1]
    ax.hist(mt, bins=30, color=MUTED, alpha=0.6, edgecolor=SURFACE)
    ax.axvline(np.percentile(mt, 95), color=INK, linestyle="--", linewidth=1.3, label="95th percentile")
    ax.axvline(obs_mt, color=ORANGE, linewidth=2.2, label=f"real assignment: {obs_mt:.2f}")
    ax.set_xlabel("largest |t| among the interaction tests of one search")
    ax.set_ylabel("searches with no differences")
    ax.set_title("How striking the best-looking subgroup is", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8)
    grid(ax, "y")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, f"Grey: {len(perms):,} searches after relabelling which classrooms were small, within each school.")
    fig.savefig(out / "fig3_null_world.png", dpi=170)
    plt.close(fig)


def fig4_split(splits: list[dict], out: Path) -> None:
    picks = [pk for s in splits for pk in s["picks"]]
    a, ash, b = (np.array([pk[k] for pk in picks]) for k in ("a", "a_shrunk", "b"))
    oa, ob = (np.array([pk[k] for pk in picks]) for k in ("overall_a", "overall_b"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.scatter(a - oa, b - ob, s=5, color=BLUE, alpha=0.12, linewidth=0)
    xlim = (0, float(np.percentile(a - oa, 99.5)))
    ylim = (float(np.percentile(b - ob, 0.5)), float(np.percentile(b - ob, 99.5)))
    ax.plot(xlim, xlim, color=INK2, linestyle="--", linewidth=1.2, label="the same in both halves")
    ax.axhline(0, color=INK, linewidth=1)
    ax.plot(np.mean(a - oa), np.mean(b - ob), "o", color=ORANGE, markersize=9, markeredgecolor=SURFACE, label="mean")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("half A: subgroup effect minus all-student effect (SD)")
    ax.set_ylabel("half B: the same subgroup (SD)")
    ax.set_title(f"The top {A.TOP_PICKS} subgroups per outcome, found in one half", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    grid(ax)
    ax = axes[1]
    labels = [
        "half A, as estimated",
        "half A, shrunk",
        "half B, measured",
        "half B, all students",
    ]
    values = [a.mean(), ash.mean(), b.mean(), ob.mean()]
    colours = [MUTED, AQUA, BLUE, INK2]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colours, height=0.6)
    for yy, v in zip(y, values, strict=True):
        ax.text(v + 0.01, yy, f"{v:+.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xlabel("mean effect on the picked subgroups (SD)")
    ax.set_title("What the picks were worth", fontsize=10.5, loc="left")
    grid(ax, "x")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(
        fig,
        f"{len(splits)} random splits of the 79 schools into two halves. In half A, the {A.TOP_PICKS} subgroups with "
        "the largest effect on each of the eight scores are picked,",
        0.035,
    )
    note(
        fig,
        "then measured in half B. Shrunk: empirical Bayes (DerSimonian-Laird) within half A. Left: the middle 99% of "
        "each axis is shown.",
    )
    fig.savefig(out / "fig4_split.png", dpi=170)
    plt.close(fig)


def fig5_krueger(real: dict, perms: list[dict], out: Path) -> None:
    d, se = np.array(real["d"], dtype=float), np.array(real["d_se"], dtype=float)
    kd = np.array([x["krueger_d"] for x in perms])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    y = np.arange(len(A.OUTCOMES))[::-1]
    for r, (ax, i) in enumerate(zip(axes, real["krueger"], strict=True)):
        lo, hi = np.percentile(kd[:, r, :], 2.5, axis=0), np.percentile(kd[:, r, :], 97.5, axis=0)
        for yy, a_, b_ in zip(y, lo, hi, strict=True):
            ax.fill_between([a_, b_], yy - 0.3, yy + 0.3, color=GRID, linewidth=0)
        ax.errorbar(d[i], y, xerr=1.96 * se[i], fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=0)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(
            f"{real['cells'][i]['label'].capitalize()} students: average {np.mean(d[i]):+.3f}",
            fontsize=10.5,
            loc="left",
        )
        ax.set_xlabel("effect in the subgroup minus effect in the rest (SD)")
        grid(ax, "x")
    axes[0].set_yticks(y, [A.OUTCOME_NAMES[o] for o in A.OUTCOMES])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(
        fig,
        "Blue: estimate with ±1.96 cluster-robust standard errors. Grey: middle 95% of the same difference in "
        f"{len(perms):,} relabellings with no differences.",
        0.035,
    )
    note(fig, "The two subgroups Krueger (1999) reported larger effects for, tested here as pre-specified hypotheses.")
    fig.savefig(out / "fig5_krueger.png", dpi=170)
    plt.close(fig)


def fig6_power(perms: list[dict], power: list[dict], out: Path) -> None:
    labels, deltas, table = A.power_table(perms, power)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(labels))
    width = 0.26
    for k, dl in enumerate(deltas):
        name = "no difference (false alarms)" if dl == 0 else f"planted difference {dl:.2f} SD"
        bars = ax.bar(x + (k - 1) * width, table[:, k], width=width * 0.92, color=BLUE_STEPS[k], label=name)
        for bar, v in zip(bars, table[:, k], strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0.05, color=INK2, linestyle="--", linewidth=1)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("share of runs that flag\nstudents on free lunch")
    ax.set_title("Finding a difference that is there, and one that is not", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    ax.set_yticks(np.linspace(0, 1, 6))
    grid(ax, "y")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    note(
        fig,
        "Constant-effect worlds (classrooms relabelled within school) with an extra effect of a small class added for "
        "students on free lunch, on all eight scores.",
        0.035,
    )
    note(fig, "Dashed line: 5%. The average test's threshold is the 95th percentile of the average in the null runs.")
    fig.savefig(out / "fig6_power.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((src / "results.json").read_text())
    fig1_funnel(res["real"], out)
    fig2_pvalues(res["real"], res["perms"], out)
    fig3_null_world(res["real"], res["perms"], out)
    fig4_split(res["splits"], out)
    fig5_krueger(res["real"], res["perms"], out)
    fig6_power(res["perms"], res["power"], out)


if __name__ == "__main__":
    main()
