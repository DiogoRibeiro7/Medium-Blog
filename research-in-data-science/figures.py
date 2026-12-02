"""The eight figures of the article.

    python breaks_numbers.py > output.txt   # writes results/summary.json and results/example.npz
    python figures.py                       # figures/fig1 ... fig8

Figures 1-3 and 8 are diagrams of the argument; figures 4-7 come from the simulation. Colours
follow a validated categorical order (blue, orange, aqua) and one-hue sequential ramps; series
identity is always carried by a label as well as a colour.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import breaks_core as B  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "figures"

INK = "#191919"
INK2 = "#666666"
HAIR = "#d9d9d9"
PANEL = "#f4f4f4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#ffffff", "#fde2d3", "#fbc3a5", "#f89d72", "#f47230", "#d9561a", "#a8400f"]
SHORT = {
    "naive": "Naive",
    "mean": "Hist. mean",
    "ar_expanding": "AR(1)\nexpanding",
    "ar_rolling": "AR(1)\nrolling (40)",
    "ses": "Exp.\nsmoothing",
    "ar_break": "AR(1) after\nbreak test",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": HAIR,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def box(ax, x, y, w, h, text, *, fc="white", ec=INK2, size=10.5, weight="normal", color=INK, lw=1.0):
    ax.add_patch(
        FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=lw)
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight=weight, color=color, linespacing=1.25)


def arrow(ax, p, q, *, color=INK2, rad=0.0, lw=1.2, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"
        )
    )


# --------------------------------------------------------------------------------------------
# Figure 1: from a question to a claim
# --------------------------------------------------------------------------------------------


def fig1() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(-0.08, 1.04)
    ax.set_ylim(0.05, 0.98)
    ax.axis("off")
    top = [
        ("Question", "what would count\nas an answer?"),
        ("What is known", "prior results,\nrival explanations"),
        ("Design and\nassumptions", "what must be true\nfor the data to speak"),
        ("Data", "how they were made,\nwhat they can carry"),
    ]
    bottom = [
        ("Claim and\nits scope", "what is licensed,\nand what is not"),
        ("Evidence and\nuncertainty", "estimates, intervals,\nrivals ruled out"),
        ("Analysis", "methods chosen\nfor the question"),
    ]
    fails_top = [
        "wrong type of\nquestion",
        "rediscovery, or a\nknown result ignored",
        "assumptions left\nimplicit",
        "data that cannot\ncarry the question",
    ]
    fails_bottom = [
        "claim wider than\nthe evidence",
        "a number with no\nuncertainty or rival",
        "method chosen\nbefore the question",
    ]
    xs = [0.12, 0.37, 0.62, 0.87]
    w, h = 0.2, 0.15
    yt, yb = 0.75, 0.30
    for (title, sub), x, f in zip(top, xs, fails_top, strict=True):
        box(ax, x, yt, w, h, title, fc="#eef5fd", ec=BLUE, weight="bold")
        ax.text(x, yt + h / 2 + 0.035, sub, ha="center", va="bottom", fontsize=8.8, color=INK2, style="italic")
        ax.text(x, yt - h / 2 - 0.03, "fails: " + f, ha="center", va="top", fontsize=8.3, color="#a8400f")
    for (title, sub), x in zip(bottom, [0.12, 0.37, 0.87], strict=True):
        box(ax, x, yb, w, h, title, fc="#eef5fd", ec=BLUE, weight="bold")
        ax.text(x, yb - h / 2 - 0.03, sub, ha="center", va="top", fontsize=8.8, color=INK2, style="italic")
    # the analysis box sits under Data; "fails" notes for the bottom row go above the boxes
    for x, f in zip([0.12, 0.37, 0.87], fails_bottom, strict=True):
        ax.text(x, yb + h / 2 + 0.03, "fails: " + f, ha="center", va="bottom", fontsize=8.3, color="#a8400f")
    for a, b in zip(xs[:-1], xs[1:], strict=True):
        arrow(ax, (a + w / 2 + 0.005, yt), (b - w / 2 - 0.005, yt))
    ax.plot([0.87 + w / 2, 1.0, 1.0], [yt, yt, yb + 0.03], color=INK2, lw=1.2)
    arrow(ax, (1.0, yb + 0.03), (0.87 + w / 2 + 0.004, yb), rad=-0.4)
    arrow(ax, (0.87 - w / 2 - 0.005, yb), (0.37 + w / 2 + 0.005, yb))
    arrow(ax, (0.37 - w / 2 - 0.005, yb), (0.12 + w / 2 + 0.005, yb))
    ax.plot([0.12 - w / 2, -0.03, -0.03], [yb, yb, yt - 0.03], color=BLUE, lw=1.5)
    arrow(ax, (-0.03, yt - 0.03), (0.12 - w / 2 - 0.004, yt), rad=-0.4, color=BLUE, lw=1.5)
    ax.text(-0.05, (yt + yb) / 2, "a sharper question", ha="center", va="center", fontsize=8.8, color=BLUE, rotation=90)
    ax.text(
        0.62,
        0.185,
        "the computation\nproduces a result;\nthe whole loop\nproduces knowledge",
        ha="center",
        va="center",
        fontsize=9,
        color=INK,
        linespacing=1.25,
        weight="bold",
    )
    save(fig, "fig1_question_to_claim")


# --------------------------------------------------------------------------------------------
# Figure 2: overlapping activities, not a hierarchy
# --------------------------------------------------------------------------------------------


def fig2() -> None:
    fields = ["Mathe-\nmatics", "Statistics", "Econo-\nmetrics &\ncausal inf.", "Machine\nlearning", "Data\nscience",
              "Analytics\n& BI", "Data\nengineering"]  # fmt: skip
    claims = [
        "A property holds (proof)",
        "A population quantity, with uncertainty",
        "An effect, under stated assumptions",
        "Accuracy on unseen cases",
        "The data measure what they claim to",
        "What happened, correctly counted",
        "Which action to take",
    ]
    # 3 central, 2 common, 1 occasional, 0 rare: the author's reading, not a survey
    m = np.array(
        [
            [3, 2, 1, 1, 0, 0, 0],
            [1, 3, 3, 1, 2, 1, 0],
            [0, 2, 3, 1, 2, 1, 0],
            [1, 2, 2, 3, 3, 1, 0],
            [0, 2, 1, 1, 2, 2, 3],
            [0, 2, 1, 0, 2, 3, 1],
            [1, 2, 2, 1, 3, 3, 1],
        ]
    )
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE_RAMP[2], BLUE_RAMP[4], BLUE_RAMP[6]], N=4)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.imshow(m, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    for i in range(m.shape[0] + 1):
        ax.axhline(i - 0.5, color="white", lw=2.5)
    for j in range(m.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", lw=2.5)
    word = {0: "", 1: "occasional", 2: "common", 3: "central"}
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, word[int(m[i, j])], ha="center", va="center", fontsize=8.2,
                    color="white" if m[i, j] == 3 else INK)  # fmt: skip
    ax.set_xticks(range(len(fields)), fields, fontsize=9.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(claims)), claims, fontsize=9.6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Kind of claim the work is built to support, by field", pad=56)
    ax.text(0, -0.03, "The author's reading of where each kind of claim is routine; blank means rare. Not a "
            "measurement.\nA field is defined by its mix of rows, and no column owns the word research.",
            transform=ax.transAxes, fontsize=8.6, color=INK2, va="top")  # fmt: skip
    save(fig, "fig2_overlapping_fields")


# --------------------------------------------------------------------------------------------
# Figure 3: four kinds of question about the same sales data
# --------------------------------------------------------------------------------------------


def fig3() -> None:
    cols = [
        (
            "Descriptive",
            "How much did sales\nfall in Q3,\nby region?",
            "correct counts,\nstable definitions,\nfull coverage",
            "a definition or\nthe coverage changed\nunnoticed",
            "a statement about\nwhat happened",
        ),
        (
            "Predictive",
            "What will sales\nbe next quarter?",
            "error on periods\nthe model never saw,\nlike the future",
            "the future is not\nlike the test period\n(breaks, leakage)",
            "an expected\naccuracy,\nnot a reason",
        ),
        (
            "Causal",
            "Did the campaign\nraise sales?",
            "a comparison that\nrules out rival\nexplanations",
            "seasonality or\nselection mistaken\nfor an effect",
            "an effect, under\nstated assumptions",
        ),
        (
            "Methodological",
            "When does a\nforecasting method\nstay reliable\nafter a break?",
            "proof, or simulation\nwith known truth,\nplus checks",
            "the simulated world\ndoes not resemble\npractice",
            "a statement about\na method, under\nconditions",
        ),
    ]
    rows = ["Question", "Evidence\nthat counts", "Typical\nfailure", "What the\nanswer\nlicenses"]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x0, cw = 0.165, 0.2085
    ys = [0.74, 0.53, 0.32, 0.11]
    for i, (name, *cells) in enumerate(cols):
        x = x0 + cw * i + cw / 2
        ax.add_patch(FancyBboxPatch((x - cw / 2 + 0.006, 0.0), cw - 0.012, 0.95,
                                    boxstyle="round,pad=0,rounding_size=0.015", fc=PANEL, ec="none"))  # fmt: skip
        ax.text(x, 0.905, name, ha="center", va="center", fontsize=10.2, weight="bold",
                color=BLUE if i == 3 else INK)  # fmt: skip
        for y, c in zip(ys, cells, strict=True):
            ax.text(x, y, c, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.25)
    for y, r in zip(ys, rows, strict=True):
        ax.text(0.0, y, r, ha="left", va="center", fontsize=9.4, color=INK2, weight="bold", linespacing=1.2)
    for y in (0.635, 0.425, 0.215):
        ax.plot([x0, 1.0], [y, y], color="white", lw=2.5)
    ax.text(0.0, 0.905, "Same data,\nfour questions", fontsize=9.4, color=INK2, va="center")
    save(fig, "fig3_question_types")


# --------------------------------------------------------------------------------------------
# Figure 4: the experimental design
# --------------------------------------------------------------------------------------------


def fig4() -> None:
    d = B.Design()
    sc = {s.key: s for s in B.main_scenarios()}
    idx = {s.key: i for i, s in enumerate(B.main_scenarios())}
    t = np.arange(d.n_obs)
    fig = plt.figure(figsize=(8.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.55, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    s = sc["mean2_220"]
    p = B.simulate(s, d, 1, B.seed_for(0, idx[s.key]))
    ax.axvspan(d.first_origin + 0.5, d.n_obs - 0.5, color=PANEL, lw=0)
    ax.plot(t, p.y[0], color=BLUE, lw=1.1, label="one replication: level shift of 2 at index 220")
    ax.plot(t, p.mu, color=INK, lw=1.6, label="true level")
    for tau, lab in ((120, "old break\n(index 120)"), (220, "recent\n(220)"), (270, "in the window\n(270)")):
        ax.axvline(tau, color=ORANGE, lw=1.0, ymax=0.76)
        ax.text(tau, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5,
                color="#a8400f")  # fmt: skip
    ax.fill_between([], [], color=PANEL, label="the 60 forecast targets (origins 240-299)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.6, ncol=2)
    ax.set_xlim(0, d.n_obs - 1)
    ax.set_ylim(-4.2, 9.2)
    ax.set_yticks([-2.5, 0, 2.5, 5])
    ax.set_title("A. Where the breaks fall relative to the forecasts", pad=34)
    ax.set_xlabel("time index")
    ax.grid(axis="y", color=HAIR, lw=0.6)
    for k, (key, title) in enumerate(
        (("var_220", "B. Variance x4 at 220"), ("phi_220", "C. Persistence 0.6 to 0.9 at 220"))
    ):
        a = fig.add_subplot(gs[1, k])
        s = sc[key]
        p = B.simulate(s, d, 1, B.seed_for(0, idx[key]))
        a.axvspan(d.first_origin + 0.5, d.n_obs - 0.5, color=PANEL, lw=0)
        a.plot(t, p.y[0], color=BLUE, lw=1.0)
        a.axvline(220, color=ORANGE, lw=1.0)
        a.set_title(title)
        a.set_xlim(0, d.n_obs - 1)
        a.set_ylim(-8, 8)
        a.grid(axis="y", color=HAIR, lw=0.6)
        a.set_xlabel("time index")
    fig.text(0.01, -0.03, "Each of 13 scenarios is simulated 2,000 times (AR(1) around a level, phi = 0.6 before any "
             "break). Six methods are re-estimated\nat every origin with data up to that origin only and compared "
             "with the oracle that knows the process.", fontsize=8.6, color=INK2)  # fmt: skip
    save(fig, "fig4_design")


# --------------------------------------------------------------------------------------------
# Figure 5: accuracy (relative MSFE) and calibration (coverage)
# --------------------------------------------------------------------------------------------


def fig5(summary: dict) -> None:
    main = summary["main"]
    labels = [r["label"] for r in main]
    meth = list(B.METHODS)
    excess = np.array([[100 * (r["rel"][m][0] - 1) for m in meth] for r in main])
    best = [meth.index(r["best"]) for r in main]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP[:7])
    shown = np.minimum(excess, 40)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=40, aspect="auto")
    for i in range(excess.shape[0]):
        for j in range(excess.shape[1]):
            v = excess[i, j]
            txt = f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, color="white" if shown[i, j] > 24 else INK,
                    weight="bold" if j == best[i] else "normal")  # fmt: skip
        ax.add_patch(plt.Rectangle((best[i] - 0.47, i - 0.43), 0.94, 0.86, fill=False, ec=ORANGE, lw=1.8))
    for i in range(excess.shape[0] + 1):
        ax.axhline(i - 0.5, color="white", lw=2)
    for j in range(excess.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", lw=2)
    ax.set_xticks(range(len(meth)), [SHORT[m] for m in meth], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels, fontsize=9.4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Extra forecast error over the oracle, % of its MSFE (lower is better)", pad=48)
    hw = [100 * (r["rel"][m][2] - r["rel"][m][1]) / 2 for r in main for m in meth if m != "mean"]
    ax.text(0, -0.03, "Orange outline: lowest expected error in the scenario. Colour is capped at 40%; the numbers are "
            f"not. All 60 targets,\n2,000 replications per scenario. 95% bootstrap half-widths: {min(hw):.1f}-"
            f"{max(hw):.1f} points (historical mean wider; all in output.txt).", transform=ax.transAxes,
            fontsize=8.5, color=INK2, va="top")  # fmt: skip
    save(fig, "fig5_accuracy")


def fig7(summary: dict) -> None:
    main = {r["key"]: r for r in summary["main"]}
    keys = ["none", "mean0.5_220", "mean1_220", "mean2_220", "mean1_270", "mean2_270", "var_220", "var_270", "phi_220"]
    show = [("ar_expanding", "AR(1), expanding", BLUE), ("ar_rolling", "AR(1), rolling (40)", ORANGE),
            ("naive", "Naive", AQUA)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y = np.arange(len(keys))[::-1]
    ax.axvline(90, color=INK, lw=1.0)
    ax.text(90.4, -0.75, "nominal 90%", fontsize=8.6, color=INK, va="bottom")
    for k, (m, lab, c) in enumerate(show):
        cov = np.array([100 * main[key]["coverage_post"][m] for key in keys])
        ax.scatter(cov, y + (k - 1) * 0.22, s=46, color=c, edgecolor="white", lw=1.2, zorder=3, label=lab)
    ax.set_yticks(y, [main[key]["label"] for key in keys], fontsize=9.4)
    ax.set_xlim(58, 96)
    ax.set_xlabel("share of outcomes inside the interval (%)")
    ax.grid(axis="x", color=HAIR, lw=0.6)
    ax.set_ylim(-0.9, len(keys) - 0.4)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Coverage of nominal 90% intervals at targets after the break")
    save(fig, "fig7_coverage")


def fig6(summary: dict) -> None:
    ex = np.load(RESULTS / "example.npz")
    ratio, keys = ex["ratio"], list(ex["keys"])
    main = {r["key"]: r for r in summary["main"]}
    panels = [("none", "No break"), ("mean1_220", "Level shift 1, recent"), ("mean2_220", "Level shift 2, recent")]
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.6), sharex=True)
    bins = np.linspace(0.55, 1.25, 71)
    for a, (key, title) in zip(axes, panels, strict=True):
        r = ratio[keys.index(key)]
        a.hist(np.clip(r, bins[0], bins[-1]), bins=bins, color=BLUE, edgecolor="white", lw=0.6)
        a.axvline(1.0, color=INK, lw=1.0)
        pop = main[key]["rel"]["ar_rolling"][0] / main[key]["rel"]["ar_expanding"][0]
        a.axvline(pop, color=ORANGE, lw=1.8)
        win = float(np.mean(r < 1))
        a.set_title(f"{title}: rolling has the lower error in {100 * win:.0f}% of single backtests", fontsize=10.5)
        a.text(pop - 0.006, 0.93, f"ratio of expected\nerrors {pop:.3f}", transform=a.get_xaxis_transform(),
               fontsize=8.6, color="#a8400f", va="top", ha="right",
               bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))  # fmt: skip
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        if key == "mean1_220":
            r0 = r[0]
            a.annotate(f"replication 0\n(ratio {r0:.3f})", xy=(r0, 0.02), xycoords=a.get_xaxis_transform(),
                       xytext=(r0 + 0.07, 0.6), textcoords=a.get_xaxis_transform(), fontsize=8.6, color=INK,
                       arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))  # fmt: skip
    axes[-1].set_xlabel("MSFE of the rolling AR(1) / MSFE of the expanding AR(1), one 60-step backtest "
                        "(left of 1: rolling wins)")  # fmt: skip
    fig.text(0.01, -0.045, "Each histogram holds 2,000 backtests of the same process; the orange line is the ratio of "
             "the two methods'\nexpected errors over all replications, the quantity a research claim is about.",
             fontsize=8.5, color=INK2)  # fmt: skip
    fig.tight_layout()
    save(fig, "fig6_single_backtests")


# --------------------------------------------------------------------------------------------
# Figure 8: the research lifecycle, as this study ran
# --------------------------------------------------------------------------------------------


def fig8() -> None:
    nodes = [
        ("Question and prior\nknowledge",
         "How reliable are six common methods after a break? Window choice under\n"
         "breaks is a bias-variance trade-off in the literature; that sets the expectations."),
        ("Design fixed in advance", "DESIGN.md: four competing hypotheses, 13 scenarios, estimands and\nperformance "
         "measures, committed before any result existed."),
        ("Data with a known truth", "2,000 replications per scenario, one seed scheme; the first 100 of each\n"
         "scenario registered as a dataset with SHA-256 checksums."),
        ("Checks against theory", "Naive 1.249 against 1.25; historical mean 1.574 against 1.5625; break-test\nsize "
         "4.3% and 5.3%. Had these failed, nothing else would be reported."),
        ("Results, negative too", "H1 and H2 rejected; the break test helps only for large, old breaks;\n"
         "selection by one backtest is unreliable but cheap."),
        ("Changes after\nthe first run", "A Diebold-Mariano test added, and listed as an addition in DESIGN.md,\nnot "
         "presented as if it had been planned."),
        ("Reproduction", "CI reruns the tests and the whole study and fails if output.txt changes;\nthe data bytes "
         "are pinned in the registry."),
        ("New questions", "Monitoring tests for breaks at the edge of the sample, real series,\nmulti-step horizons, "
         "forecast combinations across windows."),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.6, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(nodes)
    ys = [0.94 - k * 0.124 for k in range(n)]
    bx, bw, bh = 0.305, 0.27, 0.07
    for k, ((title, note), y) in enumerate(zip(nodes, ys, strict=True)):
        box(ax, bx, y, bw, bh, title, fc="#eef5fd", ec=BLUE, weight="bold", size=9.2)
        ax.text(bx + bw / 2 + 0.02, y, note, ha="left", va="center", fontsize=8.0, color=INK2, linespacing=1.3)
        if k < n - 1:
            arrow(ax, (bx, y - bh / 2 - 0.004), (bx, ys[k + 1] + bh / 2 + 0.004))
    # back to the start: a new question
    xl = bx - bw / 2 - 0.11
    ax.plot([bx - bw / 2, xl, xl], [ys[-1], ys[-1], ys[0]], color=BLUE, lw=1.6)
    arrow(ax, (xl, ys[0]), (bx - bw / 2 - 0.003, ys[0]), color=BLUE, lw=1.6)
    ax.text(xl - 0.015, (ys[0] + ys[-1]) / 2, "every answer opens a sharper question", rotation=90, ha="center",
            va="center", fontsize=8.6, color=BLUE)  # fmt: skip
    # a failed check goes back to the design
    xo = bx - bw / 2 - 0.05
    ax.plot([bx - bw / 2, xo, xo], [ys[3], ys[3], ys[1]], color=ORANGE, lw=1.6)
    arrow(ax, (xo, ys[1]), (bx - bw / 2 - 0.003, ys[1]), color=ORANGE, lw=1.6)
    ax.text(xo - 0.014, (ys[1] + ys[3]) / 2, "a failed check: back to the design", rotation=90, ha="center",
            va="center", fontsize=8.2, color="#a8400f")  # fmt: skip
    save(fig, "fig8_lifecycle")


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    fig1()
    fig2()
    fig3()
    fig4()
    fig5(summary)
    fig6(summary)
    fig7(summary)
    fig8()


if __name__ == "__main__":
    main()
