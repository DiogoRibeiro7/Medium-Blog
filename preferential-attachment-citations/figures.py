"""The seven figures of the article, from results/ (run analysis.py and polya_lundberg.py first).

python figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
NET_COLOURS = {"hep-ph": BLUE, "hep-th": ORANGE}
NET_NAMES = {"hep-ph": "HEP-PH", "hep-th": "HEP-TH"}
SCENARIO_COLOURS = dict(zip(A.SCENARIOS, (BLUE, ORANGE, AQUA, MAGENTA), strict=True))
MODEL_NAMES = {
    "uniform": "uniform (no information)",
    "degree": "degree only",
    "degree+age": "degree and age",
    "fitness+age": "fitness and age",
    "degree+fitness+age": "degree, fitness and age",
}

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

REAL = {r["network"]: r for r in json.loads((RESULTS / "real.json").read_text())}
SIMS = json.loads((RESULTS / "simulations.json").read_text())
PL = json.loads((RESULTS / "polya_lundberg.json").read_text())


def note(fig, text, y=0.012):
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------------


def fig1_two_processes():
    """Contagion and heterogeneity: the same count distribution and the same rich-get-richer increments."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    k = np.arange(len(PL["theory_pmf"]))
    w = 0.38
    a.bar(k - w / 2, PL["heterogeneity"]["pmf"], width=w, color=BLUE, label="fixed random rate (no attachment)")
    a.bar(k + w / 2, PL["contagion"]["pmf"], width=w, color=ORANGE, label="rate grows with count (attachment)")
    a.plot(k, PL["theory_pmf"], "o", color=INK, ms=4, label="negative binomial")
    a.set_xlabel(f"events by time {PL['t1']:g}")
    a.set_ylabel("share of paths")
    a.set_title("Distribution of the count", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8.5)
    grid(a, "y")
    b.plot(
        k,
        PL["heterogeneity"]["increment"],
        "o",
        color=BLUE,
        ms=7,
        mec=SURFACE,
        mew=1.5,
        label="fixed random rate (no attachment)",
    )
    b.plot(
        k,
        PL["contagion"]["increment"],
        "s",
        color=ORANGE,
        ms=6,
        mec=SURFACE,
        mew=1.5,
        label="rate grows with count (attachment)",
    )
    b.plot(k, PL["theory_increment"], color=INK, lw=1.2, label=f"(k + {PL['shape']:g}) x 5 / 6")
    b.set_xlabel(f"events by time {PL['t1']:g}")
    b.set_ylabel(f"mean events between {PL['t1']:g} and {PL['t2']:g}")
    b.set_title("What comes next, given the count so far", fontsize=10, loc="left")
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    grid(b)
    fig.suptitle("Two different mechanisms, one counting process", x=0.01, ha="left", fontsize=11)
    note(
        fig,
        f"{PL['n']:,} simulated paths per mechanism. Fixed rates drawn from a gamma distribution with shape "
        f"{PL['shape']:g} and rate {PL['rate']:g}, against a birth process with rate (k + 1) / (1 + t).",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig1_two_processes")


def fig2_in_degree():
    """Complementary cumulative distribution of citations received, with the Barabasi-Albert slope."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for net, r in REAL.items():
        deg = np.asarray(r["final_in_degree"])
        deg = deg[deg > 0]
        ks = np.unique(deg)
        ccdf = np.array([(deg >= x).mean() for x in ks])
        ax.loglog(
            ks, ccdf, color=NET_COLOURS[net], lw=2, label=f"{NET_NAMES[net]} ({len(r['final_in_degree']):,} papers)"
        )
    x = np.array([10, 1000])
    ax.loglog(x, 0.6 * (x / 10.0) ** -2.0, color=INK2, lw=1.2, ls="--")
    ax.text(
        12,
        0.6 * 1.2**-2.0 * 0.45,
        "slope -2, the Barabasi-Albert tail",
        fontsize=8.5,
        color=INK2,
        ha="left",
        va="top",
        rotation=-33,
        rotation_mode="anchor",
    )
    ax.set_xlabel("citations received, k")
    ax.set_ylabel("share of cited papers with at least k citations")
    ax.legend(frameon=False, fontsize=9)
    grid(ax)
    ax.set_title("Citations received by April 2003, papers cited at least once", fontsize=10, loc="left")
    note(fig, "Only citations to papers that appeared in an earlier month are counted.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig2_in_degree")


def fig3_textbook_kernels():
    """The attachment kernel measured on the arXiv networks, with and without age."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, net in zip(axes, REAL, strict=True):
        r = REAL[net]
        for model, col, mk in (("degree", MUTED, "o"), ("degree+age", NET_COLOURS[net], "s")):
            c = r["models"][model]["slope"]["curve"]
            kk, AA, ev = np.array(c["k"]), np.array(c["A"]), np.array(c["events"])
            use = ev >= A.MIN_EVENTS_FOR_SLOPE
            alpha = r["models"][model]["slope"]["alpha"]
            ax.loglog(
                kk[use] + 1,
                AA[use],
                mk,
                color=col,
                ms=6,
                mec=SURFACE,
                mew=1.2,
                label=f"{MODEL_NAMES[model]}: alpha {alpha:.2f}",
            )
        x = np.array([1, 1000])
        ax.loglog(x, x / 2.0, color=INK2, lw=1, ls="--")
        ax.text(500, 500 / 2.0 / 3.0, "alpha = 1", fontsize=8.5, color=INK2, ha="left", va="top")
        ax.set_title(NET_NAMES[net], fontsize=10, loc="left")
        ax.set_xlabel("citations already received + 1")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        grid(ax)
    axes[0].set_ylabel("attachment rate A(k), relative to k = 1")
    fig.suptitle(
        "The textbook measurement: attachment rate against citations already received", x=0.01, ha="left", fontsize=11
    )
    note(
        fig,
        "Each point is a degree bin with at least 100 citations. alpha is the slope of log A on log(k + 1) "
        "over those bins, weighted by citations.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig3_textbook_kernels")


def scenario_label(name):
    alpha, kind, param = A.SCENARIOS[name]
    fit = "no fitness" if kind == "none" else f"{kind} fitness"
    return f"{name}: true alpha {alpha:g}, {fit}"


def fig4_simulated_kernels():
    """The same measurement on simulated networks whose rule is known."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, model in zip(axes, ("degree", "degree+age"), strict=True):
        for sc in A.SCENARIOS:
            rs = [r for r in SIMS if r["scenario"] == sc]
            curves = [r["models"][model]["slope"]["curve"] for r in rs]
            n_bins = min(len(c["k"]) for c in curves)
            kk = np.mean([c["k"][:n_bins] for c in curves], axis=0)
            ev = np.min([c["events"][:n_bins] for c in curves], axis=0)
            logA = np.mean([np.log(c["A"][:n_bins]) for c in curves], axis=0)
            use = ev >= A.MIN_EVENTS_FOR_SLOPE
            alphas = [r["models"][model]["slope"]["alpha"] for r in rs]
            ax.loglog(
                kk[use] + 1,
                np.exp(logA[use]),
                "-o",
                color=SCENARIO_COLOURS[sc],
                ms=4,
                lw=1.6,
                label=f"{sc} (true {A.SCENARIOS[sc][0]:g}): {np.mean(alphas):.2f}",
            )
        x = np.array([1, 300])
        ax.loglog(x, x / 2.0, color=INK2, lw=1, ls="--")
        ax.set_title(f"measured with {MODEL_NAMES[model]}", fontsize=10, loc="left")
        ax.set_xlabel("citations already received + 1")
        ax.legend(frameon=False, fontsize=8, loc="upper left", title="scenario: mean measured alpha", title_fontsize=8)
        grid(ax)
    axes[0].set_ylabel("attachment rate A(k), relative to k = 1")
    fig.suptitle(
        "Simulated citation networks: the measured kernel rises whatever the true rule", x=0.01, ha="left", fontsize=11
    )
    note(
        fig,
        f"Mean of log A over {len(SIMS) // len(A.SCENARIOS)} networks per scenario. Dashed line: alpha = 1. "
        "Every scenario has the same aging, exp(-age / 30 months).",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig4_simulated_kernels")


def fig5_alpha_by_prior():
    """The exponent of the joint model depends on the fitness prior, and held-out data barely choose."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    key = "degree+fitness+age"
    for sc in A.SCENARIOS:
        rs = [r for r in SIMS if r["scenario"] == sc]
        ss = list(rs[0]["models"][key]["alpha_by_s"])
        x = np.array([float(s) for s in ss])
        al = np.mean([[r["models"][key]["alpha_by_s"][s] for s in ss] for r in rs], axis=0)
        sc_rel = np.mean(
            [[r["models"][key]["s_scores"][s] - max(r["models"][key]["s_scores"].values()) for s in ss] for r in rs],
            axis=0,
        )
        a.semilogx(x, al, "-o", color=SCENARIO_COLOURS[sc], ms=4, lw=1.4, label=f"{sc} (true {A.SCENARIOS[sc][0]:g})")
        b.semilogx(x, sc_rel, "-o", color=SCENARIO_COLOURS[sc], ms=4, lw=1.4)
    for net, r in REAL.items():
        rec = r["models"][key]
        ss = list(rec["alpha_by_s"])
        x = np.array([float(s) for s in ss])
        best = rec["heldout_per_citation"]
        a.semilogx(
            x,
            [rec["alpha_by_s"][s] for s in ss],
            marker="s",
            color=INK,
            ms=5,
            lw=2,
            ls="-" if net == "hep-ph" else ":",
            label=f"{NET_NAMES[net]}",
        )
        b.semilogx(
            x,
            [rec["s_scores"][s] - best for s in ss],
            marker="s",
            color=INK,
            ms=5,
            lw=2,
            ls="-" if net == "hep-ph" else ":",
        )
    for ax in (a, b):
        ax.set_xlabel("fitness prior s (small = fitness varies a lot)")
        grid(ax)
        ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 256], ["2", "4", "8", "16", "32", "64", "128", "256"])
        ax.minorticks_off()
    a.set_ylabel("estimated alpha")
    a.set_title("The exponent follows the prior", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    b.set_ylabel("held-out log-likelihood per citation, minus the best")
    b.set_title("The held-out months barely prefer one prior", fontsize=10, loc="left")
    fig.suptitle("Degree, fitness and age fitted together", x=0.01, ha="left", fontsize=11)
    note(fig, "Fits on all but the last 12 months, scored on the last 12. Simulations: mean over networks.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig5_alpha_by_prior")


def fig6_prediction():
    """How many papers each model effectively has to choose from when predicting the next citation."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    names = list(A.MODELS)
    y = np.arange(len(names))[::-1]
    for i, (net, r) in enumerate(REAL.items()):
        vals = [r["models"][m]["effective_candidates"] for m in names]
        ax.plot(
            vals,
            y + (0.12 if i == 0 else -0.12),
            "o",
            color=NET_COLOURS[net],
            ms=8,
            mec=SURFACE,
            mew=1.5,
            label=NET_NAMES[net],
        )
        for v, yy in zip(vals, y, strict=True):
            ax.text(v, yy + (0.12 if i == 0 else -0.12) + 0.17, f"{v:,.0f}", fontsize=7.5, color=INK, ha="center")
    ax.set_yticks(y, [MODEL_NAMES[m] for m in names])
    ax.set_xscale("log")
    ax.set_xlabel("effective number of candidate papers per held-out citation (lower is better)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    grid(ax, "x")
    ax.set_title("Predicting the citations of the last 12 months", fontsize=10, loc="left")
    note(fig, "exp(-mean log-likelihood per citation). Uniform equals the mean number of papers that could be cited.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig6_prediction")


def fig7_aging():
    """Aging kernel R(a) of the arXiv networks."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    lo = np.asarray(A.AGE_EDGES[:-1])
    hi = np.asarray(A.AGE_EDGES[1:])
    mid = np.where(hi > 10**6, lo + 12, (lo + hi - 1) / 2)
    for net, r in REAL.items():
        for model, ls in (("degree+age", "-"), ("degree+fitness+age", "--")):
            R = np.asarray(r["models"][model]["R"])
            ax.semilogy(
                mid[: len(R)],
                R,
                ls,
                color=NET_COLOURS[net],
                lw=1.8,
                marker="o",
                ms=3,
                label=f"{NET_NAMES[net]}, {MODEL_NAMES[model]}",
            )
    ax.set_xlabel("age of the cited paper, months")
    ax.set_ylabel("relative attachment rate R(a), age 1 = 1")
    ax.legend(frameon=False, fontsize=8.5)
    grid(ax)
    ax.set_title("Aging: the same citation count attracts less as the paper gets older", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "fig7_aging")


if __name__ == "__main__":
    fig1_two_processes()
    fig2_in_degree()
    fig3_textbook_kernels()
    fig4_simulated_kernels()
    fig5_alpha_by_prior()
    fig6_prediction()
    fig7_aging()
