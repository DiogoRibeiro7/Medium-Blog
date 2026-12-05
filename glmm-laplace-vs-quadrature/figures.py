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
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

METHOD_STYLE = {
    "laplace1": ("Laplace", BLUE, "o"),
    "aghq3": ("adaptive, 3 nodes", AQUA, "s"),
    "aghq7": ("adaptive, 7 nodes", YELLOW, "D"),
    "ghq10": ("non-adaptive, 10 nodes", MAGENTA, "v"),
    "aghq25": ("adaptive, 25 nodes", INK, "^"),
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


def note(fig, text: str, y: float = 0.012) -> None:
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig1_integrands(toenail: dict, out: Path) -> None:
    sc = toenail["single_cluster"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    titles = {
        "one_event": "Patient with one event in seven visits",
        "no_events": "Patient with no events in seven visits",
    }
    for ax, key in zip(axes, ("one_event", "no_events"), strict=True):
        rec = sc[key]
        b = np.array(rec["curve_b"])
        lg = np.array(rec["curve_log_g"])
        peak = lg.max()
        g = np.exp(lg - peak)
        mode, curv = rec["mode"], rec["curvature"]
        gauss = np.exp(-0.5 * curv * (b - mode) ** 2)
        ax.fill_between(b, g, color=GRID, linewidth=0)
        ax.plot(b, g, color=INK, linewidth=2, label="integrand (likelihood × prior)")
        ax.plot(b, gauss, color=BLUE, linewidth=2, linestyle="--", label="Laplace's Gaussian")
        a5, g5 = np.array(rec["aghq5_nodes"]), np.array(rec["ghq5_nodes"])
        ax.plot(
            a5,
            np.full_like(a5, -0.06),
            linestyle="none",
            marker="|",
            markersize=12,
            mew=2,
            color=ORANGE,
            label="adaptive nodes (5)",
        )
        ax.plot(
            g5,
            np.full_like(g5, -0.13),
            linestyle="none",
            marker="|",
            markersize=12,
            mew=2,
            color=AQUA,
            label="non-adaptive nodes (5)",
        )
        ax.set_xlim(-6 * sc["sigma"], 6 * sc["sigma"])
        ax.set_ylim(-0.2, 1.12)
        ax.set_xlabel("patient's random intercept b (log-odds)")
        ax.set_title(titles[key], fontsize=10.5, loc="left")
        grid(ax)
        err = abs(rec["rules"]["aghq"][0])
        ax.text(
            0.98,
            0.95,
            f"Laplace error in log L: {err:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK2,
        )
    axes[0].set_ylabel("height relative to the peak")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "The integral behind one patient's likelihood, toenail data at the reference estimates",
        x=0.01,
        ha="left",
        fontsize=11.5,
    )
    note(
        fig,
        f"σ = {sc['sigma']:.2f}. Curves scaled to peak 1. Ticks below zero: where 5-node rules evaluate the "
        "integrand. Source: toenail trial (De Backer et al. 1998), lme4.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "fig1_integrands.png", dpi=170)
    plt.close(fig)


def fig2_rules(toenail: dict, out: Path) -> None:
    sc = toenail["single_cluster"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    styles = {
        "aghq": ("adaptive Gauss–Hermite", ORANGE, "-"),
        "ghq": ("Gauss–Hermite on the prior", AQUA, "-"),
        "trapezoid": ("trapezoid on ±8σ", BLUE, "-"),
        "simpson": ("Simpson on ±8σ", MAGENTA, ":"),
    }
    floor = 1e-16
    for ax, key in zip(axes, ("one_event", "no_events"), strict=True):
        rec = sc[key]
        k = np.array(rec["evals"])
        for rule, (label, colour, ls) in styles.items():
            vals = np.array([np.nan if v is None else max(v, floor) for v in rec["rules"][rule]])
            ok = ~np.isnan(vals)
            ax.plot(k[ok], vals[ok], color=colour, linestyle=ls, linewidth=2, label=label)
        ax.plot(
            rec["mc_evals"],
            rec["mc_median_abs_error"],
            color=YELLOW,
            linewidth=2,
            label="Monte Carlo from the prior (median)",
        )
        ax.plot(
            [1],
            [max(rec["rules"]["aghq"][0], floor)],
            marker="o",
            color=BLUE,
            markersize=7,
            linestyle="none",
            label="Laplace (one adaptive node)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-16, 20)
        ax.set_xlabel("evaluations of the integrand")
        ax.set_title(f"{'One event' if key == 'one_event' else 'No events'} in seven visits", fontsize=10.5, loc="left")
        grid(ax)
    axes[0].set_ylabel("absolute error in log L (log scale)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(
        "Error against cost for five integration rules on the two integrals of Figure 1",
        x=0.01,
        ha="left",
        fontsize=11.5,
    )
    note(
        fig,
        "Errors against adaptive Gauss–Kronrod integration (scipy quad, relative tolerance 1e-12); "
        "values below 1e-16 drawn at 1e-16. Monte Carlo: median over 400 seeds.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "fig2_rules.png", dpi=170)
    plt.close(fig)


def fig3_toenail_nodes(toenail: dict, out: Path) -> None:
    lap, ref = toenail["laplace"], toenail["reference"]
    aghq = [lap] + toenail["aghq_by_q"]
    ghq = toenail["ghq_by_q"]
    inter = "terbinafine x month"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    panels = (
        ("sigma", "σ, spread of the patient intercepts"),
        ("intercept", "intercept (log-odds)"),
        (inter, "terbinafine × month (log-odds per month)"),
    )
    for ax, (key, label) in zip(axes, panels, strict=True):

        def val(r: dict, key: str = key) -> float:
            return r["sigma"] if key == "sigma" else r["beta"][key]

        ax.axhline(val(ref), color=MUTED, linewidth=1, linestyle="--")
        ax.plot(
            [r["q"] for r in aghq],
            [val(r) for r in aghq],
            color=ORANGE,
            marker="o",
            markersize=4,
            linewidth=2,
            label="adaptive (Q = 1 is Laplace)",
        )
        ax.plot(
            [r["q"] for r in ghq],
            [val(r) for r in ghq],
            color=AQUA,
            marker="s",
            markersize=4,
            linewidth=2,
            label="non-adaptive",
        )
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "100"])
        ax.set_xlabel("quadrature nodes Q per patient")
        ax.set_title(label, fontsize=10.5, loc="left")
        grid(ax)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle(
        "Toenail trial: the estimates move with the number of quadrature nodes", x=0.01, ha="left", fontsize=11.5
    )
    note(
        fig,
        f"Dashed: adaptive quadrature with {A.REFERENCE_Q} nodes (σ = {ref['sigma']:.3f}, intercept "
        f"{ref['beta']['intercept']:.3f}, interaction {ref['beta'][inter]:.3f}). Model: outcome ~ treatment × month "
        "+ (1 | patient), 294 patients.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "fig3_toenail_nodes.png", dpi=170)
    plt.close(fig)


def fig5_simulation(sim: dict, out: Path) -> None:
    cells = sim["cells"]
    fig, axes = plt.subplots(2, len(A.SIM_SIZES), figsize=(12, 7.4), sharey="row")
    for col, size in enumerate(A.SIM_SIZES):
        rows = [c for c in cells if c["size"] == size]
        x = np.arange(len(rows))
        for key, (label, colour, marker) in METHOD_STYLE.items():
            bias = [100 * c["summary"][key]["sigma_rel_bias"] for c in rows]
            se = [100 * 1.96 * c["summary"][key]["sigma_rel_bias_se"] for c in rows]
            axes[0, col].errorbar(
                x, bias, yerr=se, color=colour, marker=marker, markersize=5, linewidth=1.8, capsize=0, label=label
            )
            if key != "aghq25":
                gap = [100 * c["summary"][key]["sigma_minus_reference_mean"] / c["sigma"] for c in rows]
                axes[1, col].plot(x, gap, color=colour, marker=marker, markersize=5, linewidth=1.8, label=label)
        for row in range(2):
            ax = axes[row, col]
            ax.axhline(0, color=MUTED, linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{c['sigma']:g}" for c in rows])
            grid(ax)
        axes[0, col].set_title(f"{size} observations per cluster", fontsize=10, loc="left")
        axes[1, col].set_xlabel("true σ")
    axes[0, 0].set_ylabel("bias of estimated σ\n(% of true σ)")
    axes[1, 0].set_ylabel("estimate minus the maximum-\nlikelihood estimate (% of true σ)")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower left")
    reps = len(sim["replicates"]) // len(cells)
    checks = [r for r in sim["replicates"] if "aghq50_sigma" in r]
    worst = max(abs(r["aghq50_sigma"] - r["fits"]["aghq25"]["sigma"]) for r in checks)
    fig.suptitle(
        "Simulated logistic random-intercept data: σ by integration rule, against the truth (top) and against "
        "maximum likelihood (bottom)",
        x=0.01,
        ha="left",
        fontsize=11.5,
    )
    note(
        fig,
        f"{A.SIM_CLUSTERS} clusters per data set, {reps} data sets per cell. Top bars: 95% intervals for the mean.",
        y=0.028,
    )
    note(
        fig,
        "Bottom: mean paired difference from the adaptive 25-node fit, which differs from a 50-node fit by at most "
        f"{worst:.3f} in σ on {len(checks)} checked data sets.",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(out / "fig5_simulation.png", dpi=170)
    plt.close(fig)


def fig4_cluster_errors(toenail: dict, out: Path) -> None:
    at_ref = np.array(toenail["laplace_error_by_cluster"])
    at_lap = np.array(toenail["laplace_error_at_laplace_estimates_by_cluster"])
    events = np.array(toenail["events_by_cluster"]).astype(int)
    sizes = np.array(toenail["sizes"])
    terb = np.array(toenail["first_covariate_by_cluster"]) == 1.0
    full = sizes == 7
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    panels = (
        (at_ref, "Laplace error at the maximum-likelihood estimates", "Laplace log L minus exact log L"),
        (at_lap - at_ref, "How that error changes at the Laplace estimates", "change in the error"),
    )
    rng = np.random.default_rng(0)
    for ax, (values, title, ylabel) in zip(axes, panels, strict=True):
        for k in range(8):
            sel = full & (events == k)
            if not sel.any():
                continue
            for arm, colour, offset, label in (
                (terb, BLUE, -0.17, "terbinafine"),
                (~terb, ORANGE, 0.17, "itraconazole"),
            ):
                s = sel & arm
                jitter = rng.uniform(-0.12, 0.12, s.sum())
                ax.scatter(
                    np.full(s.sum(), k + offset) + jitter,
                    values[s],
                    s=14,
                    color=colour,
                    alpha=0.7,
                    linewidths=0,
                    label=label if k == 0 else None,
                )
            ax.plot([k - 0.35, k + 0.35], [values[sel].mean()] * 2, color=INK, linewidth=2)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(range(8))
        ax.set_xlabel("visits with moderate or severe onycholysis")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, loc="left")
        grid(ax)
    counts = [int(np.sum(full & (events == k))) for k in range(8)]
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(
        "Toenail trial: which patients carry the Laplace error, and which ones move the estimates",
        x=0.01,
        ha="left",
        fontsize=11.5,
    )
    note(
        fig,
        f"Patients with seven visits ({int(full.sum())} of {sizes.size}), by visits with the outcome: "
        + ", ".join(str(c) for c in counts)
        + " patients. Black bars: means of both arms.",
        y=0.032,
    )
    note(fig, "Right: the error at the Laplace estimates minus the error at the maximum-likelihood estimates.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / "fig4_cluster_errors.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    results = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    real = {d["name"]: d for d in json.loads((results / "real.json").read_text())}
    sim = json.loads((results / "simulation.json").read_text())
    toenail = real["toenail"]
    fig1_integrands(toenail, out)
    fig2_rules(toenail, out)
    fig3_toenail_nodes(toenail, out)
    fig4_cluster_errors(toenail, out)
    fig5_simulation(sim, out)
    assert math.isfinite(toenail["reference"]["sigma"])


if __name__ == "__main__":
    main()
