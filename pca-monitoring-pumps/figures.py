"""The seven figures of the article, from results/ (run pca_numbers.py first).

python figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import pca_core as P  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
POINT_COLOURS = {"high": "#0f4a96", "medium": "#2a78d6", "low": "#84b9f3"}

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


def note(fig, text, y=0.012):
    fig.text(0.01, y, text, fontsize=7.5, color=INK2)


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------------------------


def fig1_projected_variance():
    r = np.load(RESULTS / "two_variables.npz")
    X, lam, V, mean = r["X"], r["lam"], r["V"], r["mean"]
    grid_deg, var, theta1 = np.degrees(r["grid"]), r["var"], float(r["theta1"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})
    a.scatter(X[:, 0], X[:, 1], s=9, color=MUTED, alpha=0.6, lw=0)
    for j, col, lab in ((0, BLUE, "PC1"), (1, ORANGE, "PC2")):
        d = V[:, j] * 2.2 * np.sqrt(lam[j])
        a.annotate("", mean + d, mean, arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2})
        a.text(*(mean + d * 1.12), lab, color=INK, fontsize=10, ha="center", va="center")
    a.set_aspect("equal")
    a.set_xlim(-5.5, 5.5)
    a.set_ylim(-4.2, 4.2)
    a.set_xlabel("x₁")
    a.set_ylabel("x₂")
    a.set_title("200 points and their principal axes", loc="left", fontsize=11)
    grid(a)
    b.plot(grid_deg, var, color=BLUE, lw=2)
    i1, i2 = np.argmax(var), np.argmin(var)
    b.plot(grid_deg[i1], var[i1], "o", color=BLUE, ms=8, mec=SURFACE, mew=2)
    b.plot(grid_deg[i2], var[i2], "o", color=ORANGE, ms=8, mec=SURFACE, mew=2)
    b.text(grid_deg[i1] + 4, var[i1] + 0.05, f"PC1 at {theta1:.1f}°: λ₁ = {lam[0]:.2f}", fontsize=9.5)
    b.text(
        grid_deg[i2] - 5,
        var[i2] - 0.05,
        f"PC2 at {theta1 + 90:.1f}°: λ₂ = {lam[1]:.2f}",
        fontsize=9.5,
        ha="right",
        va="top",
    )
    b.axhline(lam.sum() / 2, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.text(178, lam.sum() / 2 + 0.06, "average over all directions = trace / 2", fontsize=8, color=INK2, ha="right")
    b.set_xlim(0, 180)
    b.set_xticks(range(0, 181, 30))
    b.set_ylim(0, 3.9)
    b.set_xlabel("angle of the unit vector w (degrees)")
    b.set_ylabel("variance of the projected data, wᵀSw")
    b.set_title("Projected variance as w turns half a circle", loc="left", fontsize=11)
    grid(b)
    note(fig, "Seeded draw of 200 correlated normal points. Source: pca_numbers.py, section 1.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig1_projected_variance.png", dpi=200)
    plt.close(fig)


def fig2_t2_spe_geometry():
    r = np.load(RESULTS / "two_variables.npz")
    X, lam, V, mean = r["X"], r["lam"], r["V"], r["mean"]
    v1, v2 = V[:, 0], V[:, 1]
    fig = plt.figure(figsize=(10, 4.9))
    ax = fig.add_axes((0.07, 0.13, 0.55, 0.78))
    ax.scatter(X[:, 0], X[:, 1], s=9, color=MUTED, alpha=0.5, lw=0)
    t_lim = 2.2 * np.sqrt(lam[0])  # illustrative T² limit on one component: |score| / sqrt(λ1) = 2.2
    q_lim = 1.2  # illustrative SPE limit: distance 1.2 from the line
    L = 6.0
    ax.plot(*np.column_stack([mean - L * v1, mean + L * v1]), color=BLUE, lw=2)
    end = mean + L * v1
    ax.text(end[0] - 0.1, end[1] + 0.25, "PC1", color=INK, fontsize=10, ha="right")
    for sgn in (-1, 1):
        ax.plot(*np.column_stack([mean - L * v1 + sgn * q_lim * v2, mean + L * v1 + sgn * q_lim * v2]),
                color=ORANGE, lw=1, ls=(0, (4, 3)))  # fmt: skip
        ax.plot(*np.column_stack([mean + sgn * t_lim * v1 - 2.6 * v2, mean + sgn * t_lim * v1 + 2.6 * v2]),
                color=BLUE, lw=1, ls=(0, (4, 3)))  # fmt: skip
    pts = {
        "A": mean + 0.8 * v1 + 0.3 * v2,
        "B": mean + 1.2 * t_lim * v1 - 0.3 * v2,
        "C": mean - 1.0 * v1 + 2.0 * v2,
    }
    for lab, p in pts.items():
        foot = mean + ((p - mean) @ v1) * v1
        ax.plot(*np.column_stack([p, foot]), color=ORANGE, lw=1.8, zorder=4)
        ax.plot(*p, "o", color=INK, ms=7, mec=SURFACE, mew=1.5, zorder=5)
        ax.text(*(p + np.array([0.2, 0.15])), lab, fontsize=11, color=INK, zorder=6)
    ax.set_aspect("equal")
    ax.set_xlim(-6.2, 6.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("Two ways to be unusual with one kept component", loc="left", fontsize=11)
    grid(ax)
    fig.text(
        0.65,
        0.86,
        "Solid blue line: the kept subspace, PC1 (k = 1).\n\n"
        "Orange segment: the distance from a point to that\n"
        "line. SPE is its square: what PC1 cannot explain.\n\n"
        "Position along the line, divided by √λ₁ and squared,\n"
        "is T²: how unusual the point is within PC1.\n\n"
        "Dashed blue lines: a T² limit. Dashed orange: an SPE\n"
        "limit. A healthy reading stays inside both.\n\n"
        "A: inside both limits.\n"
        "B: far along PC1 but close to it: large T², small SPE.\n"
        "C: near the centre but off the line: small T², large SPE.",
        va="top",
        fontsize=8.8,
        color=INK2,
        linespacing=1.25,
    )
    note(fig, "Same 200 points as Figure 1. Limits drawn for illustration only.")
    fig.savefig(FIGURES / "fig2_t2_spe_geometry.png", dpi=200)
    plt.close(fig)


def fig3_pump_curvature():
    r = np.load(RESULTS / "pumps_curve.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    a.scatter(r["s_tr"], r["Xtr"][:, 4], s=4, color=MUTED, alpha=0.35, lw=0, label="healthy readings")
    a.plot(r["grid_s"], r["curve"][:, 4], color=INK, lw=1.4, label="healthy curve (no noise)")
    a.plot(r["grid_s"], r["recon"][:, 4], color=ORANGE, lw=2, label="the curve projected onto 2 PCs")
    a.set_xlabel("speed (share of maximum)")
    a.set_ylabel("vibration")
    a.set_title("Vibration and its two-component approximation", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    grid(a)
    thr = float(r["thr"])
    b.scatter(r["s_cal"], r["spe_cal"], s=4, color=BLUE, alpha=0.35, lw=0)
    b.axhline(thr, color=ORANGE, lw=1.6)
    b.text(0.31, thr * 1.12, f"SPE threshold, 1% false alarms ({thr:.2f})", color=INK, fontsize=9)
    b.set_yscale("log")
    b.set_ylim(0.005, 40)
    b.set_xlabel("speed (share of maximum)")
    b.set_ylabel("SPE with k = 2 (log scale)")
    b.set_title("Squared prediction error of healthy readings", loc="left", fontsize=11)
    grid(b)
    note(fig, "Simulated fleet, 10,000 healthy calibration readings (right). Source: pca_numbers.py, section 2b.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig3_pump_curvature.png", dpi=200)
    plt.close(fig)


def fig4_detection_by_k():
    r = np.load(RESULTS / "pumps_results.npz")
    ks, comb, spe, cum = r["ks"], r["combined"], r["spe"], r["cum"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, col, lab in ((1, BLUE, "bearing wear"), (2, ORANGE, "impeller wear")):
        ax.plot(ks, 100 * comb[:, j], color=col, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=f"{lab}, T² + SPE")
        ax.plot(ks, 100 * spe[:, j], color=col, lw=1.2, ls=(0, (4, 3)), label=f"{lab}, SPE alone")
    ax.axvline(int(r["k95"]), color=MUTED, lw=0.8)
    ax.text(int(r["k95"]) + 0.08, 24, "95% rule", fontsize=8.5, color=INK2)
    ax.set_xticks(ks, [f"{k}\n{100 * c:.2f}%" for k, c in zip(ks, cum[: len(ks)], strict=True)])
    ax.set_xlabel("components kept, k (cumulative share of variance)")
    ax.set_ylabel("faulty readings flagged (%)")
    ax.set_ylim(0, 52)
    ax.set_title("No number of components catches both faults", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    grid(ax, "y")
    note(
        fig, "Every threshold set for 1% false alarms on healthy calibration data. Source: pca_numbers.py, section 2a."
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig4_detection_by_k.png", dpi=200)
    plt.close(fig)


def fig5_alternatives():
    r = np.load(RESULTS / "pumps_results.npz")
    names, alt = list(r["alt_names"]), r["alt"]
    kp = [i for i, n in enumerate(names) if n.startswith("Kernel")]
    rows = [
        ("Isolation forest", names.index("Isolation forest")),
        ("PCA, k = 2 (95% rule)", names.index("PCA T2 + SPE, k = 2")),
        ("PCA, k = 5 (best k for bearings)", names.index("PCA T2 + SPE, k = 5")),
        ("Kernel PCA (range over six settings)", None),
        ("10-nearest-neighbour distance", names.index("10-nearest-neighbour distance")),
        ("PCA per speed band", names.index("PCA per speed band of 0.1 (95% rule in each)")),
        ("Operating-condition model", names.index("Operating-condition model + Mahalanobis")),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for y, (_lab, i) in enumerate(rows):
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
        if i is None:
            for j, col, dy in ((1, BLUE, 0.12), (2, ORANGE, -0.12)):
                lo, hi = 100 * alt[kp, j].min(), 100 * alt[kp, j].max()
                ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=3, solid_capstyle="round")
            continue
        ax.plot(100 * alt[i, 1], y + 0.12, "o", color=BLUE, ms=9, mec=SURFACE, mew=2)
        ax.plot(100 * alt[i, 2], y - 0.12, "s", color=ORANGE, ms=8, mec=SURFACE, mew=2)
    ax.set_yticks(range(len(rows)), [lab for lab, _ in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("faulty readings flagged at 1% false alarms (%)")
    ax.plot([], [], "o", color=BLUE, ms=8, label="bearing wear")
    ax.plot([], [], "s", color=ORANGE, ms=7, label="impeller wear")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Detectors that know the speed, and detectors that only see the shape", loc="left", fontsize=11)
    grid(ax, "x")
    note(fig, "Simulated fleet. Kernel PCA settings: γ in {0.05, 0.2, 1}, 5 or 20 components. Source: section 2c.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig5_alternatives.png", dpi=200)
    plt.close(fig)


def fig6_skab_operating_points():
    g = np.load(RESULTS / "skab_global_pca.npz", allow_pickle=False)
    r = np.load(RESULTS / "skab_results.npz", allow_pickle=False)
    fig = plt.figure(figsize=(11, 4.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.45, wspace=0.25)
    a = fig.add_subplot(gs[:, 0])
    sc, pts, share = g["scores"], g["pts"], g["share"]
    for p in ("high", "medium", "low"):
        m = pts == p
        a.scatter(sc[m, 0], sc[m, 1], s=5, color=POINT_COLOURS[p], alpha=0.5, lw=0, label=f"{p} flow")
    a.set_xlabel(f"global PC1 ({100 * share[0]:.1f}% of variance)")
    a.set_ylabel(f"global PC2 ({100 * share[1]:.1f}%)")
    a.set_title("Healthy SKAB seconds, one PCA for all", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, markerscale=3, loc="upper left")
    grid(a)
    y = r["ex_y"].astype(bool)
    t = np.arange(len(y)) + 400
    for row, (key, lab) in enumerate((("ex_global", "global PCA (85% rule)"), ("ex_point", "operating point removed"))):
        ax = fig.add_subplot(gs[row, 1])
        s, thr = r[key], float(r[key + "_thr"])
        ax.fill_between(t, 0, 1, where=y, transform=ax.get_xaxis_transform(), color=ORANGE, alpha=0.13, lw=0)
        ax.plot(t, s / thr, color=BLUE, lw=1)
        ax.axhline(1, color=ORANGE, lw=1.4)
        ax.set_ylabel("score / threshold")
        ax.set_title(f"Run {str(r['ex_run'])}, {lab}", loc="left", fontsize=10)
        ax.set_xlim(t[0], t[-1])
        grid(ax, "y")
        if row == 1:
            ax.set_xlabel("seconds since the start of the run (shaded: labelled anomaly)")
    note(
        fig,
        "SKAB at commit b2c0d46; 6,000 healthy seconds sampled for the left panel. Source: pca_numbers.py, 3 and 3a.",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.14)
    fig.savefig(FIGURES / "fig6_skab_operating_points.png", dpi=200)
    plt.close(fig)


def fig7_skab_results():
    r = np.load(RESULTS / "skab_results.npz", allow_pickle=False)
    methods, table = list(r["methods"]), r["table"]
    labels = {
        "Global PCA, 85% rule": "Global PCA, 85% rule",
        "Global PCA, 95% rule": "Global PCA, 95% rule",
        "Global Mahalanobis (all 8 sensors)": "Global Mahalanobis",
        "10-nearest-neighbour distance": "10-nearest-neighbour distance",
        "Isolation forest": "Isolation forest",
        "Operating point removed + Mahalanobis": "Operating point removed",
        "PCA per operating point, 85% rule": "PCA per operating point",
        "PCA refitted on each run's first 400 s": "PCA refitted on each run",
    }
    order = list(range(len(methods)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, col, title in ((axes[0], 1, "Anomalous seconds flagged (%)"), (axes[1], 0, "Normal seconds flagged (%)")):
        for y, i in enumerate(order):
            ax.axhline(y, color=GRID, lw=0.8, zorder=0)
            for j, p, dy in ((1, "high", 0.2), (2, "medium", 0.0), (3, "low", -0.2)):
                ax.plot(100 * table[i, j, col], y + dy, "o", color=POINT_COLOURS[p], ms=7, mec=SURFACE, mew=1.2)
        ax.set_xlim(-2, 100)
        ax.set_title(title, loc="left", fontsize=11)
        grid(ax, "x")
    axes[1].axvline(1, color=ORANGE, lw=1)
    axes[1].text(2.5, len(order) - 0.55, "calibrated for 1%", fontsize=8, color=INK2)
    axes[0].set_yticks(range(len(order)), [labels[methods[i]] for i in order])
    for p in ("high", "medium", "low"):
        axes[1].plot([], [], "o", color=POINT_COLOURS[p], ms=7, label=f"test runs at {p} flow")
    axes[1].legend(frameon=False, fontsize=8.5, loc="center right")
    note(fig, "Leave one run out over SKAB's 34 runs with an anomaly. Source: pca_numbers.py, section 3b.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "fig7_skab_results.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    assert P.OPERATING_POINTS
    fig1_projected_variance()
    fig2_t2_spe_geometry()
    fig3_pump_curvature()
    fig4_detection_by_k()
    fig5_alternatives()
    fig6_skab_operating_points()
    fig7_skab_results()
    print("figures written to", FIGURES.relative_to(HERE))
