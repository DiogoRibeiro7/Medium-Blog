"""Draw the three figures of the article and its featured image into figures/.

Usage: python figures.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpmath import mp, mpf  # noqa: E402

import xx_series_core as core  # noqa: E402

# Each figure is drawn for two media: the Medium article (the default) and a printed page, when the book's figure
# build sets BOOKFIG_MEDIA=print. Only placement that depends on the page size differs between the two.
PRINT = os.environ.get("BOOKFIG_MEDIA") == "print"

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Reference palette (dataviz skill): first three categorical slots, text inks, light surface.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SURFACE = "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "mathtext.fontset": "dejavusans",
    }
)

mp.dps = 30
X0, ASTAR = (float(t) for t in core.fold())
XSTAR, APD = (float(t) for t in core.period_doubling())


def S(x):
    return x**x / (x - 1)


def roots_float(a):
    x1, x2, _, _ = core.roots(a)
    return float(x1), float(x2)


def caption(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8.5, color=INK2, ha="left", va="bottom")


# ------------------------------------------------------------------ figure 1
def figure1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    x = np.linspace(1.004, 5.0, 2000)
    ax1.plot(x, S(x), color=INK, lw=2.0)
    ax1.set_yscale("log")
    ax1.set_ylim(*((1.2, 1500) if PRINT else (2, 1200)))
    ax1.set_xlim(1, 5)
    for lev in (3.0, ASTAR, 4.0, 49.0):
        ax1.axhline(lev, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax1.text(2.0, 49 * 1.08, "$a$ = 49: roots 1.021 and 3.723", fontsize=9.5, color=INK2, ha="left", va="bottom")
    lower = "lower levels, bottom up:\n$a$ = 3, no solution\n$a = a_0$ ≈ 3.514, one double root\n$a$ = 4, roots 1.401 and 2"
    if PRINT:
        # At print size the block would reach down to the three lower levels: it goes to the empty top left, and the
        # axis gains room at both ends so that it clears the label of level 49 and the fold label clears level 3.
        ax1.text(1.22, 1400, lower, fontsize=9.5, color=INK2, ha="left", va="top", linespacing=1.4)
    else:
        ax1.text(4.95, 30, lower, fontsize=9.5, color=INK2, ha="right", va="top", linespacing=1.5)
    for a, col in ((4.0, BLUE), (49.0, ORANGE)):
        r1, r2 = roots_float(a)
        ax1.plot([r1, r2], [a, a], "o", ms=8, color=col, mec=SURFACE, mew=2, zorder=5)
    ax1.plot([X0], [ASTAR], "o", ms=8, color=AQUA, mec=SURFACE, mew=2, zorder=5)
    ax1.annotate(
        "fold at $x_0$ ≈ 1.663",
        (X0, ASTAR),
        xytext=(X0 + 0.35, 1.45 if PRINT else 2.35),
        fontsize=9.5,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$S(x) = x^x/(x-1)$, log scale")
    ax1.set_title("The sum has one minimum, so each level is hit twice, once or never", loc="left")

    a_grid = np.geomspace(ASTAR * (1 + 1e-9), 1e6, 160)
    pairs = [roots_float(a) for a in a_grid]
    x1s = np.array([p[0] for p in pairs])
    x2s = np.array([p[1] for p in pairs])
    a_b = a_grid[a_grid > 4.05]
    lo = np.array([float(core.r_bound(a)) for a in a_b])
    hi = np.array([float(core.s_bound(a)) for a in a_b])
    ax2.plot(a_grid, x2s, color=ORANGE, label="large root $x_2$")
    ax2.plot(a_grid, x1s, color=BLUE, label="small root $x_1$")
    ax2.plot(a_b, lo, color=INK2, lw=1.2, ls=(0, (4, 3)), label="bounds for $x_2$: $y^y = a$ and $y^{y-1} = a$")
    ax2.plot(a_b, hi, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax2.plot([ASTAR], [X0], "o", ms=8, color=AQUA, mec=SURFACE, mew=2, zorder=5)
    ax2.set_xscale("log")
    ax2.set_xlim(3, 1.2e6)
    ax2.set_ylim(0.9, 8.4)
    ax2.text(ASTAR * 1.25, X0, "fold ($a_0$, $x_0$)", fontsize=9.5, color=INK, va="center")
    ax2.set_xlabel("$a$, log scale")
    ax2.set_ylabel("root")
    ax2.set_title("Two roots that meet at the fold", loc="left")
    if PRINT:
        # At print size the legend covers the curves wherever it sits inside the panel: it goes below the panel.
        ax2.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), fontsize=9)
    else:
        ax2.legend(loc="upper left", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "Computed with mpmath; code: Medium-Blog/xx-series-without-w (figures.py).")
    fig.savefig(OUT / "fig1_fold_and_roots.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def figure2():
    a = mpf(49)
    mp.dps = 30
    L = mp.log(a)
    x1, x2 = roots_float(a)
    starts = 1 + np.geomspace(1e-3, 6.0, 260)
    starts = starts[np.abs(starts - X0) > 1e-3]
    sx, nx, fx = [], [], []
    ss, ns = [], []
    for st in starts:
        it, ok, out = core.newton_x(a, mpf(st))
        if out:
            fx.append(st)
        elif ok:
            sx.append(st)
            nx.append(len(it) - 1)
        if st < X0:
            it, ok, _ = core.newton(lambda t: core.H(t) - L, core.dH, mp.log(mpf(st) - 1))
            assert ok and abs(1 + mp.exp(it[-1]) - x1) < 1e-12
            ss.append(st)
            ns.append(len(it) - 1)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(
        np.array(ss) - 1,
        ns,
        color=BLUE,
        lw=2.0,
        label="Newton in $s = \\ln(x-1)$, starts left of the fold: all reach $x_1$",
    )
    ax.plot(
        np.array(sx) - 1,
        nx,
        "o",
        ms=5,
        color=ORANGE,
        mec=SURFACE,
        mew=1,
        label="Newton in $x$ on $F(x) = \\ln a$: reaches a root",
    )
    band = 12.5
    ax.plot(
        np.array(fx) - 1,
        [band] * len(fx),
        "x",
        ms=6,
        mew=1.6,
        color=ORANGE,
        label="Newton in $x$: the first step lands at $x \\leq 1$",
    )
    ax.text(0.057, band + (1.1 if PRINT else 0.55), "left the domain", color=INK, fontsize=9.5)
    ax.axvline(X0 - 1, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax.text((X0 - 1) * 1.05, 10.3, "fold $x_0$", color=INK, fontsize=9.5)
    for r, lab in ((x1, "$x_1$"), (x2, "$x_2$")):
        ax.axvline(r - 1, color=GRID, lw=1.4, zorder=0)
        ax.text((r - 1) * 1.04, 0.4, lab, color=INK, fontsize=10)
    ax.set_xscale("log")
    ax.set_ylim(0, 17.8)
    ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("starting point, shown as $x_{\\mathrm{start}} - 1$ on a log scale")
    ax.set_ylabel("Newton steps to convergence")
    ax.set_title("$a = 49$: left of the fold, the coordinate decides whether Newton's method survives", loc="left")
    if PRINT:
        # At print size the legend would sit on the row of crosses: it goes below the panel.
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), fontsize=9.5)
    else:
        ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(
        fig,
        "30-digit arithmetic; a run stops when a Newton step falls below 10^-22 of the iterate. Code: Medium-Blog/xx-series-without-w.",
    )
    fig.savefig(OUT / "fig2_newton_coordinates.png", dpi=200)
    plt.close(fig)
    mp.dps = 30


# ------------------------------------------------------------------ figure 3
def figure3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    a_fix = np.geomspace(ASTAR * 1.001, 1e8, 220)
    x2s = np.array([roots_float(a)[1] for a in a_fix])
    att = a_fix <= APD
    ax1.plot(a_fix[att], x2s[att] - 1, color=ORANGE, label="fixed point $x_2$, attracting")
    ax1.plot(a_fix[~att], x2s[~att] - 1, color=ORANGE, lw=1.4, ls=(0, (4, 3)), label="fixed point $x_2$, repelling")
    a_cyc = np.geomspace(APD * 1.0005, 1e8, 160)
    cyc = [core.two_cycle(a) for a in a_cyc]
    ax1.plot(a_cyc, [float(p - 1) for p, _, _ in cyc], color=BLUE, label="two-cycle $u < v$")
    ax1.plot(a_cyc, [float(q - 1) for _, q, _ in cyc], color=BLUE)
    a_dots = np.geomspace(ASTAR * 1.01, 1e8, 70)
    for a in a_dots:
        x = 3.0
        for _ in range(6000):
            x = math.exp((math.log(a) + math.log(x - 1)) / x)
        y = math.exp((math.log(a) + math.log(x - 1)) / x)
        ax1.plot([a, a], [x - 1, y - 1], "o", ms=3.2, color=INK, zorder=4)
    ax1.plot([], [], "o", ms=3.2, color=INK, label="iterates after 6,000 steps")
    ax1.axvline(APD, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax1.text(APD * 1.3, 4e4, "$a_p$ ≈ 63.91", color=INK, fontsize=9.5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("$a$, log scale")
    ax1.set_ylabel("$x - 1$, log scale")
    ax1.set_title("$x \\leftarrow (a(x-1))^{1/x}$ settles on a two-cycle above $a_p$", loc="left")
    if PRINT:
        # At print size a legend in the lower left covers the lower branch of the cycle: it goes below the panel.
        ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), fontsize=8.8)
    else:
        ax1.legend(loc="lower left", fontsize=8.8)

    a_m = np.geomspace(ASTAR * 1.0005, APD, 80)
    m_fix = [float(1 / (r - 1) - math.log(r)) for r in (roots_float(a)[1] for a in a_m)]
    a_c = np.geomspace(APD * 1.0005, 1e50, 200)
    m_c = [float(core.two_cycle(a)[2]) for a in a_c]
    ax2.plot(np.log(a_m), m_fix, color=ORANGE, label="fixed point $x_2$: $1/(x_2-1) - \\ln x_2$")
    ax2.plot(np.log(a_c), m_c, color=BLUE, label="two-cycle: $(1/(u-1) - \\ln v)\\,(1/(v-1) - \\ln u)$")
    a_as = np.geomspace(1e4, 1e50, 120)
    ax2.plot(
        np.log(a_as),
        [-1 + float(core.cycle_multiplier_asymptote(a)) for a in a_as],
        color=INK2,
        lw=1.2,
        ls=(0, (4, 3)),
        label="$-1 + 1/(1.5\\,\\ln a + 0.5\\,\\ln(1.5\\,\\ln a))$",
    )
    ax2.axhline(-1, color=INK, lw=1.0)
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.axvline(math.log(APD), color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax2.text(math.log(APD) / 1.04, 0.75, "$a_p$", color=INK, fontsize=9.5, ha="right")
    ax2.text(1.32, -1.08, "−1", color=INK, fontsize=9.5, va="top")
    ax2.set_xscale("log")
    ax2.set_xticks([1.5, 2, 3, 5, 10, 20, 50, 100])
    ax2.set_xticklabels(["1.5", "2", "3", "5", "10", "20", "50", "100"])
    ax2.set_xlim(1.2, 125)
    ax2.set_ylim(-1.25, 1.1)
    ax2.set_xlabel("$\\ln a$, log scale")
    ax2.set_ylabel("multiplier")
    ax2.set_title("The cycle's multiplier approaches −1 in every case computed", loc="left")
    ax2.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(
        fig,
        "Fixed point from Newton's method in 30-digit arithmetic, two-cycle in 60-digit arithmetic, dots from iterating in double"
        " precision.",
    )
    fig.savefig(OUT / "fig3_bifurcation.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ featured image (no text, dark ground)
def featured():
    if PRINT:
        # The featured image is Medium's preview picture, not a figure of the argument: a printed page has no use for
        # it, so the print build draws nothing here and the book keeps to figures 1 to 3.
        return
    ground = "#0d1321"
    fig = plt.figure(figsize=(12, 6.75), facecolor=ground)
    ax = fig.add_axes((0, 0, 1, 1), facecolor=ground)
    ax.set_axis_off()
    a_fix = np.geomspace(ASTAR * (1 + 1e-9), 1e7, 260)
    pairs = [roots_float(a) for a in a_fix]
    la = np.log(a_fix)
    ax.plot(la, [math.log(p[0] - 1) for p in pairs], color=BLUE, lw=2.4, alpha=0.95)
    att = a_fix <= APD
    lx2 = np.array([math.log(p[1] - 1) for p in pairs])
    ax.plot(la[att], lx2[att], color=ORANGE, lw=2.4)
    ax.plot(la[~att], lx2[~att], color=ORANGE, lw=1.4, ls=(0, (4, 3)), alpha=0.7)
    a_cyc = np.geomspace(APD * 1.0005, 1e7, 140)
    cyc = [core.two_cycle(a) for a in a_cyc]
    ax.plot(np.log(a_cyc), [math.log(float(u - 1)) for u, _, _ in cyc], color=AQUA, lw=2.4)
    ax.plot(np.log(a_cyc), [math.log(float(v - 1)) for _, v, _ in cyc], color=AQUA, lw=2.4)
    for a in np.geomspace(ASTAR * 1.02, 1e7, 90):
        x = 3.0
        for _ in range(3000):
            x = math.exp((math.log(a) + math.log(x - 1)) / x)
        y = math.exp((math.log(a) + math.log(x - 1)) / x)
        ax.plot([math.log(a)] * 2, [math.log(x - 1), math.log(y - 1)], "o", ms=3.0, color="#e8ecf4", alpha=0.85)
    ax.plot([math.log(ASTAR)], [math.log(X0 - 1)], "o", ms=11, color="#e8ecf4", mec=ground, mew=2.5)
    ax.set_xlim(math.log(ASTAR) - 0.6, math.log(1e7) + 0.3)
    ax.set_ylim(-17.5, 10.5)
    fig.savefig(OUT / "featured.png", dpi=200, facecolor=ground)
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    featured()
    print("figures written to", OUT)
