"""The four figures of the article, from results/ (run analysis.py first).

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

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9890", "#e4e3df"
BLUE, ORANGE, AQUA, MAGENTA = "#257de0", "#f47230", "#00b894", "#c2378f"
OTHER = "#b9b7b0"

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


def profit_curve(p: np.ndarray, y: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Profit per customer at the mean acceptance rate when the top ``share`` of scores is contacted."""
    order = np.argsort(-p, kind="mergesort")
    per = np.where(y[order] == 1, A.BASE.gain(), -A.BASE.cost)
    cum = np.r_[0.0, np.cumsum(per)] / len(y)
    return cum[np.round(shares * len(y)).astype(int)]


def fig2_profit_curve(res: dict, scores: dict, best: str, out: Path) -> None:
    y = scores["y"]
    shares = np.linspace(0, 1, 701)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    grid(ax)
    for m in A.MODELS:
        if m == best:
            continue
        curve = np.mean([profit_curve(p, y, shares) for p in scores[f"{m}__p"]], axis=0)
        ax.plot(shares, curve, color=OTHER, linewidth=1.0)
    curve = np.mean([profit_curve(p, y, shares) for p in scores[f"{best}__p"]], axis=0)
    ax.plot(shares, curve, color=BLUE, linewidth=2.4)
    churn = y.mean()
    perfect = np.where(shares <= churn, shares * A.BASE.gain(), churn * A.BASE.gain() - (shares - churn) * A.BASE.cost)
    ax.plot(shares, perfect, color=INK2, linestyle="--", linewidth=1.2)
    ax.plot(shares, shares * res["data"]["all_profit"], color=MUTED, linestyle=":", linewidth=1.2)
    s = res["summary"][best]
    marks = [
        ("top 10%", "top10", ORANGE),
        ("probability above 0.5", "half", MAGENTA),
        (f"probability above the break-even {A.BASE.threshold:.2f}", "breakeven-cal", AQUA),
    ]
    for label, key, colour in marks:
        x0, y0 = np.mean(s["share_" + key]), np.mean(s["profit_" + key])
        ax.plot(x0, y0, "o", color=colour, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5)
        text = f"{label}\n{y0:.2f} per customer, {100 * x0:.0f}% contacted"
        if key == "breakeven-cal":
            ax.annotate(
                text,
                (x0, y0),
                xytext=(0.30, 10.95),
                textcoords="data",
                fontsize=8.5,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8},
            )
        else:
            ax.annotate(text, (x0, y0), xytext=(8, -26), textcoords="offset points", fontsize=8.5, color=INK)
    ax.text(churn + 0.01, churn * A.BASE.gain() + 0.2, "perfect targeting", fontsize=8.5, color=INK2)
    ax.text(0.80, 0.80 * res["data"]["all_profit"] - 1.1, "no model: a random share", fontsize=8.5, color=MUTED)
    ax.text(0.37, curve[int(0.37 * 700)] + 0.55, f"{A.LABELS[best].lower()}", fontsize=9, color=BLUE, ha="right")
    ax.text(0.60, curve[int(0.60 * 700)] - 1.3, "the other six models", fontsize=8.5, color=INK2)
    ax.set_xlabel("share of customers contacted, from the highest churn score down")
    ax.set_ylabel("campaign profit per customer in the base")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 16)
    ax.set_title("Profit of a retention campaign against the share of customers contacted", loc="left", fontsize=11)
    note(
        fig,
        "IBM Telco sample, 7,043 customers. Out-of-fold scores, mean of 10 repetitions of 5-fold cross-validation. "
        "Economics of Verbraken et al. (2013): CLV 200, incentive 10, contact 1, mean acceptance 0.3.",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig2_profit_curve.png", dpi=200)
    plt.close(fig)


def fig1_models_and_rules(res: dict, best: str, out: Path) -> None:
    s = res["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), gridspec_kw={"width_ratios": [1, 1.15]})
    grid(ax1)
    offsets = {"knn": (6, 4), "tree": (-8, -14)}
    for m in A.MODELS:
        auc, empc = np.array(s[m]["auc"]), np.array(s[m]["empc"])
        colour = BLUE if m == best else INK2
        ax1.plot([auc.min(), auc.max()], [empc.mean()] * 2, color=colour, linewidth=1.0)
        ax1.plot([auc.mean()] * 2, [empc.min(), empc.max()], color=colour, linewidth=1.0)
        ax1.plot(auc.mean(), empc.mean(), "o", color=colour, markersize=7, markeredgecolor=SURFACE)
        dx, dy = offsets.get(m, (6, -12))
        ax1.annotate(
            A.LABELS[m],
            (auc.mean(), empc.mean()),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            ha="right" if dx < 0 else "left",
        )
    ax1.set_xlabel("AUC")
    ax1.set_ylabel("EMPC, expected maximum profit per customer")
    ax1.set_title("AUC and EMPC rank the seven models alike", loc="left", fontsize=10.5)

    grid(ax2, "x")
    rows = [
        ("EMPC (threshold chosen\nwith the labels)", "empc"),
        ("MPC at acceptance 0.3\n(same)", "mpc"),
        ("best share on inner\ncross-validation", "profit_inner-share"),
        ("calibrated probability\nabove break-even", "profit_breakeven-cal"),
        ("probability above\nbreak-even", "profit_breakeven"),
        ("probability above 0.5", "profit_half"),
        ("top 10% of scores", "profit_top10"),
    ]
    for i, (_, key) in enumerate(rows):
        yy = len(rows) - 1 - i
        for m in A.MODELS:
            v = float(np.mean(s[m][key]))
            if m == best:
                ax2.plot(v, yy, "o", color=BLUE, markersize=9, markeredgecolor=SURFACE, zorder=4)
            else:
                ax2.plot(v, yy, "o", color=OTHER, markersize=6, alpha=0.9, zorder=3)
    nb = float(np.mean(s["naive-bayes"]["profit_half"]))
    ax2.annotate("naive Bayes", (nb, 1), xytext=(0, 9), textcoords="offset points", fontsize=7.5, ha="center")
    ax2.axvline(res["data"]["all_profit"], color=MUTED, linestyle=":", linewidth=1.2)
    ax2.text(res["data"]["all_profit"] - 0.1, -0.45, "contact everybody", fontsize=8, color=INK2, ha="right")
    ax2.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlim(0, 11.2)
    ax2.set_ylim(-0.7, len(rows) - 0.4)
    ax2.set_xlabel("profit per customer")
    ax2.set_title(f"Campaign rules move profit more ({A.LABELS[best].lower()} in blue)", loc="left", fontsize=10.5)
    note(fig, "Means over 10 repetitions of 5-fold cross-validation; lines on the left span the 10 repetitions.")
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=3)
    fig.savefig(out / "fig1_models_and_rules.png", dpi=200)
    plt.close(fig)


def heat(ax, values: np.ndarray, fmt: str, title: str, incentives, gammas, cmap: str, vmin=None, vmax=None) -> None:
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            shade = (v - im.norm.vmin) / max(1e-9, im.norm.vmax - im.norm.vmin)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5, color=SURFACE if shade > 0.6 else INK)
    ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set_yticks(range(len(incentives)), [f"{d:g}" for d in incentives])
    ax.set_xlabel("mean acceptance rate")
    ax.set_title(title, loc="left", fontsize=10)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def fig3_economics(res: dict, out: Path) -> None:
    g = res["rules_grid"]
    keys = list(g)
    incentives = sorted({float(k.split("|")[0]) for k in keys})
    gammas = sorted({float(k.split("|")[1]) for k in keys})

    def arr(f):
        a = np.empty((len(incentives), len(gammas)))
        for k, c in g.items():
            d, gm = (float(v) for v in k.split("|"))
            a[incentives.index(d), gammas.index(gm)] = f(c)
        return a

    share = arr(lambda c: 100 * c["breakeven_share"])
    loss10 = arr(lambda c: c["mpc"] - c["top10"])
    loss50 = arr(lambda c: c["mpc"] - c["half"])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6))
    heat(axes[0], share, "{:.0f}%", "Share contacted by the break-even rule", incentives, gammas, "Blues", 0, 100)
    top = max(loss10.max(), loss50.max())
    heat(axes[1], loss10, "{:.1f}", "Profit lost by contacting the top 10%", incentives, gammas, "Oranges", 0, top)
    heat(axes[2], loss50, "{:.1f}", "Profit lost by the 0.5 threshold", incentives, gammas, "Oranges", 0, top)
    axes[0].set_ylabel("incentive (CLV 200, contact cost 1)")
    note(
        fig,
        "Logistic regression, calibrated out-of-fold probabilities. Loss per customer against the best share "
        "chosen with the labels (MPC) at each mean acceptance rate.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig3_economics.png", dpi=200)
    plt.close(fig)


def fig4_acceptance(res: dict, out: Path) -> None:
    g = res["misspecified"]
    gammas = sorted({float(k.split("|")[0]) for k in g})
    regret = np.empty((len(gammas), len(gammas)))
    for k, c in g.items():
        p, t = (float(v) for v in k.split("|"))
        regret[gammas.index(p), gammas.index(t)] = c["right"] - c["profit"]
    share = [g[f"{p}|{p}"]["share"] for p in gammas]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    heat(ax, regret, "{:.2f}", "Profit lost when the acceptance rate is guessed wrong", gammas, gammas, "Oranges", 0)
    ticks = [f"{p:g}  ({100 * s:.0f}% contacted)" for p, s in zip(gammas, share, strict=True)]
    ax.set_yticks(range(len(gammas)), ticks)
    ax.set_ylabel("acceptance rate used to plan the campaign")
    ax.set_xlabel("true mean acceptance rate")
    note(fig, "Logistic regression, calibrated probabilities, incentive 10. Loss per customer against planning right.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig4_acceptance.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    src = HERE / "results" / ("quick" if args.quick else "")
    out = HERE / "figures" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((src / "results.json").read_text())
    scores = dict(np.load(src / "scores.npz"))
    best = max(A.MODELS, key=lambda m: np.mean(res["summary"][m]["empc"]))
    fig1_models_and_rules(res, best, out)
    fig2_profit_curve(res, scores, best, out)
    fig3_economics(res, out)
    fig4_acceptance(res, out)


if __name__ == "__main__":
    main()
