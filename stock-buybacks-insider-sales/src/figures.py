"""Figures for the recall audit.  python3 -I src/figures.py diagnosis.csv out_dir

Colors follow a fixed categorical order (blue, orange, aqua, yellow, magenta); every bar carries a
direct label because the lighter slots do not reach 3:1 contrast on white.
"""
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["found", "rejected_candidate", "buyback_no_amount", "no_buyback_text", "no_8k"]
LABEL = {"found": "Found by the detector", "rejected_candidate": "Rejected candidate",
         "buyback_no_amount": "Buyback wording, no amount", "no_buyback_text": "8-K without buyback text",
         "no_8k": "No 8-K in the window"}
COLOR = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, MUTED = "#191919", "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)


def size_bn(a):
    m = re.search(r"\$\s?([\d.,]+)\s*(billion|million|bn)", str(a), re.I)
    if not m:
        return np.nan
    v = float(m.group(1).replace(",", ""))
    return v if m.group(2).lower() in ("billion", "bn") else v / 1e3


def fig_decomposition(d, out):
    share = d.outcome.value_counts(normalize=True).reindex(ORDER).fillna(0) * 100
    fig, ax = plt.subplots(figsize=(9, 2.9), dpi=170)
    left = 0
    for k in ORDER:
        w = share[k]
        ax.barh(0, w - 0.25, left=left, color=COLOR[k], height=0.55, edgecolor="white", linewidth=1.5)
        ax.text(left + w / 2, 0, f"{w:.0f}%", ha="center", va="center", fontsize=11, color=INK, fontweight="bold")
        ax.text(left + w / 2, 0.42 if ORDER.index(k) % 2 == 0 else -0.42, LABEL[k], ha="center",
                va="bottom" if ORDER.index(k) % 2 == 0 else "top", fontsize=8.5, color=INK)
        left += w
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.95, 0.95)
    ax.set_yticks([])
    ax.set_xlabel("Share of dated programs (percent)", color=MUTED, fontsize=9)
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"What the 8-K search saw around {len(d):,} board approval dates", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_decomposition.png"))
    plt.close(fig)


def fig_by_year(d, out):
    d = d.assign(year=d.auth_date.str[:4].astype(int))
    t = d[(d.year >= 2010) & (d.year <= 2025)]
    tab = pd.crosstab(t.year, t.outcome, normalize="index").reindex(columns=ORDER).fillna(0) * 100
    n = t.groupby("year").size()
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=170)
    bottom = np.zeros(len(tab))
    for k in ORDER:
        ax.bar(tab.index, tab[k] - 0.4, bottom=bottom, color=COLOR[k], width=0.82, label=LABEL[k],
               edgecolor="white", linewidth=0.8)
        bottom += tab[k].to_numpy()
    for x, v in zip(tab.index, tab["found"]):
        ax.text(x, v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(tab.index)
    ax.set_xticklabels([f"{y}\nn={n[y]}" for y in tab.index], fontsize=7)
    ax.set_ylabel("Share of programs approved that year (percent)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title("The share found moves between 30 and 50 percent and never approaches the whole", loc="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_by_year.png"))
    plt.close(fig)


def fig_size_and_flags(d, out):
    d = d.assign(bn=d.amount.map(size_bn), found=d.outcome == "found")
    q = d.dropna(subset=["bn"]).copy()
    q["bin"] = pd.cut(q.bn, [0, 0.25, 0.5, 1, 2, 5, 1e4], labels=["<0.25", "0.25-0.5", "0.5-1", "1-2", "2-5", ">5"])
    g = q.groupby("bin", observed=True).agg(n=("found", "size"), share=("found", "mean"))
    r = d[d.outcome == "rejected_candidate"]["flags"].fillna("").value_counts()
    top = r.head(5)
    top.loc["other"] = r.iloc[5:].sum()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), dpi=170, gridspec_kw={"width_ratios": [1.1, 1]})
    a.bar(range(len(g)), g.share * 100 - 0.4, color=COLOR["found"], width=0.78, edgecolor="white")
    for i, (s, n) in enumerate(zip(g.share, g.n)):
        a.text(i, s * 100 + 1, f"{s * 100:.0f}%", ha="center", fontsize=9, color=INK)
        a.text(i, 2, f"n={n}", ha="center", fontsize=7.5, color="white")
    a.set_xticks(range(len(g)))
    a.set_xticklabels(g.index, fontsize=8)
    a.set_xlabel("Authorization size (USD billion)", color=MUTED, fontsize=9)
    a.set_ylabel("Share found (percent)", color=MUTED, fontsize=9)
    a.set_ylim(0, 70)
    a.set_title("Found share by program size", loc="left", fontsize=10.5, color=INK)
    style(a)
    names = {"ABN-": "board, new,\nnot in first 5,000 chars", "A-NH": "no board wording,\nnew, near the top",
             "ABNH": "all conditions met,\nrejected as past/remaining", "AB-H": "board, near the top,\nno new/increase wording",
             "A-N-": "no board, not near\nthe top", "other": "other"}
    b.barh(range(len(top)), top.to_numpy(), color=COLOR["rejected_candidate"], height=0.72, edgecolor="white")
    for i, v in enumerate(top.to_numpy()):
        b.text(v + 4, i, str(v), va="center", fontsize=9, color=INK)
    b.set_yticks(range(len(top)))
    b.set_yticklabels([(k + ": " + names[k]) if k != "other" else "all other flag patterns" for k in top.index], fontsize=7.5)
    b.invert_yaxis()
    b.set_xlabel("Rejected candidates", color=MUTED, fontsize=9)
    b.set_title("Why candidates were rejected", loc="left", fontsize=10.5, color=INK)
    style(b)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_size_and_flags.png"))
    plt.close(fig)


def main(csv, out):
    d = pd.read_csv(csv)
    os.makedirs(out, exist_ok=True)
    fig_decomposition(d, out)
    fig_by_year(d, out)
    fig_size_and_flags(d, out)
    print("figures written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
