"""Draw the seven publication figures into publication_figures/.

    python figures.py     # after analysis.py; reads the contracts again for the histograms

Colours: one blue and one orange for the two things compared in a figure, grey for context; the pair passes
the colour-blind separation check, and every series is also labelled in text.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import panel

HERE = Path(__file__).resolve().parent
OUT = HERE / "publication_figures"
RESULTS = HERE / "results" / "results.json"
SOURCE_BASE = "Source: IMPIC, Portal BASE contract files (dados.gov.pt, snapshot of 29 Nov 2026); author's calculations. Diogo Ribeiro."

INK = "#1f2933"
SUB = "#52606d"
GREY = "#9aa5b1"
LIGHT = "#cbd2d9"
BLUE = "#2f6db3"
ORANGE = "#c76f1c"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.dpi": 150,
    }
)


def finish(fig, name: str, title: str, subtitle: str, source: str = SOURCE_BASE) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=9.5, color=SUB)
    fig.text(0.01, -0.03, source, ha="left", va="top", fontsize=7.5, color="#7b8794")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def thousands(ax, axis="x"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def hist_panel(ax, new, old, lo, hi, width, z, ref, label):
    edges = np.arange(lo, hi + width, width)
    h_new = np.histogram(new, edges)[0]
    h_old = np.histogram(old, edges)[0]
    scale = np.sum((new >= ref[0]) & (new < ref[1])) / np.sum((old >= ref[0]) & (old < ref[1]))
    ax.bar(edges[:-1], h_new, width=width * 0.86, align="edge", color=BLUE, label="Contracts under the 2018 code")
    ax.step(edges, np.append(h_old * scale, h_old[-1] * scale), where="post", color=ORANGE, lw=2, label="Price shape of 2012-2017, rescaled")
    ax.axvline(z, color=INK, lw=1, ls="--")
    ax.text(z, ax.get_ylim()[1] * 0.97, f"  limit EUR {z:,.0f}", va="top", ha="left", fontsize=8.5, color=INK)
    ax.set_title(label, loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("Contract price without VAT (euros)")
    thousands(ax)


def fig1(goods, works):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(top=0.80, wspace=0.22)
    g_new = goods[goods["regime"] == "2018"]["price"].to_numpy()
    g_old = goods[goods["regime"] == "2008"]["price"].to_numpy()
    w_new = works[works["regime"] == "2018"]["price"].to_numpy()
    w_old = works[works["regime"] == "2008"]["price"].to_numpy()
    hist_panel(axes[0], g_new, g_old, 10_000, 30_000, 250, 20_000, (5_000, 15_000), "Goods and services, EUR 250 bins")
    hist_panel(axes[1], w_new, w_old, 15_000, 45_000, 500, 30_000, (5_000, 20_000), "Public works, EUR 500 bins")
    axes[0].set_ylabel("Contracts per bin, 2018-2026")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=0.2)
    finish(
        fig,
        "fig1_pile_below_limit",
        "Contracts pile up just below the direct-award limit",
        "Mainland contracts by price. The orange line is the 2012-2017 distribution, scaled to the same number of contracts\nat EUR 5,000-15,000 (works: 5,000-20,000)",
    )


def fig2(r):
    ev = r["event"]
    years = [e["year"] for e in ev]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    fig.subplots_adjust(top=0.82)
    series = [
        ("g20", "Goods and services at EUR 20,000", BLUE, "-", "o"),
        ("w30", "Works at EUR 30,000", BLUE, "--", "s"),
        ("g75", "Goods and services at EUR 75,000", ORANGE, "-", "o"),
        ("w150", "Works at EUR 150,000", ORANGE, "--", "s"),
    ]
    for key, label, colour, ls, marker in series:
        ax.plot(years, [e[key] for e in ev], color=colour, ls=ls, marker=marker, ms=5, lw=2, label=label)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.axhline(1, color=GREY, lw=0.8)
    ax.axvspan(2017.5, 2018.5, color=LIGHT, alpha=0.6, lw=0)
    ax.text(2018, 0.42, "2018: limits cut to\n20k and 30k", ha="center", va="bottom", fontsize=8, color=SUB)
    ax.set_ylabel("Contracts in the band just below / just above")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) if y % 2 == 0 else "" for y in years])
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    ax.set_ylim(0.4, 120)
    finish(
        fig,
        "fig2_ratio_by_year",
        "The pile-up starts the year the limit moved",
        "Contracts in the band below each limit divided by contracts in the band above, by signing year (bands of EUR 500 at\n20k and 30k, 1,000 at 75k, 2,500 at 150k). Blue: limits created in 2018. Orange: limits in both regimes",
    )


def fig3(r):
    rows = r["groups"]
    names = {
        "municipality under 10k": "Municipalities under 10k people",
        "municipality 10k-25k": "Municipalities 10k-25k",
        "municipality 25k-100k": "Municipalities 25k-100k",
        "municipality 100k+": "Municipalities 100k+",
        "parish": "Parishes",
        "municipal_other": "Municipal companies and services",
        "education": "Schools and universities",
        "health": "Hospitals and health bodies",
        "other": "Central government and other bodies",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    fig.subplots_adjust(top=0.82, wspace=0.08)
    ypos = np.arange(len(rows))[::-1]
    ax = axes[0]
    for y, x in zip(ypos, rows, strict=True):
        ax.plot([x["pile_lo"], x["pile_hi"]], [y, y], color=BLUE, lw=2)
        ax.scatter(x["pile"], y, color=BLUE, s=40, zorder=3)
        ax.text(x["pile_hi"] + 0.1, y, f"{x['pile']:.1f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(1, color=GREY, lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([names[x["group"]] for x in rows])
    ax.set_xlabel("EUR 19-20k contracts / 2012-2017 shape")
    ax.set_title("How strong the pile-up is", loc="left", fontsize=10.5)
    ax.set_xlim(0, 6.8)
    ax = axes[1]
    for y, x in zip(ypos, rows, strict=True):
        ax.barh(y, 100 * x["ad_value"], color=ORANGE, height=0.6)
        ax.text(
            100 * x["ad_value"] + 0.6,
            y,
            f"{100 * x['ad_value']:.0f}% of value, {100 * x['ad_count']:.0f}% of contracts",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_xlabel("Share bought by value-based direct award (%)")
    ax.set_title("How much it buys by direct award", loc="left", fontsize=10.5)
    ax.set_xlim(0, 70)
    finish(
        fig,
        "fig3_who_piles_up",
        "Every kind of local buyer piles up; parishes lean most on direct awards",
        "Goods and services, mainland. Left: 2018-2026 against 2012-2017, 95% intervals from a Poisson bootstrap.\nRight: 2019-2025. Municipal population from INE (2023)",
        SOURCE_BASE.replace("author's", "INE; author's"),
    )


def fig4(r):
    labels = ["1", "2", "3", "4", "5", "6+"]
    keys = ["b2", "b3", "b4", "b5", "b6plus"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(top=0.80, wspace=0.25)
    ax = axes[0]
    for fam, colour, off, lab in (("goods_services", BLUE, -0.1, "Goods and services"), ("works", ORANGE, 0.1, "Works")):
        g = r["prices"][fam]
        est = [0.0] + [g[k][0] for k in keys]
        ci = [0.0] + [g[k][1] for k in keys]
        x = np.arange(6) + off
        ax.errorbar(x, est, yerr=ci, color=colour, marker="o", ms=6, lw=2, capsize=3, label=lab)
        ax.text(x[-1] + 0.15, est[-1], f"{est[-1]:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Proposals received")
    ax.set_ylabel("Price relative to a single proposal (%)")
    ax.set_title("What each extra proposal is worth", loc="left", fontsize=10.5)
    ax.legend(loc="lower left", frameon=False)
    ax = axes[1]
    dist = r["prices"]["cp_distribution"]
    ks = sorted(dist, key=float)
    vals = [100 * dist[k] for k in ks]
    ax.bar(range(len(ks)), vals, color=BLUE, width=0.75)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(["none\nrecorded" if float(k) == 0 else ("6+" if float(k) == 6 else str(int(float(k)))) for k in ks])
    ax.set_xlabel("Proposals received")
    ax.set_ylabel("Share of prior consultations (%)")
    ax.set_title("What a prior consultation draws", loc="left", fontsize=10.5)
    finish(
        fig,
        "fig4_value_of_a_bid",
        "Competition lowers prices, but the step above direct award draws few bids",
        "Left: log of contract price over base price on proposal dummies, with buyer and CPV-division x year fixed effects;\n95% intervals clustered by buyer (2018 code, single lot). Right: prior consultations 2019-2025",
    )


def fig5(r):
    cap = r["cap"]
    kinds = {
        "parish": "Parishes",
        "health": "Hospitals and health bodies",
        "municipality": "Municipalities",
        "education": "Schools and universities",
        "other": "Central government and other bodies",
        "municipal_other": "Municipal companies and services",
    }
    items = sorted(cap["by_kind"].items(), key=lambda kv: kv[1])
    rep = r["repetition"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(top=0.80, wspace=0.55)
    ax = axes[0]
    ax.barh(range(len(items)), [100 * v for _, v in items], color=ORANGE, height=0.6)
    for i, (_, v) in enumerate(items):
        ax.text(100 * v + 0.5, i, f"{100 * v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([kinds[k] for k, _ in items])
    overall = cap["by_digits"]["3"]["share"] if "3" in cap["by_digits"] else cap["by_digits"][3]["share"]
    ax.axvline(100 * overall, color=INK, ls="--", lw=1)
    ax.set_ylim(-1.0, len(items) - 0.4)
    ax.text(100 * overall + 0.4, -0.8, f"all buyers {100 * overall:.0f}%", fontsize=8, color=INK)
    ax.set_xlabel("Value-based direct awards to a firm already at the cap (%)")
    ax.set_title("Article 113(2) cap, 2020-2025", loc="left", fontsize=10.5)
    ax = axes[1]
    order = ["direct award by value", "prior consultation by value", "tender (open or restricted)", "material criteria"]
    short = ["Direct award\nby value", "Prior\nconsultation", "Tender", "Material\ncriteria"]
    x = np.arange(len(order))
    obs = [100 * rep[k]["observed"] for k in order]
    exp = [100 * rep[k]["expected"] for k in order]
    ax.bar(x - 0.18, obs, width=0.34, color=BLUE, label="Same supplier as before")
    ax.bar(x + 0.18, exp, width=0.34, color=GREY, label="Expected from other buyers' choices")
    for i in range(len(order)):
        ax.text(x[i] - 0.18, obs[i] + 1, f"{obs[i]:.0f}", ha="center", fontsize=8, color=INK)
        ax.text(x[i] + 0.18, exp[i] + 1, f"{exp[i]:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Contracts (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("Repetition against the market, 2019-2025", loc="left", fontsize=10.5)
    finish(
        fig,
        "fig5_repeat_suppliers",
        "Repeat suppliers: the legal cap is often exceeded, but tenders repeat too",
        "Left: 'same type' = first three CPV digits; window = current and two previous years; a pattern, not a finding of breach.\nRight: market = CPV division x district of execution",
    )


def fig6(r):
    mat = r["material"]
    years = list(range(2019, 2026))

    def get(d, y):
        return d.get(str(y), d.get(y, 0.0)) / 1e9

    urgent = [get(mat["urgent"], y) for y in years]
    exclusive = [get(mat["exclusive"], y) for y in years]
    total = [get(mat["by_year"], y) for y in years]
    other = [t - u - e for t, u, e in zip(total, urgent, exclusive, strict=True)]
    vd = r["vd_by_year"]
    value_direct = [get(vd, y) for y in years]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    fig.subplots_adjust(top=0.82)
    x = np.arange(len(years))
    ax.bar(x - 0.21, value_direct, width=0.38, color=BLUE, label="Direct awards by value (under the limits)")
    b1 = ax.bar(x + 0.21, exclusive, width=0.38, color=ORANGE, label="Material criteria: only one possible supplier")
    b2 = ax.bar(x + 0.21, urgent, width=0.38, bottom=exclusive, color="#e8b07a", label="Material criteria: urgency")
    ax.bar(
        x + 0.21,
        other,
        width=0.38,
        bottom=[a + b for a, b in zip(exclusive, urgent, strict=True)],
        color=GREY,
        label="Material criteria: other grounds",
    )
    del b1, b2
    for i in range(len(years)):
        ax.text(x[i] + 0.21, total[i] + 0.03, f"{total[i]:.1f}", ha="center", fontsize=8.5, color=INK)
        ax.text(x[i] - 0.21, value_direct[i] + 0.03, f"{value_direct[i]:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("EUR bn a year")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_ylim(0, max(total) * 1.35)
    finish(
        fig,
        "fig6_material_criteria",
        "The money in direct awards is outside the value limits",
        "Mainland contracts under the 2018 code by legal basis, value per signing year. Material criteria are articles 24-27\nof the code, which set no value limit; 96% of these contracts are direct awards",
    )


def fig7(r):
    ppp = {int(k): v for k, v in r["ppp"].items()}
    years = sorted(ppp)
    highlight = {"PT": BLUE, "HU": ORANGE, "SK": ORANGE}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    fig.subplots_adjust(top=0.82)
    labels = []
    for geo in panel.EU27:
        vals = [ppp[y].get(geo) for y in years]
        if all(v is None or v != v or v == 0 for v in vals):
            continue
        colour = highlight.get(geo, LIGHT)
        lw = 2.4 if geo in highlight else 1.1
        ax.plot(years, [np.nan if v is None else v for v in vals], color=colour, lw=lw, ls="--" if geo == "SK" else "-")
        last = vals[-1]
        if geo in highlight or geo == "LV":
            labels.append([last, panel.NAMES[geo]])
    labels.sort()
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 0.12)
    for y, name in labels:
        ax.text(years[-1] + 0.2, y, name, va="center", fontsize=8.5, color=INK)
    ax.set_xlim(years[0], years[-1] + 2.2)
    ax.set_ylabel("Adjusted capital value, % of GDP")
    ax.set_xticks(years[::2])
    finish(
        fig,
        "fig7_ppp_off_balance",
        "Portugal holds the EU's largest stock of PPPs off the government balance sheet",
        "Adjusted capital value of PPPs recorded off the general government balance sheet. Grey: other member states;\nnine report none in any year. Slovakia's line starts at zero in 2010",
        "Source: Eurostat gov_cl_ppp (updated 2 Feb 2026). Diogo Ribeiro.",
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    df = panel.contracts()
    m = df[df["mainland"] & df["price"].notna() & (df["price"] > 0)]
    goods = m[m["family"] == "goods_services"]
    works = m[m["family"] == "works"]
    fig1(goods, works)
    fig2(r)
    fig3(r)
    fig4(r)
    fig5(r)
    fig6(r)
    fig7(r)


if __name__ == "__main__":
    main()
