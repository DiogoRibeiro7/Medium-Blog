"""Draw the article's figures, once for Medium and once for print.

    python figures.py

Every fit is recomputed from the pinned data with the same code as carbon_numbers.py. Medium versions (PNG, with
title, subtitle and credit) go to ``publication_figures/``. Print versions (PDF, 4.6 inches wide, no title) go to
``figures/print/``; their captions belong to the book's LaTeX source.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as A  # noqa: E402
import data as D  # noqa: E402
import methods as M  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_MEDIUM = HERE / "publication_figures"
OUT_PRINT = HERE / "figures" / "print"

INK, INK2, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#cfcdc4"
SC, SDID, DID = "#257de0", "#f47230", "#898781"  # categorical slots 1 and 2, DiD in neutral grey
CREDIT = (
    "Data: U.S. EIA, state electricity tables (emissions 1990-2024, generation, retail sales); DESNZ, final UK greenhouse gas"
    " emissions 1990-2024 (OGL v3.0);\nEurostat, env_air_gge (CRF 1.A.1.a); Ember, yearly electricity data, 8 Dec 2026"
    " (CC BY 4.0)."
)
CODE = "Code: Medium-Blog/carbon-pricing-power-emissions. Figure: Diogo Ribeiro."
BASE = {
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "legend.frameon": False,
}
MEDIUM = {**BASE, "font.size": 10, "savefig.dpi": 200}
PRINT = {**BASE, "font.size": 7.5, "savefig.dpi": 600, "axes.linewidth": 0.6, "lines.linewidth": 1.1}
NAMES = ("fig1_two_pasts", "fig2_event_study", "fig3_three_counterfactuals", "fig4_placebo_gaps", "fig5_where_tonnes_went")


def frame(fig, title: str, subtitle: str, top_in: float = 0.95, bottom_in: float = 0.95) -> None:
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    fig.text(0.01, 1 - 0.08 / h, title, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.38 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.01, 0.08 / h, CREDIT + "\n" + CODE, fontsize=6.5, color=MUTED, ha="left", va="bottom", linespacing=1.4)


def save(fig, name: str, medium: bool) -> None:
    if medium:
        OUT_MEDIUM.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_MEDIUM / f"{name}.png")
    else:
        OUT_PRINT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_PRINT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def spread(values: list[float], gap: float) -> list[float]:
    """Label positions at least gap apart, as close as possible to the values, in the input order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (sum(pos) - sum(values[i] for i in order)) / len(pos)
    pos = [x - shift for x in pos]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def index(series: pd.Series, base: list[int]) -> pd.Series:
    """Level relative to the mean over base years, = 100 (series in Mt)."""
    return 100 * series / series[base].mean()


def label_ends(ax, x: float, items: list[tuple[float, str, str]], gap: float, medium: bool) -> None:
    ys = spread([v for v, _, _ in items], gap)
    for (_, text, colour), y in zip(items, ys, strict=True):
        ax.text(x, y, text, color=colour, fontsize=8 if medium else 6.2, va="center", ha="left")


# --------------------------------------------------------------------------------------------------------------------


def fig1(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2) if medium else (4.6, 2.3))
    us = A.us_wide()
    rg, dn = us[D.RGGI_ALWAYS].sum(axis=1), us[A.us_donors()].sum(axis=1)
    eu = A.eu_wide()
    uk, ed = eu["UK"].loc[2000:], eu[A.eu_donors()].sum(axis=1).loc[2000:]
    panels = (
        ("United States", A.US_PRE, rg, dn, "RGGI-9", f"{len(A.us_donors())} donor states", 2009, 1990),
        ("Europe", A.UK_PRE, uk, ed, "United Kingdom", f"{len(A.eu_donors())} EU donors", 2013, 2000),
    )
    for ax, (title, pre, t, c, tl, cl, start, x0) in zip(axes, panels, strict=True):
        it, ic = index(t, pre), index(c, pre)
        ax.axvspan(start - 0.5, 2024.5, color="#f4f3ee", zorder=0)
        ax.plot(ic.index, ic.values, color=MUTED, linewidth=1.6)
        ax.plot(it.index, it.values, color=SC if title == "Europe" else SDID, linewidth=2.0)
        ax.axhline(100, color=GRID, linewidth=0.8, zorder=0)
        tcol = SC if title == "Europe" else SDID
        fs = 8 if medium else 6.2
        if title == "Europe":
            ax.text(2014.2, 88, cl, color=INK2, fontsize=fs, ha="left")
            ax.text(2015.6, 18, tl, color=tcol, fontsize=fs, ha="left")
        else:
            ax.text(1990.3, 113, tl, color=tcol, fontsize=fs, ha="left")
            ax.text(1990.3, 75, cl, color=INK2, fontsize=fs, ha="left")
        ax.set_xlim(x0 - 0.5, 2024.5)
        ax.set_ylim(15, 125)
        ax.set_title(title, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.text(
            start - 0.2,
            121,
            "RGGI starts" if start == 2009 else "Carbon Price Support",
            fontsize=7 if medium else 5.6,
            color=INK2,
        )
        ax.set_ylabel(f"CO2, pre-{start} mean = 100")
        grid(ax)
    fig.subplots_adjust(wspace=0.3)
    if medium:
        frame(
            fig,
            "Two treated units with different pasts",
            "Power-sector CO2 of the treated unit and of the donors' total, each relative to its own pre-policy mean."
            "\nThe RGGI states were already falling away from the donors before 2009. The UK tracked its donors until 2013.",
        )
    save(fig, NAMES[0], medium)


def fig2(r: dict, medium: bool) -> None:
    es = r["event"]
    k = np.array([int(n[1:]) for n in es.coef.index])
    b, se = es.coef.to_numpy(), es.se.to_numpy()
    k = np.append(k, -1)
    b, se = np.append(b, 0.0), np.append(se, 0.0)
    order = np.argsort(k)
    k, b, se = k[order], b[order], se[order]
    fig, ax = plt.subplots(figsize=(9.2, 4.4) if medium else (4.6, 2.4))
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(-0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    pre = k < 0
    for mask, colour in ((pre, MUTED), (~pre, SDID)):
        ax.errorbar(k[mask], b[mask], yerr=1.96 * se[mask], fmt="o", color=colour, ecolor=colour, elinewidth=1.0,
                    markersize=5 if medium else 3, capsize=0)  # fmt: skip
    ax.text(-0.7, ax.get_ylim()[1] * 0.92, "before 2009", ha="right", fontsize=8 if medium else 6, color=INK2)
    ax.text(-0.3, ax.get_ylim()[1] * 0.92, "RGGI in force", ha="left", fontsize=8 if medium else 6, color=INK2)
    ax.set_xticks(k)
    ax.set_xticklabels(
        [("≤" if v == k.min() else "≥" if v == k.max() else "") + f"{v:+d}" for v in k], fontsize=7.5 if medium else 5.5
    )
    ax.set_xlabel("years since 2009 (2008 is the reference, set to zero)")
    ax.set_ylabel("log points, RGGI states minus donors")
    grid(ax)
    if medium:
        frame(
            fig,
            "The gap began to open before the first allowance was surrendered",
            "Event-study coefficients of the eight RGGI states with fossil plants against 33 donor states, state and year"
            "\nfixed effects, log power-sector CO2, 95% intervals from standard errors clustered by state.",
        )
    save(fig, NAMES[1], medium)


def fig3(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4) if medium else (4.6, 2.4))
    for ax, key, title, x0, start in ((axes[0], "rggi", "RGGI-9", 1990, 2009), (axes[1], "uk", "United Kingdom", 2000, 2013)):
        fits = r[key]
        obs = fits["SC"].treated
        base = obs[fits["SC"].pre].mean()
        ax.axvspan(start - 0.5, 2024.5, color="#f4f3ee", zorder=0)
        items = []
        for m, colour, style in (("DiD", DID, (0, (4, 2))), ("SC", SC, "-"), ("SDID", SDID, "-")):
            f = fits[m]
            path = f.synthetic.copy()
            if f.time_weights is not None:  # SDID: the counterfactual is shifted to the weighted pre-period baseline
                path = path + float((f.time_weights * f.gap[f.pre]).sum())
            y = 100 * np.exp(path - base)
            y = y.loc[x0:]
            ax.plot(y.index, y.values, color=colour, linewidth=1.4, linestyle=style)
            items.append((y.iloc[-1], m, colour))
        yo = 100 * np.exp(obs - base).loc[x0:]
        ax.plot(yo.index, yo.values, color=INK, linewidth=2.1)
        items.append((yo.iloc[-1], "observed", INK))
        label_ends(ax, 2024.6, items, 7, medium)
        ax.set_xlim(x0 - 0.5, 2029.5 if key == "rggi" else 2030.5)
        ax.set_ylim(15 if key == "uk" else 40, None)
        ax.set_title(title, fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_ylabel(f"CO2, pre-{start} mean = 100")
        grid(ax)
    fig.subplots_adjust(wspace=0.28 if medium else 0.45)
    if medium:
        frame(
            fig,
            "Three weightings of the same donors, three counterfactuals",
            "Observed emissions and the paths implied by difference in differences (equal weights), synthetic control and"
            "\nsynthetic difference in differences. The distance after the policy is each method's estimate.",
        )
    save(fig, NAMES[2], medium)


def fig4(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4) if medium else (4.6, 2.4), sharey=True)
    for ax, key, title, colour, start in (
        (axes[0], "rggi_placebo", "RGGI-9", SDID, 2009),
        (axes[1], "uk_placebo", "United Kingdom", SC, 2013),
    ):
        t = r[key]
        treated = t.index[0]
        limit = 5 * t.loc[treated, "pre_rmspe"]
        kept = t[(t["pre_rmspe"] <= limit) & (t.index != treated)]
        x0 = 1990 if key.startswith("rggi") else 2000
        for _, row in kept.iterrows():
            g = row["gap"].loc[x0:]
            ax.plot(g.index, 100 * g.values, color=FAINT, linewidth=0.8)
        g = t.loc[treated, "gap"].loc[x0:]
        ax.plot(g.index, 100 * g.values, color=colour, linewidth=2.2)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.axvline(start - 0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_title(f"{title} and {len(kept)} placebos", fontsize=9.5 if medium else 7.5, color=INK, loc="left")
        ax.set_ylim(-90, 70)
        grid(ax)
    axes[0].set_ylabel("synthetic-control gap, log points x 100")
    fig.subplots_adjust(wspace=0.12)
    if medium:
        frame(
            fig,
            "Is the treated gap unusual among units that were not treated?",
            "Each grey line refits the synthetic control with one donor as if it had been treated. Placebos whose fit before"
            "\nthe policy is more than five times worse than the treated unit's are left out.",
        )
    save(fig, NAMES[3], medium)


def fig5(r: dict, medium: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2) if medium else (4.6, 2.3))
    ax = axes[0]
    gen, sales = A.us_series("gen")[D.RGGI_ALWAYS].sum(axis=1), A.us_series("sales")[D.RGGI_ALWAYS].sum(axis=1)
    share = 100 * (sales - gen) / sales
    ax.axvspan(2008.5, 2024.5, color="#f4f3ee", zorder=0)
    ax.plot(share.index, share.values, color=SDID, linewidth=2.0)
    ax.set_title("RGGI-9: net imports, % of retail sales", fontsize=9.5 if medium else 7.5, color=INK, loc="left")
    ax.set_xlim(1989.5, 2024.5)
    ax.set_ylim(0, 20)
    ax.set_ylabel("retail sales minus generation, %")
    grid(ax)
    ax = axes[1]
    mix = D.ember_mix()
    coal = mix.pivot(index="year", columns="geo", values="coal_share").loc[2000:2024]
    synth = 100 * A.weighted(coal, r["uk"]["SC"].weights)
    ax.axvspan(2012.5, 2024.5, color="#f4f3ee", zorder=0)
    ax.plot(synth.index, synth.values, color=MUTED, linewidth=1.6, linestyle=(0, (4, 2)))
    ax.plot(coal.index, 100 * coal["UK"].values, color=SC, linewidth=2.0)
    fs = 8 if medium else 6.2
    ax.text(2004.5, 38.5, "UK", color=SC, fontsize=fs, ha="center")
    ax.text(2000.3, 24, "donors, SC weights", color=INK2, fontsize=fs, ha="left")
    ax.set_title("UK: coal, % of generation", fontsize=9.5 if medium else 7.5, color=INK, loc="left")
    ax.set_xlim(1999.5, 2024.5)
    ax.set_ylim(0, 45)
    ax.set_ylabel("% of generation")
    grid(ax)
    fig.subplots_adjust(wspace=0.28)
    if medium:
        frame(
            fig,
            "Where the tonnes went",
            "Left: the RGGI states bought more of their power from neighbours after 2008. Right: UK coal against the same"
            "\nsynthetic-control weights applied to the donors' coal shares (Ember generation data).",
        )
    save(fig, NAMES[4], medium)


def results() -> dict:
    long = A.us_long()
    d, names = M.event_dummies(long, 2009, "treated", -10, 10)
    rg, uk = A.rggi(), A.uk()
    return {
        "event": M.twfe(d, "ly", names),
        "rggi": {m: rg.fit(m) for m in ("DiD", "SC", "SDID")},
        "uk": {m: uk.fit(m) for m in ("DiD", "SC", "SDID")},
        "rggi_placebo": M.placebos(rg.panel, rg.treated, rg.pre, rg.post, "SC"),
        "uk_placebo": M.placebos(uk.panel, uk.treated, uk.pre, uk.post, "SC"),
    }


def main() -> None:
    r = results()
    for medium, style in ((True, MEDIUM), (False, PRINT)):
        with plt.rc_context(style):
            for f in (fig1, fig2, fig3, fig4, fig5):
                f(r, medium)


if __name__ == "__main__":
    main()
