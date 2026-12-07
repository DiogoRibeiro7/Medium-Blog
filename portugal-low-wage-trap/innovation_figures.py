"""Render innovation figures in both Medium and print layouts."""
from __future__ import annotations

import matplotlib.pyplot as plt

import analysis as a
import figures as f

YEARS = tuple(range(1995, 2025))
COUNTRIES = ("PRT", "POL", "CZE", "ESP", "DEU", "JPN", "USA")
NAMES = dict(zip(COUNTRIES, ("Portugal", "Poland", "Czechia", "Spain",
                             "Germany", "Japan", "United States"), strict=True))
COLORS = {"PRT": "#007F86", "POL": "#C44355", "CZE": "#707070", "ESP": "#A97B34",
          "DEU": "#5D6A9A", "JPN": "#B279A2", "USA": "#4C78A8"}


def rd_paths(panel: a.Panel) -> None:
    """Contrast the timing of total and business-performed R&D."""
    fig, axes = plt.subplots(2 if f.PRINT else 1, 1 if f.PRINT else 2,
                             figsize=(117/25.4, 5.7) if f.PRINT else (10.4, 4.3),
                             layout="constrained")
    for ax, column, title in zip(axes, ("oecd_gerd", "oecd_berd"),
                                 ("Total R&D", "Business-performed R&D"), strict=True):
        for c in COUNTRIES:
            ax.plot(YEARS, f.numeric(a.series(panel, c, column, YEARS)),
                    label=NAMES[c], color=COLORS[c],
                    linewidth=2.2 if c in ("PRT", "POL") else 1.)
        ax.set(title=title, xlabel="Year", ylabel="% of GDP")
        ax.set_xticks((1995, 2005, 2015, 2024))
        f.style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    fig.suptitle("Research expenditure, 1995–2024")
    f.save(fig, "fig5_rd_intensity")


def rd_comparison(panel: a.Panel) -> None:
    """Compare same-year levels; flag provisional and estimated values."""
    fig, ax = plt.subplots(figsize=(117/25.4, 3.8) if f.PRINT else (8.5, 4.8),
                           layout="constrained")
    pos = list(range(len(COUNTRIES)))
    for offset, field, label, colour in (
        (-.18, "oecd_gerd", "Total R&D", "#5D6A9A"),
        (.18, "oecd_berd", "Business-performed R&D", "#007F86"),
    ):
        vals = [a.value(panel[c, "2024"], field) for c in COUNTRIES]
        ax.barh([p+offset for p in pos], f.numeric(vals), height=.32, label=label, color=colour)
    labels = []
    for c in COUNTRIES:
        row = panel[c, "2024"]
        flags = sorted(set((row["oecd_gerd_status"]+"|"+row["oecd_berd_status"]).split("|"))-{""})
        labels.append(NAMES[c]+(" ("+", ".join(flags)+")" if flags else ""))
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set(xlabel="% of GDP", title="Research expenditure, 2024")
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False)
    f.save(fig, "fig6_rd_2024")


def research_activity(panel: a.Panel) -> None:
    """Plot researcher density and resident filings with separate scales."""
    fig, axes = plt.subplots(2 if f.PRINT else 1, 1 if f.PRINT else 2,
                             figsize=(117/25.4, 5.7) if f.PRINT else (10.4, 4.3),
                             layout="constrained")
    for ax, column, title in zip(
        axes, ("researchers_per_million", "resident_patents_per_million"),
        ("Researchers in R&D", "Resident patent applications"), strict=True,
    ):
        for c in COUNTRIES:
            ax.plot(YEARS, f.numeric(a.series(panel, c, column, YEARS)),
                    label=NAMES[c], color=COLORS[c],
                    linewidth=2.2 if c in ("PRT", "POL") else 1.)
        ax.set(title=title, xlabel="Year", ylabel="Per million residents")
        ax.set_xticks((1995, 2005, 2015, 2024))
        f.style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    fig.suptitle("Research personnel and patent filing activity")
    f.save(fig, "fig7_researchers_patents")


def main() -> None:
    """Render the three figures from the validated innovation panel."""
    f.configure()
    panel = a.load_panel("innovation_panel", ("country", "year"))
    rd_paths(panel)
    rd_comparison(panel)
    research_activity(panel)


if __name__ == "__main__":
    main()
