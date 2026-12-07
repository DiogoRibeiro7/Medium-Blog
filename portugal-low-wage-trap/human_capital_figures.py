"""Render human-capital and migration evidence in Medium and print layouts."""
from __future__ import annotations

import matplotlib.pyplot as plt

import analysis as a
import figures as f

YEARS = tuple(range(2000, 2025))
GEOS = ("PT", "PL", "CZ", "ES", "DE", "EU27_2020")


def lines(ax, panel: a.Panel, field: str, geos: tuple[str, ...]) -> None:
    """Preserve absent observations as gaps and highlight Portugal and Poland."""
    for geo in geos:
        ax.plot(YEARS, f.numeric(a.series(panel, geo, field, YEARS)),
                color=f.COLOURS[geo], label=f.NAMES[geo],
                linewidth=2.2 if geo in ("PT", "PL") else 1.0,
                linestyle="--" if geo == "EU27_2020" else "-")
    ax.set_xticks((2000, 2008, 2016, 2024))
    ax.set_xlabel("Year")
    f.style(ax)


def education(panel: a.Panel) -> None:
    """Compare tertiary attainment among younger and older adults."""
    fig, axes = plt.subplots(
        2 if f.PRINT else 1, 1 if f.PRINT else 2,
        figsize=(117/25.4, 5.9) if f.PRINT else (10.4, 4.5),
        layout="constrained",
    )
    for ax, age, title in zip(axes, ("Y25-34", "Y55-64"),
                              ("Adults aged 25–34", "Adults aged 55–64"), strict=True):
        lines(ax, panel, "tertiary_"+age, GEOS)
        ax.set(title=title, ylabel="Tertiary attainment (%)")
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18),
                   ncol=3, frameon=False)
    fig.suptitle("Educational attainment across generations")
    f.save(fig, "fig8_education_cohorts")


def occupations(panel: a.Panel) -> None:
    """Compare occupational composition of graduates and all employed people."""
    fig, axes = plt.subplots(
        2 if f.PRINT else 1, 1 if f.PRINT else 2,
        figsize=(117/25.4, 5.9) if f.PRINT else (10.4, 4.5),
        layout="constrained",
    )
    for ax, field, title in zip(
        axes, ("isco1_3_share_tertiary_employed", "isco1_3_share_all_employed"),
        ("Tertiary-educated employees and other workers", "All employed people"), strict=True,
    ):
        lines(ax, panel, field, GEOS)
        ax.set(title=title, ylabel="In ISCO groups 1–3 (%)", xlim=(2011, 2024))
        ax.set_xticks((2011, 2015, 2019, 2024))
        ax.set_ylim(0, 100)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18),
                   ncol=3, frameon=False)
    fig.suptitle("Managers, professionals and associate professionals")
    f.save(fig, "fig9_occupational_structure")


def migration(panel: a.Panel) -> None:
    """Plot annual emigration counts normalized by total resident population."""
    fig, ax = plt.subplots(
        figsize=(117/25.4, 3.7) if f.PRINT else (8.5, 4.8),
        layout="constrained",
    )
    lines(ax, panel, "emigration_national_per_1000_residents", GEOS[:-1])
    ax.set(title="Recorded emigration of nationals",
           ylabel="Departures per 1,000 total residents")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18),
              ncol=3, frameon=False)
    f.save(fig, "fig10_national_emigration")


def main() -> None:
    f.configure()
    panel = a.load_panel("human_capital_panel", ("geo", "year"))
    education(panel)
    occupations(panel)
    migration(panel)


if __name__ == "__main__":
    main()
