"""Plot the sector decomposition in Medium and print layouts."""
from __future__ import annotations

import csv

import figures as f
import matplotlib.pyplot as plt

from sector_decomposition import GEOS, NAMES, RESULTS, SECTORS


def read_rows(name: str) -> list[dict[str, str]]:
    """Read the computed decomposition, not an independent data source."""
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summary_figure(rows: list[dict[str, str]]) -> None:
    """Compare within-sector, reallocation and residual contributions."""
    selected = {
        row["geo"]: row for row in rows
        if (row["start"], row["end"], row["method"]) == ("2000", "2024", "annual")
    }
    if set(selected) != set(GEOS):
        raise ValueError("Missing summary rows")
    fig, ax = plt.subplots(figsize=(117/25.4, 3.8) if f.PRINT else (9, 5),
                           layout="constrained")
    fields = ("within_pp", "reallocation_pp", "residual_pp")
    labels = ("Within industry", "Reallocation of hours", "Chain-link residual")
    colours = ("#007F86", "#C44355", "#707070")
    positions = list(range(len(GEOS)))
    for i, (field, label, colour) in enumerate(zip(fields, labels, colours, strict=True)):
        ax.barh([p+(i-1)*.23 for p in positions],
                [float(selected[g][field]) for g in GEOS],
                height=.21, color=colour, label=label)
    ax.set_yticks(positions, [f.NAMES[g] for g in GEOS])
    ax.invert_yaxis()
    ax.axvline(0, color="0.5", linewidth=.7)
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    ax.set(xlabel="Contribution to hourly GVA growth (percentage points)",
           title="Where productivity growth came from, 2000–2024")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18),
              ncol=1 if f.PRINT else 3, frameon=False)
    f.save(fig, "fig11_sector_decomposition")


def industry_figure(rows: list[dict[str, str]]) -> None:
    """Report all 20 sector contributions for the principal country comparison."""
    selected = {
        (r["geo"], r["sector"]): r for r in rows
        if (r["start"], r["end"], r["method"]) == ("2000", "2024", "annual")
        and r["geo"] in ("PT", "PL")
    }
    if set(selected) != {(g, s) for g in ("PT", "PL") for s in SECTORS}:
        raise ValueError("Missing sector contributions")
    fig, axes = plt.subplots(
        2 if f.PRINT else 1, 1 if f.PRINT else 2,
        figsize=(117/25.4, 9.0) if f.PRINT else (11.4, 7.5),
        sharex=True, layout="constrained",
    )
    pos = list(range(len(SECTORS)))
    for ax, geo in zip(axes, ("PT", "PL"), strict=True):
        for offset, field, label, colour in (
            (-.18, "within_pp", "Within", "#007F86"),
            (.18, "reallocation_pp", "Reallocation", "#C44355"),
        ):
            ax.barh([p+offset for p in pos],
                    [float(selected[geo, s][field]) for s in SECTORS],
                    height=.32, label=label, color=colour)
        ax.set_yticks(pos, [f"{s}: {NAMES[s]}" for s in SECTORS], fontsize=6 if f.PRINT else 8)
        ax.invert_yaxis()
        ax.axvline(0, color="0.5", linewidth=.7)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.set(title=f.NAMES[geo], xlabel="Contribution (percentage points)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    fig.suptitle("Industry contributions to hourly GVA growth, 2000–2024")
    f.save(fig, "fig12_sector_contributions")


def main() -> None:
    """Render the two figures from the reproduced shift-share tables."""
    f.configure()
    summary_figure(read_rows("sector_decomposition.csv"))
    industry_figure(read_rows("sector_contributions.csv"))


if __name__ == "__main__":
    main()
