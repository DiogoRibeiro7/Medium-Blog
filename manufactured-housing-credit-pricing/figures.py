"""Render the pilot's observed pricing medians for Medium and print."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    data = json.loads(Path("results/pilot.json").read_text(encoding="utf-8"))
    groups = data["primary_by_collateral"]
    print_media = os.environ.get("BOOKFIG_MEDIA") == "print"
    plt.rcParams.update({"font.size": 7 if print_media else 10})
    fig, axes = plt.subplots(1, 2, figsize=(117 / 25.4, 2.6) if print_media else (9, 4))
    categories = ["home_and_land", "chattel"]
    labels = ["Home + land", "Home only"]
    for ax, field, title in zip(axes, ["interest_rate", "rate_spread"],
                                ["Interest rate (%)", "APR − APOR (pp)"], strict=True):
        values = [groups[k]["originated_numeric"][field]["median"] for k in categories]
        counts = [groups[k]["originated_numeric"][field]["n"] for k in categories]
        if any(value is None for value in values):
            raise ValueError("Missing median; do not generate a misleading chart")
        ax.bar(labels, values, color=["#37728A", "#AF663D"])
        ax.set_title(title)
        ax.axhline(0, color="black", linewidth=0.6)
        for i, (value, n) in enumerate(zip(values, counts, strict=True)):
            ax.annotate(f"{value:.2f}\nn={n:,}", (i, value),
                        xytext=(0, 3 if value >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if value >= 0 else "top")
        ax.margins(y=0.30)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("2019 manufactured-home purchase originations")
    fig.text(0.5, 0.01, "Source: FFIEC public HMDA; observed, unadjusted medians.", ha="center",
             fontsize=6 if print_media else 8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    output = Path("figures")
    output.mkdir(exist_ok=True)
    suffix = "pdf" if print_media else "png"
    fig.savefig(output / f"fig1_pilot_pricing.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
