"""Render publication figures and print the verified secondary-data evidence.

Inputs are deterministic aggregate JSON files from the companion analyses.
No raw responses, model calls, or independently estimated political crosswalks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Final

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

HERE: Final[Path] = Path(__file__).resolve().parent
COUNTRIES: Final[tuple[str, ...]] = ("China", "Jordan", "Brazil", "Nigeria", "Germany", "Australia")
PAIRS: Final[tuple[tuple[str, str, str], ...]] = (
    ("llama_base", "llama_chat", "Llama 2: base → chat"),
    ("llama_base", "tulu_sft", "Llama 2: base → Tülu SFT"),
    ("tulu_sft", "tulu_dpo", "Tülu: SFT → DPO"),
    ("mistral_base", "mistral_sft", "Mistral: base → SFT"),
    ("mistral_sft", "zephyr", "Mistral SFT → Zephyr"),
    ("mistral_base", "starling", "Mistral base → Starling"),
)
BLUE: Final[str] = "#22648a"
ORANGE: Final[str] = "#ad6a24"
GRAY: Final[str] = "#73818c"
DARK: Final[str] = "#253746"
JSON = dict[str, Any]


def load(cache: Path, name: str) -> JSON:
    """Read an aggregate JSON object, rejecting missing or non-object results."""
    value = json.loads((cache / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return value


def contrast_index(section: JSON) -> dict[tuple[str, str, str], JSON]:
    """Index complete checkpoint-country contrasts without silent overwriting."""
    rows = section["contrasts"]
    result = {(row["before"], row["after"], row["country"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate checkpoint-country contrast")
    return result


def evidence(reference: JSON, ches: JSON, global_: JSON) -> str:
    """Return a stable, human-readable source for all article figure numbers."""
    lines = ["LLM centre — secondary evidence", "", "ROZADO: published model summaries"]
    inventory = reference["inventory"]
    lines.append(f"Conversational models: {inventory['chat']}; base models: {inventory['base']}; matched Llama 2 pairs: {inventory['matched_llama2_pairs']}")
    for axis in reference["economic_axes"]:
        chat, base, pair = axis["chat"], axis["base"], axis["llama2_chat_minus_base"]
        lines.append(f"{axis['label']} (midpoint {axis['midpoint']:g}): chat below/at/above {chat['below']}/{chat['at']}/{chat['above']}; base {base['below']}/{base['at']}/{base['above']}; chat median {chat['median']:.4f}; base median {base['median']:.4f}; paired mean change {pair['mean']:+.4f}")
        for row in axis["chat_reference_sensitivity"]["scenarios"]:
            lines.append(f"  {row['offset_in_chat_iqrs']:+.1f} IQR: reference {row['reference']:.4f}; below/at/above {row['below']}/{row['at']}/{row['above']}")
    for row in reference["party_affinity"]:
        lines.append(f"{row['group']} {row['country']}, {row['contrast']}: positive/zero/negative {row['above']}/{row['at']}/{row['below']}; n={row['n']}")
    lines.extend(["", "CHES: 1999–2024 party positions", f"Party-waves: {ches['n_party_waves']}; countries: {ches['n_countries']}; waves: {', '.join(map(str, ches['waves']))}"])
    labels = ches["focus_country_labels"]
    for row in ches["country_wave_centres"]:
        if row["country"] in labels and row["axis"] == "economic":
            lines.append(f"{labels[row['country']]} {row['period']}: economic party mean {row['party_equal_mean']:.4f}; vote-weighted mean {row['vote_weighted_mean']:.4f}; scored vote percentage {row['sum_scored_vote_percentages']:.4f}")
    for row in ches["focus_country_changes_1999_2024"]:
        lines.append(f"{row['country']} {row['axis']} change: party mean {row['party_equal_mean_change']:+.4f}; vote-weighted mean {row['vote_weighted_mean_change']:+.4f}")
    lines.extend(["", "RYAN, HELD AND YANG: published country similarities", f"Checkpoints: {len(global_['source_files'])}; published reference count: {global_['published_reference_question_count']}"])
    for source in global_["source_files"]:
        lines.append(f"{source['model']}: {source['n_records']} records; {source['n_missing_identifiers']} missing identifiers; {source['n_duplicate_keys']} duplicate keys; SHA-256 {source['sha256']}")
    for key in ("primary_seven_country_common_support", "portugal_eight_country_common_support"):
        section = global_[key]
        index = contrast_index(section)
        other = [r for r in index.values() if r["country"] != "United States"]
        neg = sum(r["mean_change_in_gap_vs_us"] < 0 for r in other)
        pos = sum(r["mean_change_in_gap_vs_us"] > 0 for r in other)
        absolute_neg = sum(r["mean_absolute_change"] < 0 for r in other)
        lines.append(f"{key}: {section['n_common_questions']} questions; non-US contrasts {len(other)}; relative change negative/positive/zero {neg}/{pos}/{len(other)-neg-pos}; absolute decline {absolute_neg}")
        for before, after, label in PAIRS:
            for country in ("United States", *COUNTRIES, *(('Portugal',) if 'portugal' in key else ())):
                row = index[before, after, country]
                lines.append(f"  {label}; {country}: absolute {row['mean_absolute_change']:+.6f}; relative {row['mean_change_in_gap_vs_us']:+.6f}")
        for row in section["models"]:
            if row["country"] == "Portugal":
                lines.append(f"  {row['model']} Portugal: mean similarity {row['mean_similarity']:.6f}; gap versus US {row['mean_gap_vs_us']:+.6f}")
    return "\n".join(lines) + "\n"


def finish(fig: Any, path: Path, source: str) -> None:
    """Save a white-background PNG with source notes and stable metadata."""
    fig.text(0.03, 0.02, source, fontsize=9, color=GRAY)
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": "Medium-Blog"})
    plt.close(fig)


def render(reference: JSON, ches: JSON, global_: JSON, output: Path) -> None:
    """Draw five figures from the same verified aggregate results as evidence()."""
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK})
    axes = reference["economic_axes"]
    labels = [r["label"] for r in axes][::-1]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    bottom = np.zeros(len(axes))
    for key, name, color in (("below", "Below midpoint", BLUE), ("at", "At midpoint", GRAY), ("above", "Above midpoint", ORANGE)):
        values = np.array([r["chat"][key] for r in axes][::-1])
        ax.barh(labels, values, left=bottom, color=color, label=name)
        for y, (left, value) in enumerate(zip(bottom, values, strict=True)):
            if value:
                ax.text(left + value / 2, y, str(value), va="center", ha="center", color="white", weight="bold", fontsize=9)
        bottom += values
    ax.set_xlim(0, reference["inventory"]["chat"])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel("Number of conversational models")
    ax.set_title("Economic classification depends on the questionnaire", loc="left", weight="bold", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.31, right=0.97, top=0.86, bottom=0.24)
    finish(fig, output / "fig1_instruments.png", "Source: Rozado (2024), corrected Zenodo v2. Each instrument uses its own midpoint.")

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for axis, color, marker in zip(axes, (BLUE, "#2c7c75", "#76569c", ORANGE, "#667d32", GRAY), ("o", "s", "^", "D", "v", "P"), strict=True):
        rows = axis["chat_reference_sensitivity"]["scenarios"]
        ax.plot([r["offset_in_chat_iqrs"] for r in rows], [r["below"] for r in rows], marker=marker, color=color, lw=2, label=axis["label"])
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set(xlabel="Reference shift from questionnaire midpoint (within-instrument IQRs)", ylabel="Models below reference", ylim=(-0.5, 25), xticks=[-1, -.5, 0, .5, 1])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", alpha=.22)
    ax.set_title("Moving the reference changes the classification", loc="left", weight="bold", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.1, right=.97, top=.87, bottom=.31)
    finish(fig, output / "fig2_reference_shift.png", "Source: Rozado v2. Hypothetical shifts, not estimated national political centres.")

    fig, ax = plt.subplots(figsize=(9.5, 5.1))
    series = sorted((r for r in ches["country_wave_centres"] if r["country"] == "12" and r["axis"] == "economic"), key=lambda r: int(r["period"]))
    years = [int(r["period"]) for r in series]
    for key, label, color, marker in (("vote_weighted_mean", "Vote-weighted party mean", BLUE, "o"), ("party_equal_mean", "Equal-party mean", ORANGE, "s")):
        values = [r[key] for r in series]
        ax.plot(years, values, marker=marker, color=color, lw=2.2, label=label)
        ax.annotate(f"{values[-1]:.2f}", (years[-1], values[-1]), xytext=(8, 0), textcoords="offset points", color=color, va="center", weight="bold")
    ax.axhline(5, color=GRAY, ls="--", lw=1)
    ax.set(xlabel="CHES survey wave", ylabel="Economic party position (0–10)", xticks=years, xlim=(1998, 2027), ylim=(0, 10))
    ax.grid(axis="y", alpha=.22)
    ax.set_title("Portugal's economic reference changes with time and weights", loc="left", weight="bold", pad=15)
    ax.legend(loc="upper left", frameon=False)
    fig.subplots_adjust(left=.12, right=.96, top=.87, bottom=.18)
    finish(fig, output / "fig3_portugal_history.png", "Source: CHES-Europe 1999–2024. Expert party positions, not individual voter ideology.")

    primary = global_["primary_seven_country_common_support"]
    lookup = contrast_index(primary)
    matrix = np.array([[lookup[b, a, c]["mean_change_in_gap_vs_us"] for c in COUNTRIES] for b, a, _ in PAIRS])
    limit = max(abs(matrix.min()), abs(matrix.max()), .001)
    fig, ax = plt.subplots(figsize=(11, 6.1))
    image = ax.imshow(matrix, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    ax.set_xticks(range(len(COUNTRIES)), COUNTRIES)
    ax.set_yticks(range(len(PAIRS)), [label for _, _, label in PAIRS])
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center", color="white" if abs(value) > .62 * limit else DARK, fontsize=10)
    ax.set_title(f"Change in agreement relative to the US ({primary['n_common_questions']} common questions)", loc="left", weight="bold", pad=16)
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=.06, pad=.15)
    bar.set_label("Negative: US gains relative agreement   |   Positive: other country gains")
    fig.subplots_adjust(left=.28, right=.98, top=.86, bottom=.13)
    finish(fig, output / "fig4_global_relative.png", "Source: Ryan, Held and Yang (2024), published GlobalOpinionQA outputs; descriptive contrasts.")

    extension = global_["portugal_eight_country_common_support"]
    lookup = contrast_index(extension)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    positions = np.arange(len(PAIRS))
    absolute = [lookup[b, a, "Portugal"]["mean_absolute_change"] for b, a, _ in PAIRS]
    relative = [lookup[b, a, "Portugal"]["mean_change_in_gap_vs_us"] for b, a, _ in PAIRS]
    ax.barh(positions - .18, absolute, height=.32, color=BLUE, label="Absolute agreement change")
    ax.barh(positions + .18, relative, height=.32, color=ORANGE, label="Change relative to the US")
    ax.set_yticks(positions, [label for _, _, label in PAIRS])
    ax.invert_yaxis()
    ax.axvline(0, color=DARK, lw=.9)
    ax.grid(axis="x", alpha=.18)
    ax.set_xlabel("Change in published similarity (native units)")
    ax.set_title(f"Portugal: absolute and relative changes are not the same ({extension['n_common_questions']} questions)", loc="left", weight="bold", pad=15, fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.29, right=.98, top=.86, bottom=.24)
    finish(fig, output / "fig5_portugal_alignment.png", "Source: Ryan, Held and Yang (2024). Separate eight-country common support; not a new experiment.")


def main() -> None:
    """Print deterministic evidence and render its corresponding PNG figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--output", type=Path, default=HERE / "publication_figures")
    args = parser.parse_args()
    reference = load(args.cache, "reference-results.json")
    ches = load(args.cache, "ches-centres.json")
    global_ = load(args.cache, "global-alignment-results.json")
    print(evidence(reference, ches, global_), end="")
    render(reference, ches, global_, args.output)


if __name__ == "__main__":
    main()
