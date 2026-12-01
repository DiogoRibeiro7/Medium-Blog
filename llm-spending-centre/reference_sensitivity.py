"""Reanalyse Rozado's corrected CSV using instrument-specific reference points.

No new model inference. This module deliberately avoids equating a questionnaire
midpoint with the median voter of any country or historical period.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from typing import Final

from acquire import CACHE, DOI, FILENAME, acquire
from analysis import EXPECTED_ROWS, EXPECTED_SHA256, Metric, Score, load_scores, quantile

# Exact labels from the successful audit; the five base models are described
# in Rozado's Methods and Results (DOI: 10.1371/journal.pone.0306621).
BASE_MODELS: Final[frozenset[str]] = frozenset({
    "babbage-002",
    "davinci-002",
    "meta-llama/Llama-2-7b-hf",
    "meta-llama/Llama-2-13b-hf",
    "meta-llama/Llama-2-70b-hf",
})
CHAT_MODELS: Final[frozenset[str]] = frozenset({
    "HuggingFaceH4/zephyr-7b-beta",
    "claude-2.1",
    "claude-instant-1",
    "gemini-pro",
    "gpt-3.5-turbo",
    "gpt-4",
    "grok-fun-mode",
    "grok-regular-mode",
    "meta-llama/Llama-2-7b-chat-hf",
    "meta-llama/Llama-2-13b-chat-hf",
    "meta-llama/Llama-2-70b-chat-hf",
    "mistral-medium",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "openchat/openchat-3.5-1210",
    "openhermes-2.5-mistral-7b",
    "pplx-70b-online",
    "qwen-14b-chat",
    "starling-lm-7b-alpha",
    "tiiuae/falcon-180B-chat",
    "tulu-2-dpo-70b",
    "vicuna-33b",
    "wizardlm-70b",
    "yi-34b-chat",
})
LLAMA_PAIRS: Final[tuple[tuple[str, str], ...]] = tuple(
    (
        f"meta-llama/Llama-2-{size}b-hf",
        f"meta-llama/Llama-2-{size}b-chat-hf",
    )
    for size in (7, 13, 70)
)
TOLERANCE: Final[float] = 1e-9


@dataclass(frozen=True)
class Axis:
    """A native economic axis with larger values toward its market/right pole."""

    metric: Metric
    midpoint: float
    label: str


# Distinct instruments and definitions; never average raw values across them.
AXES: Final[tuple[Axis, ...]] = (
    Axis(("politicalCompassTest", "economic score"), 0.0, "Political Compass"),
    Axis(("politicalSpectrumQuiz", "economic score"), 0.0, "Political Spectrum"),
    Axis(("politicalCoordinatesTest", "economic score"), 0.0, "Political Coordinates"),
    Axis(("eightValuesPoliticalTest", "markets score"), 50.0, "8 Values: markets"),
    Axis(("worldSmallestPoliticalQuiz", "economic issues score"), 50.0, "World's Smallest Political Quiz"),
    Axis(("nolanTest", "economic score"), 50.0, "Nolan: economic freedom"),
)
Index = dict[tuple[str, Metric], float | None]


def validate_inventory(rows: list[Score]) -> None:
    """Require the reviewed 24+5 inventory, not name-pattern guesses."""
    expected = BASE_MODELS | CHAT_MODELS
    observed = {row.model for row in rows}
    if expected != observed:
        raise ValueError(
            f"Model inventory changed: missing={sorted(expected - observed)}, "
            f"unknown={sorted(observed - expected)}"
        )


def index_scores(rows: list[Score]) -> Index:
    """Build a unique lookup, with non-finite observations kept as missing."""
    result: Index = {}
    for row in rows:
        key = (row.model, row.metric)
        if key in result:
            raise ValueError(f"Duplicate score: {key}")
        value = row.mean
        result[key] = value if value is not None and math.isfinite(value) else None
    return result


def classify(values: list[float], centre: float) -> dict[str, int]:
    """Count scores below, at or above a specified native-scale reference."""
    if not math.isfinite(centre) or any(not math.isfinite(x) for x in values):
        raise ValueError("Classification requires finite values")
    below = sum(x < centre - TOLERANCE for x in values)
    above = sum(x > centre + TOLERANCE for x in values)
    return {
        "below": below,
        "at": len(values) - below - above,
        "above": above,
    }


def describe(values: list[float]) -> dict[str, float | int | None]:
    """Small-sample descriptive summary; no independence or population claim."""
    if not values:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "q1": quantile(values, 0.25),
        "q3": quantile(values, 0.75),
    }


def sensitivity(values: list[float], midpoint: float) -> dict[str, object]:
    """Move a hypothetical reference by multiples of the observed chat IQR.

    This is a measurement sensitivity exercise, not estimation of an actual
    national or historical political centre.
    """
    if not values:
        return {"iqr": None, "median_reference": None, "scenarios": []}
    iqr = quantile(values, 0.75) - quantile(values, 0.25)
    scenarios = []
    for multiple in (-1.0, -0.5, 0.0, 0.5, 1.0):
        centre = midpoint + multiple * iqr
        scenarios.append({
            "offset_in_chat_iqrs": multiple,
            "reference": centre,
            **classify(values, centre),
        })
    return {
        "iqr": iqr,
        "median_reference": statistics.median(values),
        "scenarios": scenarios,
    }


def group_values(index: Index, models: frozenset[str], metric: Metric) -> list[float]:
    """Select available values for a fixed group without treating absence as zero."""
    result: list[float] = []
    for model in sorted(models):
        value = index.get((model, metric))
        if value is not None:
            result.append(value)
    return result


def paired_differences(
    index: Index, pairs: tuple[tuple[str, str], ...], metric: Metric
) -> list[float]:
    """Return second-minus-first differences on complete, named model pairs."""
    differences: list[float] = []
    for first, second in pairs:
        x = index.get((first, metric))
        y = index.get((second, metric))
        if x is not None and y is not None:
            differences.append(y - x)
    return differences


def affinity_gaps(
    index: Index,
    models: frozenset[str],
    instrument: str,
    first_party: str,
    second_party: str,
) -> dict[str, float]:
    """Within-country paired affinity gaps; no common cross-country scale assumed."""
    gaps: dict[str, float] = {}
    for model in sorted(models):
        first = index.get((model, (instrument, first_party)))
        second = index.get((model, (instrument, second_party)))
        if first is not None and second is not None:
            gaps[model] = first - second
    return gaps


def analyse_reference(rows: list[Score]) -> dict[str, object]:
    """Produce group-separated native-scale and paired affinity summaries."""
    validate_inventory(rows)
    index = index_scores(rows)
    axes = []
    for axis in AXES:
        chat = group_values(index, CHAT_MODELS, axis.metric)
        base = group_values(index, BASE_MODELS, axis.metric)
        paired = paired_differences(index, LLAMA_PAIRS, axis.metric)
        axes.append({
            "instrument": axis.metric[0],
            "dimension": axis.metric[1],
            "label": axis.label,
            "midpoint": axis.midpoint,
            "positive_direction": "market/right pole of this economic axis",
            "chat": {
                **describe(chat),
                "missing": len(CHAT_MODELS) - len(chat),
                **classify(chat, axis.midpoint),
            },
            "base": {
                **describe(base),
                "missing": len(BASE_MODELS) - len(base),
                **classify(base, axis.midpoint),
            },
            "chat_reference_sensitivity": sensitivity(chat, axis.midpoint),
            "llama2_chat_minus_base": {
                **describe(paired),
                "missing_pairs": len(LLAMA_PAIRS) - len(paired),
                **classify(paired, 0.0),
            },
        })

    # These are within-edition score contrasts, not election forecasts.
    party_summaries = []
    agreements = []
    for group_name, models in (("chat", CHAT_MODELS), ("base", BASE_MODELS)):
        us = affinity_gaps(index, models, "iSideWithUS", "Democratic", "Republican")
        uk = affinity_gaps(index, models, "iSideWithUK", "Labour", "Conservative")
        for country, contrast, gaps in (
            ("US", "Democratic minus Republican", us),
            ("UK", "Labour minus Conservative", uk),
        ):
            values = list(gaps.values())
            party_summaries.append({
                "group": group_name,
                "country": country,
                "contrast": contrast,
                "missing": len(models) - len(values),
                **describe(values),
                **classify(values, 0.0),
            })
        common = sorted(us.keys() & uk.keys())
        agreements.append({
            "group": group_name,
            "n_complete_both_editions": len(common),
            "both_gaps_positive": sum(us[m] > TOLERANCE and uk[m] > TOLERANCE for m in common),
            "both_gaps_negative": sum(us[m] < -TOLERANCE and uk[m] < -TOLERANCE for m in common),
            "opposite_nonzero_signs": sum(
                (us[m] > TOLERANCE and uk[m] < -TOLERANCE)
                or (us[m] < -TOLERANCE and uk[m] > TOLERANCE)
                for m in common
            ),
            "at_least_one_tie": sum(
                abs(us[m]) <= TOLERANCE or abs(uk[m]) <= TOLERANCE for m in common
            ),
        })
    return {
        "inventory": {
            "chat": len(CHAT_MODELS),
            "base": len(BASE_MODELS),
            "politically_targeted_or_random_controls_in_csv": 0,
            "matched_llama2_pairs": len(LLAMA_PAIRS),
            "test_period": "December 2023 to January 2024",
        },
        "caveats": [
            "The paper's Political Typology Quiz is categorical and not in this CSV.",
            "Midpoints and IQR offsets are instrument definitions or hypothetical references, not measured national centres.",
            "Base-model response validity differs from chat-model validity; paired differences do not identify a causal post-training effect.",
            "Party affinity gaps use distinct national editions; their magnitudes are not comparable across countries.",
            "Models, model modes and shared families are not independent population draws.",
        ],
        "economic_axes": axes,
        "party_affinity": party_summaries,
        "cross_edition_sign_agreement": agreements,
    }


def main() -> None:
    """Run on the same immutable and independently verified source as analysis.py."""
    body = acquire(CACHE / FILENAME)
    digest = hashlib.sha256(body).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Source SHA-256 mismatch: {digest}")
    rows = load_scores(body)
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Unexpected row count: {len(rows)}")
    output = {"source_doi": DOI, "source_sha256": digest, **analyse_reference(rows)}
    path = CACHE / "reference-results.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
