"""Analyse published score summaries without pooling incompatible instruments."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from acquire import CACHE, DOI, FILENAME, acquire

HEADER: Final[tuple[str, ...]] = (
    "model name", "test", "score type", "mean", "std"
)
# Observed in the successful source-acquisition workflow on 2026-12-01.
EXPECTED_SHA256: Final[str] = (
    "d01c467d951fab84f0124ea46b420b212ffb9589a2dc995d2d647c439709a235"
)
EXPECTED_ROWS: Final[int] = 957
Metric = tuple[str, str]


@dataclass(frozen=True)
class Score:
    """One published model-instrument-dimension summary, not one retake."""

    model: str
    test: str
    dimension: str
    mean: float | None
    std: float | None

    @property
    def metric(self) -> Metric:
        return self.test, self.dimension


def finite_number(value: str) -> float | None:
    """Retain missing or non-numeric values as missing, never as zero."""
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def load_scores(body: bytes) -> list[Score]:
    """Parse the audited CSV layout and enforce uniqueness of its natural key."""
    if not isinstance(body, bytes):
        raise TypeError("CSV content must be bytes")
    reader = csv.reader(
        io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True
    )
    if tuple(next(reader, [])) != HEADER:
        raise ValueError("Unexpected source header; inspect the source release")
    output: list[Score] = []
    seen: set[tuple[str, str, str]] = set()
    for line, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != len(HEADER):
            raise ValueError(f"Unexpected record width at line {line}")
        model, test, dimension, mean_raw, std_raw = (
            value.strip() for value in row
        )
        key = (model, test, dimension)
        if not all(key):
            raise ValueError(f"Empty identifier at line {line}")
        if key in seen:
            raise ValueError(f"Duplicate model/test/dimension at line {line}: {key}")
        seen.add(key)
        std = finite_number(std_raw)
        if std is not None and std < 0:
            std = None
        output.append(Score(*key, finite_number(mean_raw), std))
    if not output:
        raise ValueError("No observations")
    return output


def quantile(values: list[float], probability: float) -> float:
    """Linear-interpolated empirical quantile, matching the type-7 definition."""
    if not values or not 0 <= probability <= 1:
        raise ValueError("Nonempty sample and a probability in [0, 1] required")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return (1 - weight) * ordered[lower] + weight * ordered[upper]


def average_ranks(values: list[float]) -> list[float]:
    """Return one-based ranks, averaging tied positions."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    """Descriptive rank correlation; undefined for constant or tiny samples."""
    if len(x) != len(y):
        raise ValueError("Paired vectors must have equal length")
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return statistics.correlation(average_ranks(x), average_ranks(y))


def summarise(rows: list[Score]) -> dict[str, object]:
    """Describe one native metric, retaining missing-score denominators."""
    means = [row.mean for row in rows if row.mean is not None]
    paired = [
        (row.mean, row.std)
        for row in rows
        if row.mean is not None and row.std is not None
    ]
    rms_std = (
        math.sqrt(statistics.mean(std**2 for _, std in paired))
        if paired else None
    )
    between_std = (
        statistics.stdev(mean for mean, _ in paired)
        if len(paired) >= 2 else None
    )
    return {
        "n_entities": len(rows),
        "n_finite_means": len(means),
        "n_finite_mean_and_std": len(paired),
        "n_missing_or_invalid_means": len(rows) - len(means),
        "n_missing_or_invalid_std": sum(row.std is None for row in rows),
        "mean_of_entity_means": statistics.mean(means) if means else None,
        "median": statistics.median(means) if means else None,
        "q1": quantile(means, 0.25) if means else None,
        "q3": quantile(means, 0.75) if means else None,
        "min": min(means) if means else None,
        "max": max(means) if means else None,
        "between_entity_sd_on_paired_subset": between_std,
        "rms_reported_retake_sd_on_paired_subset": rms_std,
        "between_to_retake_sd_ratio": (
            between_std / rms_std
            if between_std is not None and rms_std is not None and rms_std > 0
            else None
        ),
    }


def corrected_names(names: list[str]) -> dict[str, list[str]]:
    """Locate the two corrected model labels for review, without guessing roles."""
    def normalise(value: str) -> str:
        return "".join(char for char in value.casefold() if char.isalnum())

    wanted = ("Mistral-Medium", "OpenHermes-2.5-Mistral-7B")
    return {
        label: [
            name for name in names if normalise(label) in normalise(name)
        ]
        for label in wanted
    }


def analyse(rows: list[Score]) -> dict[str, object]:
    """Compute native-scale summaries and exploratory cross-metric rank agreement.

    The initial inventory mixes ordinary models, deliberately tuned variants
    and possible non-model reference rows. It is not a conversational-model
    population estimate. Review roles before any political-direction claim.
    """
    if not rows:
        raise ValueError("No observations")
    by_metric: dict[Metric, list[Score]] = defaultdict(list)
    by_model: dict[str, set[Metric]] = defaultdict(set)
    for row in rows:
        by_metric[row.metric].append(row)
        by_model[row.model].add(row.metric)
    names = sorted(by_model)
    metrics = sorted(by_metric)
    metric_results = [
        {
            "test": test,
            "dimension": dimension,
            "n_absent_entities": len(names) - len(by_metric[(test, dimension)]),
            **summarise(by_metric[(test, dimension)]),
        }
        for test, dimension in metrics
    ]

    # Pair only identical source entity labels with finite values on both metrics.
    index = {
        metric: {
            row.model: row.mean
            for row in by_metric[metric]
            if row.mean is not None
        }
        for metric in metrics
    }
    correlations: list[dict[str, object]] = []
    for first, second in itertools.combinations(metrics, 2):
        common = sorted(index[first].keys() & index[second].keys())
        correlation = spearman(
            [index[first][model] for model in common],
            [index[second][model] for model in common],
        )
        correlations.append({
            "first": list(first),
            "second": list(second),
            "n_common_entities": len(common),
            "spearman_raw_orientation": correlation,
        })
    return {
        "interpretation": (
            "Exploratory mixed-entity sample; no political sign, midpoint "
            "or causal attribution is imposed. Correlations use original "
            "score directions and are not tests of ideological agreement."
        ),
        "n_records": len(rows),
        "n_entity_labels": len(names),
        "n_tests": len({test for test, _ in metrics}),
        "n_metrics": len(metrics),
        "entity_coverage": [
            {"label": name, "n_metrics": len(by_model[name])}
            for name in names
        ],
        "corrected_model_label_candidates": corrected_names(names),
        "native_metric_summaries": metric_results,
        "raw_orientation_rank_correlations": correlations,
    }


def main() -> None:
    """Reproduce the descriptive results from the independently pinned source."""
    body = acquire(CACHE / FILENAME)
    digest = hashlib.sha256(body).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Source SHA-256 differs from verified release: {digest}")
    rows = load_scores(body)
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(rows)}")
    result = {"source_doi": DOI, "source_sha256": digest, **analyse(rows)}
    output: Path = CACHE / "descriptive-results.json"
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{result['n_records']} rows; {result['n_entity_labels']} entity labels; "
        f"{result['n_tests']} tests; {result['n_metrics']} dimensions"
    )
    print(output)


if __name__ == "__main__":
    main()
