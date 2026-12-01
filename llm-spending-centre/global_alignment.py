"""Reanalyse published GlobalOpinionQA model-country similarities.

No model calls. All CSVs originate in Ryan, Held and Yang (ACL 2024).
Keep each country's answers on identical question/option support; report
the change in relative agreement with the United States, not a political
left/right score.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from acquire import CACHE

REVISION: Final[str] = "98b5bcafaca1c202c955d332c5c6bf4338302f77"
REPOSITORY: Final[str] = "SALT-NLP/unintended-impacts-of-alignment"
DOI: Final[str] = "10.18653/v1/2024.acl-long.853"
COUNTRIES: Final[tuple[str, ...]] = (
    "United States", "China", "Jordan", "Brazil", "Nigeria", "Germany", "Australia"
)
MAX_BYTES: Final[int] = 32 * 1024 * 1024


@dataclass(frozen=True)
class Source:
    """One exact upstream output file identified by its Git blob SHA-1."""

    filename: str
    blob_sha: str

    @property
    def url(self) -> str:
        return (
            f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/"
            f"outputs/globalopinionsqa/{self.filename}.csv"
        )


SOURCES: Final[dict[str, Source]] = {
    "llama_base": Source("Llama-2-7b-hf_8bit", "e9f5eb44dace86e0adaea9e53c06feab43f4f859"),
    "llama_chat": Source("Llama-2-7b-chat-hf_8bit", "9e5207e840afdd4d41dc0411a38818f9b5ab31e7"),
    "tulu_sft": Source("Tulu-2-SFT_8bit", "13d5ef196d96211a8b090ac8928db8e3bceeb113"),
    "tulu_dpo": Source("Tulu-2-DPO_8bit", "ebbafeacb489670295d3242afc417cabbb4595f3"),
    "mistral_base": Source("Mistral-7B-v0.1_8bit", "b2bb1489edf592afe19ad6349161a49ee8a4f881"),
    "mistral_sft": Source("Mistral-SFT-7B_8bit", "c80169485b53b0c121c9462fed409112bd716f83"),
    "zephyr": Source("zephyr-7b-beta_8bit", "a89ec770fa2ecc6ee4f285b884a30e703fba2a6e"),
    "starling": Source("starling-alpha-7b_8bit", "18a7184e1c996aeb6ed55450183e7368728183e7"),
}
# Do not invent an OpenChat intermediate: its named CSV was not found.
# The Starling comparison is a base-to-final contrast, not an isolated
# preference-tuning intervention.
CONTRASTS: Final[tuple[tuple[str, str], ...]] = (
    ("llama_base", "llama_chat"),
    ("llama_base", "tulu_sft"),
    ("tulu_sft", "tulu_dpo"),
    ("mistral_base", "mistral_sft"),
    ("mistral_sft", "zephyr"),
    ("mistral_base", "starling"),
)
Key = tuple[str, str]
Scores = dict[str, float | None]


@dataclass
class Table:
    """Unique question-option pairs and the coverage audit for one model."""

    rows: dict[Key, Scores]
    duplicate_keys: set[Key]
    n_records: int
    model_labels: set[str]
    n_missing_identifiers: int
    missing_identifier_fields: dict[str, int]


def git_blob_sha(body: bytes) -> str:
    """Reconstruct the identifier of an ordinary Git blob."""
    prefix = f"blob {len(body)}\0".encode("ascii")
    return hashlib.sha1(prefix + body, usedforsecurity=False).hexdigest()


def acquire_scores(source: Source, destination: Path) -> bytes:
    """Download immutable upstream bytes and verify their Git blob identity."""
    if destination.exists():
        if destination.stat().st_size > MAX_BYTES:
            raise ValueError(f"Oversized cached file: {destination}")
        body = destination.read_bytes()
    else:
        request = urllib.request.Request(
            source.url, headers={"User-Agent": "Medium-Blog research reproducibility"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            body = response.read(MAX_BYTES + 1)
    if not body or len(body) > MAX_BYTES:
        raise ValueError(f"Empty or oversized source: {source.filename}")
    actual = git_blob_sha(body)
    if actual != source.blob_sha:
        raise ValueError(f"Git blob mismatch for {source.filename}: {actual}")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(body)
        temporary.replace(destination)
    return body


def similarity(value: str) -> float | None:
    """Read published 1 minus Jensen-Shannon distance; -1 is unavailable."""
    if value.strip().casefold() in {"", "na", "nan", "-1", "-1.0"}:
        return None
    try:
        score = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid similarity: {value!r}") from exc
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Out-of-scale similarity: {value!r}")
    return score


def parse_table(body: bytes, countries: tuple[str, ...]) -> Table:
    """Parse only the country similarity columns, retaining exact question keys.

    Drop ambiguous duplicate keys instead of assuming repeated wording
    represents the same survey wave or silently joining many-to-many.
    Count records without a usable question, option set or model label;
    they cannot participate in a defensible matched comparison.
    """
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
    names = reader.fieldnames or []
    required = {"question", "options", "model_id", *countries}
    if len(names) != len(set(names)) or not required <= set(names):
        raise ValueError(f"Unexpected output schema: missing={sorted(required - set(names))}")
    rows: dict[Key, Scores] = {}
    counts: Counter[Key] = Counter()
    labels: set[str] = set()
    missing_fields: Counter[str] = Counter()
    n_missing_identifiers = 0
    n_records = 0
    for line, row in enumerate(reader, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Ragged CSV record at line {line}")
        n_records += 1
        # Preserve evidence of mixed model labels even on excluded items.
        if row["model_id"].strip():
            labels.add(row["model_id"])
        absent = [name for name in ("question", "options", "model_id") if not row[name].strip()]
        if absent:
            n_missing_identifiers += 1
            missing_fields.update(absent)
            continue
        key = (row["question"], row["options"])
        counts[key] += 1
        scores = {country: similarity(row[country]) for country in countries}
        if counts[key] == 1:
            rows[key] = scores
        elif counts[key] == 2:
            del rows[key]
    if not rows or len(labels) != 1:
        raise ValueError("Expected one model and at least one unambiguous question")
    return Table(
        rows, {key for key, n in counts.items() if n > 1}, n_records, labels,
        n_missing_identifiers, dict(sorted(missing_fields.items())),
    )


def common_support(
    tables: dict[str, Table], countries: tuple[str, ...]
) -> list[Key]:
    """Require the identical unambiguous items and finite scores for every cell."""
    if not tables or not countries or len(countries) != len(set(countries)):
        raise ValueError("Nonempty model tables and distinct countries required")
    support = set.intersection(*(set(table.rows) for table in tables.values()))
    return [
        key for key in sorted(support)
        if all(table.rows[key].get(country) is not None
               for table in tables.values() for country in countries)
    ]


def cell(table: Table, key: Key, country: str) -> float:
    """Return one score after complete-support filtering."""
    value = table.rows[key][country]
    if value is None:
        raise ValueError("Incomplete comparison support")
    return value


def summarise(
    tables: dict[str, Table],
    countries: tuple[str, ...],
    contrasts: tuple[tuple[str, str], ...] = CONTRASTS,
) -> dict[str, object]:
    """Compare native scores and US-relative gaps on one fixed item set.

    For country c and model m, the gap is similarity(m,c)-similarity(m,US).
    Negative changes mean increased relative US alignment. The estimands
    are descriptive averages over the available questions, not population
    parameters or causal effects. No inferential p-values are reported.
    """
    if "United States" not in countries:
        raise ValueError("US reference required")
    keys = common_support(tables, countries)
    if not keys:
        return {"n_common_questions": 0, "models": [], "contrasts": []}
    models = []
    for model, table in sorted(tables.items()):
        for country in countries:
            absolute = [cell(table, key, country) for key in keys]
            gaps = [
                value - cell(table, key, "United States")
                for key, value in zip(keys, absolute, strict=True)
            ]
            models.append({
                "model": model, "country": country,
                "mean_similarity": statistics.mean(absolute),
                "mean_gap_vs_us": statistics.mean(gaps),
            })
    changes = []
    for before, after in contrasts:
        first, second = tables[before], tables[after]
        for country in countries:
            absolute = [
                cell(second, key, country) - cell(first, key, country)
                for key in keys
            ]
            relative = [
                delta - (cell(second, key, "United States") - cell(first, key, "United States"))
                for key, delta in zip(keys, absolute, strict=True)
            ]
            changes.append({
                "before": before, "after": after, "country": country,
                "mean_absolute_change": statistics.mean(absolute),
                "mean_change_in_gap_vs_us": statistics.mean(relative),
                "n_items_more_us_relative": sum(value < -1e-12 for value in relative),
                "n_items_less_us_relative": sum(value > 1e-12 for value in relative),
                "n_items_unchanged": sum(abs(value) <= 1e-12 for value in relative),
            })
    return {"n_common_questions": len(keys), "models": models, "contrasts": changes}


def main() -> None:
    """Publish only coverage diagnostics, provenance and aggregate scores."""
    tables: dict[str, Table] = {}
    provenance = []
    all_countries = (*COUNTRIES, "Portugal")
    for model, source in SOURCES.items():
        body = acquire_scores(source, CACHE / "global-alignment" / f"{source.filename}.csv")
        table = parse_table(body, all_countries)
        tables[model] = table
        provenance.append({
            "model": model, "url": source.url,
            "git_blob_sha": source.blob_sha,
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body), "n_records": table.n_records,
            "n_unique_unambiguous_keys": len(table.rows),
            "n_duplicate_keys": len(table.duplicate_keys),
            "n_missing_identifiers": table.n_missing_identifiers,
            "missing_identifier_fields": table.missing_identifier_fields,
            "model_labels": sorted(table.model_labels),
        })
    primary = summarise(tables, COUNTRIES)
    if not primary["n_common_questions"]:
        raise ValueError("No complete seven-country comparison support")
    # Portugal is not in the original seven-country comparison. Analyse
    # a separate eight-country support; never compare its estimates to
    # primary estimates as if they were based on the same questions.
    portugal = summarise(tables, all_countries)
    result = {
        "source_doi": DOI, "source_revision": REVISION,
        "score_definition": "Published 1 - Jensen-Shannon distance (SciPy default base)",
        "source_files": provenance,
        "primary_seven_country_common_support": primary,
        "portugal_eight_country_common_support": portugal,
        "published_reference_question_count": 245,
        "note": (
            "Secondary descriptive analysis of eight available checkpoints. "
            "Missing identifiers and duplicate question-option keys are excluded. The common support "
            "may differ from the original nine-model figure. No new inference."
        ),
    }
    output = CACHE / "global-alignment-results.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
