"""Per-query retrieval metrics on ranked lists of document ids.

The definitions follow trec_eval as BEIR uses it: a document is relevant when its judgement is above
zero, nDCG uses the judgement as a linear gain and a log2(rank + 1) discount, and the ideal ranking
sorts every judged document by its grade.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranking: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    dcg = sum(
        judgements.get(doc, 0) / math.log2(rank + 2)
        for rank, doc in enumerate(ranking[:k])
        if judgements.get(doc, 0) > 0
    )
    ideal = sorted((g for g in judgements.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranking: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in judgements.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def hit_at_k(ranking: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    return 1.0 if any(judgements.get(d, 0) > 0 for d in ranking[:k]) else 0.0


def mrr_at_k(ranking: Sequence[str], judgements: Mapping[str, int], k: int) -> float:
    for rank, doc in enumerate(ranking[:k]):
        if judgements.get(doc, 0) > 0:
            return 1.0 / (rank + 1)
    return 0.0


METRICS = {
    "ndcg10": lambda r, j: ndcg_at_k(r, j, 10),
    "recall10": lambda r, j: recall_at_k(r, j, 10),
    "recall100": lambda r, j: recall_at_k(r, j, 100),
    "hit10": lambda r, j: hit_at_k(r, j, 10),
    "mrr10": lambda r, j: mrr_at_k(r, j, 10),
}


def score_all(
    rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]], query_ids: Sequence[str]
) -> dict[str, list[float]]:
    """Every metric for every query, in the order of ``query_ids``."""
    return {name: [round(fn(rankings[q], qrels[q]), 6) for q in query_ids] for name, fn in METRICS.items()}
