"""Retrievers that turn queries into ranked lists of document ids: BM25, exact dense search,
reciprocal rank fusion and cross-encoder reranking.

Every ranked list is cut at ``depth`` and drops any document whose id equals the query id, as the
BEIR evaluation does (it matters for ArguAna, where each query argument is also in the corpus).
Ties are broken by corpus order, so a run is deterministic given the scores.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

Rankings = dict[str, list[str]]


def _clean(qid: str, doc_ids: Sequence[str], depth: int) -> list[str]:
    return [d for d in doc_ids if d != qid][:depth]


def bm25_rankings(
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    *,
    k1: float,
    b: float,
    method: str,
    stopwords: str,
    stemmer: str,
    depth: int,
) -> tuple[Rankings, dict[str, list[float]]]:
    """BM25 with bm25s. Documents with a score of zero share no term with the query and are dropped.

    Also returns, per query, the number of distinct terms, the largest IDF among them (terms absent
    from the corpus count as absent) and whether the query contains a digit.
    """
    import bm25s
    import Stemmer

    st = Stemmer.Stemmer(stemmer)
    corpus_tokens = bm25s.tokenize(list(doc_texts), stopwords=stopwords, stemmer=st, show_progress=False)
    retriever = bm25s.BM25(k1=k1, b=b, method=method)
    retriever.index(corpus_tokens, show_progress=False)
    q_tokens = bm25s.tokenize(list(query_texts), stopwords=stopwords, stemmer=st, return_ids=False, show_progress=False)
    k = min(depth + 1, len(doc_ids))
    idx, scores = retriever.retrieve(q_tokens, k=k, show_progress=False, n_threads=-1)

    n = len(doc_ids)
    df = np.zeros(len(corpus_tokens.vocab), dtype=np.int64)
    for ids in corpus_tokens.ids:
        for t in set(ids):
            df[t] += 1
    vocab = corpus_tokens.vocab

    rankings: Rankings = {}
    features: dict[str, list[float]] = {"n_terms": [], "max_idf": [], "has_digit": []}
    for i, (qid, qtext) in enumerate(zip(query_ids, query_texts, strict=True)):
        order = [doc_ids[j] for j, s in zip(idx[i], scores[i], strict=True) if s > 0]
        rankings[qid] = _clean(qid, order, depth)
        terms = sorted(set(q_tokens[i]))
        idfs = [math.log(1 + (n - df[vocab[t]] + 0.5) / (df[vocab[t]] + 0.5)) for t in terms if t in vocab]
        features["n_terms"].append(float(len(terms)))
        features["max_idf"].append(round(max(idfs), 4) if idfs else 0.0)
        features["has_digit"].append(1.0 if any(ch.isdigit() for ch in qtext) else 0.0)
    return rankings, features


def dense_rankings(
    doc_emb: np.ndarray, query_emb: np.ndarray, doc_ids: Sequence[str], query_ids: Sequence[str], depth: int
) -> Rankings:
    """Exact inner-product search over normalised embeddings, in blocks of queries."""
    if doc_emb.shape[1] != query_emb.shape[1]:
        raise ValueError("embedding sizes differ")
    rankings: Rankings = {}
    k = min(depth + 1, doc_emb.shape[0])
    for start in range(0, query_emb.shape[0], 256):
        sims = query_emb[start : start + 256] @ doc_emb.T
        top = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        for row, cand in enumerate(top):
            s = sims[row, cand]
            order = cand[np.lexsort((cand, -s))]
            qid = query_ids[start + row]
            rankings[qid] = _clean(qid, [doc_ids[j] for j in order], depth)
    return rankings


def rrf(runs: Sequence[Rankings], query_ids: Sequence[str], k: int, depth: int) -> Rankings:
    """Reciprocal rank fusion (Cormack, Clarke and Büttcher 2009): score = sum of 1 / (k + rank)."""
    fused: Rankings = {}
    for qid in query_ids:
        score: dict[str, float] = {}
        first_seen: dict[str, int] = {}
        for run in runs:
            for rank, doc in enumerate(run[qid], start=1):
                score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
                first_seen.setdefault(doc, len(first_seen))
        order = sorted(score, key=lambda d: (-score[d], first_seen[d]))
        fused[qid] = order[:depth]
    return fused


def rerank(
    base: Rankings,
    query_ids: Sequence[str],
    query_texts: Mapping[str, str],
    doc_texts: Mapping[str, str],
    score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
    depth: int,
) -> Rankings:
    """Reorder the first ``depth`` documents of each list by a pair scorer; keep the rest in place."""
    out: Rankings = {}
    for qid in query_ids:
        head, tail = base[qid][:depth], base[qid][depth:]
        if not head:
            out[qid] = list(tail)
            continue
        scores = list(score_pairs([(query_texts[qid], doc_texts[d]) for d in head]))
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        out[qid] = [head[i] for i in order] + list(tail)
    return out
