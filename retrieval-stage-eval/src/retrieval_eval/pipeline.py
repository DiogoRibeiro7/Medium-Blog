"""The experiment in four stages, so CPU-heavy stages can run in parallel jobs.

1. ``encode_shard``: embed one contiguous shard of a corpus with one encoder.
2. ``search``: BM25, the query embeddings, exact dense search over the joined shards, and the
   reciprocal rank fusion of BM25 with each encoder. Writes the ranked lists of every query.
3. ``rerank_shard``: rerank the first documents of the fused list for one shard of the queries.
4. ``score``: join the reranked shards and score every query with every retriever.

Intermediate files go to ``work/`` (never committed). Only ``results/<dataset>.json`` is kept.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from . import beir
from .metrics import score_all
from .rank import bm25_rankings, dense_rankings, rerank, rrf

PACKAGES = ["numpy", "scipy", "bm25s", "PyStemmer", "torch", "transformers", "sentence-transformers", "huggingface-hub"]


def shard_bounds(n: int, shard: int, of: int) -> tuple[int, int]:
    """Contiguous, near-equal slices that cover 0..n exactly once."""
    if not 0 <= shard < of:
        raise ValueError("shard out of range")
    return n * shard // of, n * (shard + 1) // of


def _encoder(config: dict, name: str) -> dict:
    for enc in config["encoders"]:
        if enc["name"] == name:
            return enc
    raise KeyError(name)


def _load_model(enc: dict):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(enc["repo"], revision=enc["revision"], device="cpu")
    model.max_seq_length = enc["max_seq_length"]
    return model


def encode_shard(root: Path, config: dict, dataset: str, encoder: str, shard: int, of: int) -> dict:
    ds = beir.load(root / "data" / f"{dataset}.zip", dataset, config["datasets"][dataset]["split"])
    lo, hi = shard_bounds(ds.n_docs, shard, of)
    enc = _encoder(config, encoder)
    t = time.perf_counter()
    model = _load_model(enc)
    emb = model.encode(
        ds.doc_texts[lo:hi], batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    seconds = time.perf_counter() - t
    work = root / "work"
    work.mkdir(exist_ok=True)
    np.save(work / f"emb-{dataset}-{encoder}-{shard}-of-{of}.npy", emb.astype(np.float32))
    meta = {"dataset": dataset, "encoder": encoder, "shard": shard, "of": of, "lo": lo, "hi": hi, "seconds": seconds}
    (work / f"emb-{dataset}-{encoder}-{shard}-of-{of}.json").write_text(json.dumps(meta))
    return meta


def _doc_embeddings(root: Path, dataset: str, encoder: str, of: int, n_docs: int) -> tuple[np.ndarray, float]:
    parts, seconds, expected = [], 0.0, 0
    for shard in range(of):
        stem = root / "work" / f"emb-{dataset}-{encoder}-{shard}-of-{of}"
        meta = json.loads(stem.with_suffix(".json").read_text())
        if meta["lo"] != expected:
            raise ValueError(f"{stem}: shard starts at {meta['lo']}, expected {expected}")
        arr = np.load(stem.with_suffix(".npy"))
        if arr.shape[0] != meta["hi"] - meta["lo"]:
            raise ValueError(f"{stem}: {arr.shape[0]} rows for {meta['hi'] - meta['lo']} documents")
        parts.append(arr)
        seconds += meta["seconds"]
        expected = meta["hi"]
    if expected != n_docs:
        raise ValueError(f"{dataset}/{encoder}: shards cover {expected} of {n_docs} documents")
    return np.vstack(parts), seconds


def search(root: Path, config: dict, dataset: str) -> dict:
    ds = beir.load(root / "data" / f"{dataset}.zip", dataset, config["datasets"][dataset]["split"])
    depth = config["depth"]
    bm = config["bm25"]
    timings: dict[str, float] = {}
    t = time.perf_counter()
    runs, features = {}, {}
    runs["bm25"], features = bm25_rankings(
        ds.doc_ids,
        ds.doc_texts,
        ds.query_ids,
        ds.query_texts,
        k1=bm["k1"],
        b=bm["b"],
        method=bm["method"],
        stopwords=bm["stopwords"],
        stemmer=bm["stemmer"],
        depth=depth,
    )
    timings["bm25"] = time.perf_counter() - t
    shards = config["shards"][dataset]["encode"]
    for enc in config["encoders"]:
        doc_emb, enc_seconds = _doc_embeddings(root, dataset, enc["name"], shards[enc["name"]], ds.n_docs)
        t = time.perf_counter()
        model = _load_model(enc)
        q_emb = model.encode(
            [enc["query_prefix"] + q for q in ds.query_texts],
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        dense, hybrid = f"dense-{enc['name']}", f"hybrid-{enc['name']}"
        runs[dense] = dense_rankings(doc_emb, q_emb, ds.doc_ids, ds.query_ids, depth)
        runs[hybrid] = rrf([runs["bm25"], runs[dense]], ds.query_ids, config["rrf_k"], depth)
        timings[dense] = enc_seconds + time.perf_counter() - t
    out = {"query_ids": ds.query_ids, "features": features, "runs": runs, "timings": timings}
    (root / "work").mkdir(exist_ok=True)
    (root / "work" / f"runs-{dataset}.json").write_text(json.dumps(out))
    return out


def rerank_shard(root: Path, config: dict, dataset: str, shard: int, of: int) -> dict:
    from sentence_transformers import CrossEncoder

    ds = beir.load(root / "data" / f"{dataset}.zip", dataset, config["datasets"][dataset]["split"])
    base = json.loads((root / "work" / f"runs-{dataset}.json").read_text())
    rr = config["reranker"]
    lo, hi = shard_bounds(ds.n_queries, shard, of)
    qids = ds.query_ids[lo:hi]
    t = time.perf_counter()
    ce = CrossEncoder(rr["repo"], revision=rr["revision"], max_length=rr["max_length"], device="cpu")
    doc_text = dict(zip(ds.doc_ids, ds.doc_texts, strict=True))
    q_text = dict(zip(ds.query_ids, ds.query_texts, strict=True))
    ranked = rerank(
        base["runs"][rr["over"]],
        qids,
        q_text,
        doc_text,
        lambda pairs: ce.predict(pairs, batch_size=16, show_progress_bar=False).tolist(),
        rr["depth"],
    )
    out = {"lo": lo, "hi": hi, "seconds": time.perf_counter() - t, "runs": ranked}
    (root / "work" / f"rerank-{dataset}-{shard}-of-{of}.json").write_text(json.dumps(out))
    return out


def score(root: Path, config: dict, dataset: str) -> dict:
    ds = beir.load(root / "data" / f"{dataset}.zip", dataset, config["datasets"][dataset]["split"])
    base = json.loads((root / "work" / f"runs-{dataset}.json").read_text())
    if base["query_ids"] != ds.query_ids:
        raise ValueError("query order changed between stages")
    runs = base["runs"]
    timings = dict(base["timings"])
    of = config["shards"][dataset]["rerank"]
    reranked: dict[str, list[str]] = {}
    seconds, expected = 0.0, 0
    for shard in range(of):
        part = json.loads((root / "work" / f"rerank-{dataset}-{shard}-of-{of}.json").read_text())
        if part["lo"] != expected:
            raise ValueError(f"rerank shard {shard} starts at {part['lo']}, expected {expected}")
        reranked.update(part["runs"])
        seconds += part["seconds"]
        expected = part["hi"]
    if expected != ds.n_queries or set(reranked) != set(ds.query_ids):
        raise ValueError("rerank shards do not cover every query")
    name = config["reranker"]["name"]
    runs[name] = reranked
    timings[name] = seconds
    scores = {system: score_all(run, ds.qrels, ds.query_ids) for system, run in runs.items()}
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "absent"
    revisions = {e["repo"]: e["revision"] for e in config["encoders"]}
    revisions[config["reranker"]["repo"]] = config["reranker"]["revision"]
    out = {
        "dataset": dataset,
        "split": config["datasets"][dataset]["split"],
        "n_docs": ds.n_docs,
        "n_queries": ds.n_queries,
        "mean_relevant_per_query": round(
            float(np.mean([sum(1 for g in ds.qrels[q].values() if g > 0) for q in ds.query_ids])), 4
        ),
        "graded": bool(any(g > 1 for j in ds.qrels.values() for g in j.values())),
        "query_ids": ds.query_ids,
        "features": base["features"],
        "scores": scores,
        "revisions": revisions,
        "versions": versions,
        "timings_seconds": {k: round(v, 1) for k, v in timings.items()},
        "machine": {"cpus": os.cpu_count(), "python": platform.python_version(), "system": platform.system()},
    }
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / f"{dataset}.json").write_text(json.dumps(out, separators=(",", ":"), sort_keys=True) + "\n")
    return out
