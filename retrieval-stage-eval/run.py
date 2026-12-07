"""Run every retriever on one BEIR dataset and score each query.

    python run.py --dataset scifact

Retrievers: BM25; three dense encoders with exact search; reciprocal rank fusion of BM25 with each
encoder; and a cross-encoder reranking the first 50 documents of the BM25 + bge-base fusion. Writes
``results/<dataset>.json`` with per-query metrics for every retriever, per-query features of the
queries, the resolved model revisions, package versions and timings, and prints the same JSON
between ``BEGIN-RESULTS`` and ``END-RESULTS`` lines so it can be read from a CI log.

Model weights are loaded at the revisions pinned in ``config.json``. ``--allow-unpinned`` resolves
the current revision of any unpinned model instead and records it.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from retrieval_eval import beir  # noqa: E402
from retrieval_eval.metrics import score_all  # noqa: E402
from retrieval_eval.rank import bm25_rankings, dense_rankings, rerank, rrf  # noqa: E402

CONFIG = json.loads((HERE / "config.json").read_text())
PACKAGES = ["numpy", "scipy", "bm25s", "PyStemmer", "torch", "transformers", "sentence-transformers", "huggingface-hub"]

T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def resolve(repo: str, revision: str | None, allow_unpinned: bool) -> str:
    if revision:
        return revision
    if not allow_unpinned:
        raise SystemExit(f"{repo}: no pinned revision in config.json (use --allow-unpinned to resolve one)")
    from huggingface_hub import HfApi

    sha = HfApi().model_info(repo).sha
    print("PIN " + json.dumps({"repo": repo, "revision": sha}), flush=True)
    return sha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CONFIG["datasets"]))
    ap.add_argument("--allow-unpinned", action="store_true")
    args = ap.parse_args()
    name = args.dataset

    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    from sentence_transformers import CrossEncoder, SentenceTransformer

    log(f"torch {torch.__version__}, {torch.get_num_threads()} threads, {os.cpu_count()} CPUs")

    ds = beir.load(HERE / "data" / f"{name}.zip", name, CONFIG["datasets"][name]["split"])
    log(f"{name}: {ds.n_docs:,} documents, {ds.n_queries:,} judged queries")
    depth = CONFIG["depth"]
    timings: dict[str, float] = {}
    runs: dict[str, dict[str, list[str]]] = {}

    t = time.perf_counter()
    bm = CONFIG["bm25"]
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
    log(f"bm25 done in {timings['bm25']:.1f}s")

    revisions: dict[str, str] = {}
    for enc in CONFIG["encoders"]:
        rev = resolve(enc["repo"], enc["revision"], args.allow_unpinned)
        revisions[enc["repo"]] = rev
        t = time.perf_counter()
        model = SentenceTransformer(enc["repo"], revision=rev, device="cpu")
        model.max_seq_length = enc["max_seq_length"]
        log(f"{enc['name']} loaded in {time.perf_counter() - t:.1f}s")
        t_enc = time.perf_counter()
        doc_emb = model.encode(
            ds.doc_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)
        q_emb = model.encode(
            [enc["query_prefix"] + q for q in ds.query_texts],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        rate = ds.n_docs / (time.perf_counter() - t_enc)
        log(f"{enc['name']} encoded {ds.n_docs:,} documents and the queries at {rate:,.0f} documents/s")
        dense_name, hybrid_name = f"dense-{enc['name']}", f"hybrid-{enc['name']}"
        runs[dense_name] = dense_rankings(doc_emb, q_emb, ds.doc_ids, ds.query_ids, depth)
        timings[dense_name] = time.perf_counter() - t
        log(f"{dense_name} done in {timings[dense_name]:.1f}s")
        runs[hybrid_name] = rrf([runs["bm25"], runs[dense_name]], ds.query_ids, CONFIG["rrf_k"], depth)
        del model, doc_emb, q_emb

    rr = CONFIG["reranker"]
    rev = resolve(rr["repo"], rr["revision"], args.allow_unpinned)
    revisions[rr["repo"]] = rev
    t = time.perf_counter()
    ce = CrossEncoder(rr["repo"], revision=rev, max_length=rr["max_length"], device="cpu")
    doc_text = dict(zip(ds.doc_ids, ds.doc_texts, strict=True))
    q_text = dict(zip(ds.query_ids, ds.query_texts, strict=True))
    runs[rr["name"]] = rerank(
        runs[rr["over"]],
        ds.query_ids,
        q_text,
        doc_text,
        lambda pairs: ce.predict(pairs, batch_size=64, show_progress_bar=False).tolist(),
        rr["depth"],
    )
    timings[rr["name"]] = time.perf_counter() - t
    log(f"{rr['name']} done in {timings[rr['name']]:.1f}s")

    scores = {system: score_all(run, ds.qrels, ds.query_ids) for system, run in runs.items()}
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "absent"
    out = {
        "dataset": name,
        "split": CONFIG["datasets"][name]["split"],
        "n_docs": ds.n_docs,
        "n_queries": ds.n_queries,
        "mean_relevant_per_query": round(
            float(np.mean([sum(1 for g in ds.qrels[q].values() if g > 0) for q in ds.query_ids])), 4
        ),
        "graded": bool(any(g > 1 for j in ds.qrels.values() for g in j.values())),
        "query_ids": ds.query_ids,
        "features": features,
        "scores": scores,
        "revisions": revisions,
        "versions": versions,
        "timings_seconds": {k: round(v, 1) for k, v in timings.items()},
        "machine": {"cpus": os.cpu_count(), "python": platform.python_version(), "system": platform.platform()},
    }
    (HERE / "results").mkdir(exist_ok=True)
    text = json.dumps(out, separators=(",", ":"), sort_keys=True)
    (HERE / "results" / f"{name}.json").write_text(text + "\n")
    means = {s: round(float(np.mean(v["ndcg10"])), 4) for s, v in scores.items()}
    log(f"nDCG@10: {means}")
    print(f"BEGIN-RESULTS {name}")
    print(text)
    print(f"END-RESULTS {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
