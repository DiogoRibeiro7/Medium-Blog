"""Measure encoding speed on the runner: documents per second by model, threads and sequence length.

python bench.py --dataset scifact
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from retrieval_eval import beir  # noqa: E402

CONFIG = json.loads((HERE / "config.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    ds = beir.load(HERE / "data" / f"{args.dataset}.zip", args.dataset)
    docs = ds.doc_texts[: args.n]
    for threads in (2, 4):
        torch.set_num_threads(threads)
        for enc in CONFIG["encoders"]:
            model = SentenceTransformer(enc["repo"], revision=enc["revision"], device="cpu")
            for seq in (256, 512):
                if seq > model.tokenizer.model_max_length:
                    continue
                model.max_seq_length = seq
                model.encode(docs[:16], batch_size=16)
                for bs in (16, 64):
                    t = time.perf_counter()
                    model.encode(docs, batch_size=bs, show_progress_bar=False)
                    dt = time.perf_counter() - t
                    print(
                        f"threads {threads} {enc['name']:<10} seq {seq} batch {bs}: {len(docs) / dt:6.1f} docs/s",
                        flush=True,
                    )
        rr = CONFIG["reranker"]
        ce = CrossEncoder(rr["repo"], revision=rr["revision"], max_length=rr["max_length"], device="cpu")
        pairs = [(ds.query_texts[i % ds.n_queries], d) for i, d in enumerate(docs)]
        t = time.perf_counter()
        ce.predict(pairs, batch_size=64, show_progress_bar=False)
        print(f"threads {threads} cross-encoder: {len(pairs) / (time.perf_counter() - t):6.1f} pairs/s", flush=True)
    lens = sorted(len(model.tokenizer(d)["input_ids"]) for d in ds.doc_texts[:2000])
    print(f"bge tokens per document, first 2,000: median {lens[len(lens) // 2]}, p90 {lens[int(0.9 * len(lens))]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
