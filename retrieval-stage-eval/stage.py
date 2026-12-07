"""Command line for the four stages of the experiment, and a plan of the parallel jobs.

    python stage.py plan                                   # JSON job matrices for CI
    python stage.py encode --dataset fiqa --encoder bge-base --shard 3
    python stage.py search --dataset fiqa
    python stage.py rerank --dataset fiqa --shard 0
    python stage.py score --dataset fiqa                   # writes results/fiqa.json
    python stage.py all --dataset scifact                  # every stage in one process

Shard counts come from ``config.json`` (``shards``). ``score`` prints the results JSON between
``BEGIN-RESULTS`` and ``END-RESULTS`` lines so it can be read from a CI log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from retrieval_eval import pipeline  # noqa: E402

CONFIG = json.loads((HERE / "config.json").read_text())
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def plan() -> dict:
    encode, rerank = [], []
    for d, s in CONFIG["shards"].items():
        for enc, of in s["encode"].items():
            encode += [{"dataset": d, "encoder": enc, "shard": i, "of": of} for i in range(of)]
        rerank += [{"dataset": d, "shard": i, "of": s["rerank"]} for i in range(s["rerank"])]
    return {"encode": encode, "rerank": rerank}


def threads() -> None:
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    log(f"torch {torch.__version__} with {torch.get_num_threads()} threads on {os.cpu_count()} CPUs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "encode", "search", "rerank", "score", "all"])
    ap.add_argument("--dataset", choices=sorted(CONFIG["datasets"]))
    ap.add_argument("--encoder", choices=[e["name"] for e in CONFIG["encoders"]])
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()

    if args.stage == "plan":
        p = plan()
        print(f"encode={json.dumps(p['encode'], separators=(',', ':'))}")
        print(f"rerank={json.dumps(p['rerank'], separators=(',', ':'))}")
        return 0
    if args.dataset is None:
        ap.error("--dataset is required")
    d = args.dataset
    shards = CONFIG["shards"][d]
    threads()

    if args.stage in ("encode", "all"):
        encoders = [args.encoder] if args.stage == "encode" else [e["name"] for e in CONFIG["encoders"]]
        for enc in encoders:
            of = shards["encode"][enc]
            for shard in [args.shard] if args.stage == "encode" else range(of):
                m = pipeline.encode_shard(HERE, CONFIG, d, enc, shard, of)
                n = m["hi"] - m["lo"]
                log(
                    f"{d} {enc} shard {shard + 1}/{of}: {n:,} documents in {m['seconds']:.0f}s "
                    f"({n / m['seconds']:.1f}/s)"
                )
    if args.stage in ("search", "all"):
        out = pipeline.search(HERE, CONFIG, d)
        log(f"{d} search done: " + ", ".join(f"{k} {v:.0f}s" for k, v in out["timings"].items()))
    if args.stage in ("rerank", "all"):
        for shard in [args.shard] if args.stage == "rerank" else range(shards["rerank"]):
            out = pipeline.rerank_shard(HERE, CONFIG, d, shard, shards["rerank"])
            log(
                f"{d} rerank shard {shard + 1}/{shards['rerank']}: queries {out['lo']}-{out['hi']} "
                f"in {out['seconds']:.0f}s"
            )
    if args.stage in ("score", "all"):
        out = pipeline.score(HERE, CONFIG, d)
        means = {s: round(sum(v["ndcg10"]) / len(v["ndcg10"]), 4) for s, v in out["scores"].items()}
        log(f"{d} nDCG@10: {means}")
        print(f"BEGIN-RESULTS {d}")
        print((HERE / "results" / f"{d}.json").read_text().strip())
        print(f"END-RESULTS {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
