"""The four stages end to end on a toy BEIR zip, with stand-in models (no downloads, no PyTorch)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _vec(text: str, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEncoder:
    def __init__(self, repo: str, revision: str | None = None, device: str = "cpu") -> None:
        self.max_seq_length = 0

    def encode(self, texts, **kwargs):  # noqa: ANN001, ANN003, ANN201
        return np.vstack([_vec(t) for t in texts])


class FakeCrossEncoder:
    def __init__(self, repo: str, revision: str | None = None, max_length: int = 0, device: str = "cpu") -> None:
        pass

    def predict(self, pairs, **kwargs):  # noqa: ANN001, ANN003, ANN201
        return np.array([float(_vec(q) @ _vec(d)) for q, d in pairs])


sys.modules["sentence_transformers"] = types.SimpleNamespace(
    SentenceTransformer=FakeEncoder, CrossEncoder=FakeCrossEncoder
)

from retrieval_eval import pipeline  # noqa: E402

DOCS = [
    ("d0", "Cats", "cats sit on mats in the sun"),
    ("d1", "Dogs", "dogs run in the park all day"),
    ("d2", "Parts", "replacement part 7741 for the pump"),
    ("d3", "Mats", "a mat for the kitchen floor"),
    ("d4", "Sun", "the sun is a star"),
]
QUERIES = [("q0", "cats on mats"), ("q1", "pump part 7741"), ("q2", "park dogs"), ("q3", "no judgement")]
QRELS = [("q0", "d0", 2), ("q0", "d3", 1), ("q1", "d2", 1), ("q2", "d1", 1)]


def write_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("toy/corpus.jsonl", "\n".join(json.dumps({"_id": i, "title": t, "text": x}) for i, t, x in DOCS))
        zf.writestr("toy/queries.jsonl", "\n".join(json.dumps({"_id": i, "text": t}) for i, t in QUERIES))
        zf.writestr(
            "toy/qrels/test.tsv", "query-id\tcorpus-id\tscore\n" + "".join(f"{q}\t{d}\t{s}\n" for q, d, s in QRELS)
        )


CONFIG = {
    "datasets": {"toy": {"split": "test"}},
    "bm25": {"k1": 0.9, "b": 0.4, "method": "lucene", "stopwords": "en", "stemmer": "english"},
    "encoders": [
        {"name": "a", "repo": "x/a", "revision": "r" * 40, "query_prefix": "", "max_seq_length": 256},
        {"name": "b", "repo": "x/b", "revision": "s" * 40, "query_prefix": "q: ", "max_seq_length": 256},
    ],
    "reranker": {
        "name": "rerank",
        "repo": "x/c",
        "revision": "t" * 40,
        "over": "hybrid-b",
        "depth": 3,
        "max_length": 256,
    },
    "depth": 4,
    "rrf_k": 60,
    "shards": {"toy": {"encode": {"a": 1, "b": 2}, "rerank": 2}},
}


class TestPipeline(unittest.TestCase):
    def test_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            write_zip(root / "data" / "toy.zip")
            pipeline.encode_shard(root, CONFIG, "toy", "a", 0, 1)
            pipeline.encode_shard(root, CONFIG, "toy", "b", 0, 2)
            pipeline.encode_shard(root, CONFIG, "toy", "b", 1, 2)
            runs = pipeline.search(root, CONFIG, "toy")
            self.assertEqual(runs["query_ids"], ["q0", "q1", "q2"])
            self.assertEqual(set(runs["runs"]), {"bm25", "dense-a", "dense-b", "hybrid-a", "hybrid-b"})
            self.assertEqual(runs["runs"]["bm25"]["q1"][0], "d2")
            pipeline.rerank_shard(root, CONFIG, "toy", 0, 2)
            pipeline.rerank_shard(root, CONFIG, "toy", 1, 2)
            out = pipeline.score(root, CONFIG, "toy")
            self.assertEqual(out["n_queries"], 3)
            self.assertTrue(out["graded"])
            self.assertEqual(len(out["scores"]["rerank"]["ndcg10"]), 3)
            self.assertEqual(out["scores"]["bm25"]["hit10"], [1.0, 1.0, 1.0])
            self.assertTrue((root / "results" / "toy.json").exists())

    def test_missing_shard_is_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            write_zip(root / "data" / "toy.zip")
            pipeline.encode_shard(root, CONFIG, "toy", "a", 0, 1)
            pipeline.encode_shard(root, CONFIG, "toy", "b", 0, 2)
            with self.assertRaises(FileNotFoundError):
                pipeline.search(root, CONFIG, "toy")


if __name__ == "__main__":
    unittest.main()
