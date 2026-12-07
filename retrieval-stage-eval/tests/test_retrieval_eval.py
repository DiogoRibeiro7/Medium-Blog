"""Checks of the metrics, fusion, reranking, BM25 wrapper, statistics and BEIR loader on cases worked by hand."""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval_eval import beir  # noqa: E402
from retrieval_eval.metrics import hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k, score_all  # noqa: E402
from retrieval_eval.rank import bm25_rankings, dense_rankings, rerank, rrf  # noqa: E402
from retrieval_eval.stats import miss_overlap, paired_bootstrap  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_ndcg_binary(self) -> None:
        # relevant at ranks 2 and 4 of two relevant documents
        r = ["x", "a", "y", "b"]
        j = {"a": 1, "b": 1}
        dcg = 1 / math.log2(3) + 1 / math.log2(5)
        idcg = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(r, j, 10), dcg / idcg)

    def test_ndcg_graded_and_cutoff(self) -> None:
        j = {"a": 2, "b": 1, "c": 0}
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], j, 10), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], j, 1), 1 / 2)
        self.assertEqual(ndcg_at_k(["c"], j, 10), 0.0)

    def test_recall_hit_mrr(self) -> None:
        j = {"a": 1, "b": 1, "z": 0}
        r = ["q", "z", "a"]
        self.assertEqual(recall_at_k(r, j, 10), 0.5)
        self.assertEqual(recall_at_k(r, j, 2), 0.0)
        self.assertEqual(hit_at_k(r, j, 3), 1.0)
        self.assertEqual(hit_at_k(r, j, 2), 0.0)
        self.assertAlmostEqual(mrr_at_k(r, j, 10), 1 / 3)

    def test_score_all_order(self) -> None:
        s = score_all({"q1": ["a"], "q2": ["b"]}, {"q1": {"a": 1}, "q2": {"a": 1}}, ["q2", "q1"])
        self.assertEqual(s["hit10"], [0.0, 1.0])


class TestRank(unittest.TestCase):
    def test_rrf(self) -> None:
        runs = [{"q": ["a", "b", "c"]}, {"q": ["b", "d"]}]
        fused = rrf(runs, ["q"], k=60, depth=10)
        # b: 1/62 + 1/61 beats a: 1/61; d (1/62) ties c (1/63)? no, d higher than c
        self.assertEqual(fused["q"], ["b", "a", "d", "c"])

    def test_rrf_depth(self) -> None:
        self.assertEqual(rrf([{"q": ["a", "b", "c"]}], ["q"], k=60, depth=2)["q"], ["a", "b"])

    def test_dense_excludes_query_id_and_ties(self) -> None:
        docs = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        q = np.array([[1, 0]], dtype=np.float32)
        r = dense_rankings(docs, q, ["d0", "q0", "d2"], ["q0"], depth=3)
        self.assertEqual(r["q0"], ["d0", "d2"])

    def test_rerank_head_only(self) -> None:
        base = {"q": ["a", "b", "c", "d"]}
        score = {"a": 0.1, "b": 0.9, "c": 0.5, "d": 1.0}
        out = rerank(base, ["q"], {"q": "x"}, {d: d for d in score}, lambda p: [score[t] for _, t in p], depth=3)
        self.assertEqual(out["q"], ["b", "c", "a", "d"])

    def test_bm25_drops_non_matching(self) -> None:
        docs = ["the cat sat on the mat", "dogs run in the park", "replacement part 7741 procedure"]
        runs, feats = bm25_rankings(
            ["d1", "d2", "d3"],
            docs,
            ["q1", "q2"],
            ["cat mat", "part 7741 for unknownterm"],
            k1=0.9,
            b=0.4,
            method="lucene",
            stopwords="en",
            stemmer="english",
            depth=10,
        )
        self.assertEqual(runs["q1"], ["d1"])
        self.assertEqual(runs["q2"], ["d3"])
        self.assertEqual(feats["has_digit"], [0.0, 1.0])
        self.assertEqual(feats["n_terms"], [2.0, 3.0])
        self.assertGreater(feats["max_idf"][1], 0.0)


class TestStats(unittest.TestCase):
    def test_paired_bootstrap(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(0.5, 0.1, 400)
        b = a - 0.05 + rng.normal(0, 0.01, 400)
        p = paired_bootstrap(a, b, resamples=2000, seed=1)
        self.assertAlmostEqual(p.diff, 0.05, delta=0.005)
        self.assertTrue(p.excludes_zero)
        self.assertLess(p.p_two_sided, 0.01)
        self.assertAlmostEqual(p.mdd, 2.8 * p.sd_diff / 20)

    def test_null(self) -> None:
        a = np.array([0.0, 1.0] * 50)
        p = paired_bootstrap(a, a[::-1].copy(), resamples=2000, seed=2)
        self.assertFalse(p.excludes_zero)

    def test_overlap(self) -> None:
        self.assertEqual(
            miss_overlap(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])),
            {"both": 1, "only_a": 1, "only_b": 1, "neither": 1},
        )


class TestBeir(unittest.TestCase):
    def test_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.zip"
            with zipfile.ZipFile(path, "w") as zf:
                corpus = io.StringIO()
                for i, (t, x) in enumerate([("Title A", "alpha text"), ("", "beta text")]):
                    corpus.write(json.dumps({"_id": f"d{i}", "title": t, "text": x}) + "\n")
                zf.writestr("toy/corpus.jsonl", corpus.getvalue())
                zf.writestr(
                    "toy/queries.jsonl",
                    "\n".join(
                        json.dumps({"_id": q, "text": t}) for q, t in [("q1", "alpha"), ("q2", "beta"), ("q3", "x")]
                    ),
                )
                zf.writestr("toy/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq2\td1\t1\nq1\td0\t2\nq3\td0\t0\n")
            ds = beir.load(path, "toy")
        self.assertEqual(ds.doc_texts, ["Title A alpha text", "beta text"])
        self.assertEqual(ds.query_ids, ["q1", "q2"])
        self.assertEqual(ds.qrels["q1"], {"d0": 2})


if __name__ == "__main__":
    unittest.main()
