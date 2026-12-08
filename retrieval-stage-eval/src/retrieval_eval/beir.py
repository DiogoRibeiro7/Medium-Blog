"""Read a BEIR dataset straight from its distribution zip.

A BEIR zip holds ``<name>/corpus.jsonl``, ``<name>/queries.jsonl`` and ``<name>/qrels/<split>.tsv``.
Documents are searched as ``title + " " + text``, the convention of the BEIR evaluation code. Only
queries with at least one judgement above zero in the split are evaluated.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    """A corpus, the evaluated queries and their graded judgements."""

    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]

    @property
    def n_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def n_queries(self) -> int:
        return len(self.query_ids)


def _member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [n for n in zf.namelist() if n.endswith(suffix) and "__MACOSX" not in n]
    if len(matches) != 1:
        raise ValueError(f"expected one member ending in {suffix!r}, found {matches}")
    return matches[0]


def read_qrels(text: str) -> dict[str, dict[str, int]]:
    """Parse a BEIR qrels TSV (header ``query-id corpus-id score``) into graded judgements."""
    qrels: dict[str, dict[str, int]] = {}
    reader = csv.reader(io.StringIO(text), delimiter="\t")
    header = next(reader)
    if [h.strip() for h in header[:3]] != ["query-id", "corpus-id", "score"]:
        raise ValueError(f"unexpected qrels header {header}")
    for row in reader:
        if not row:
            continue
        qid, did, score = row[0].strip(), row[1].strip(), int(row[2])
        qrels.setdefault(qid, {})[did] = score
    return qrels


def load(zip_path: Path, name: str, split: str = "test") -> Dataset:
    """Load corpus, queries and qrels of one split from a BEIR zip."""
    with zipfile.ZipFile(zip_path) as zf:
        doc_ids: list[str] = []
        doc_texts: list[str] = []
        with zf.open(_member(zf, "corpus.jsonl")) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                if not line.strip():
                    continue
                d = json.loads(line)
                title = (d.get("title") or "").strip()
                text = (d.get("text") or "").strip()
                doc_ids.append(str(d["_id"]))
                doc_texts.append(f"{title} {text}".strip())
        queries: dict[str, str] = {}
        with zf.open(_member(zf, "queries.jsonl")) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                if line.strip():
                    q = json.loads(line)
                    queries[str(q["_id"])] = q["text"]
        qrels_all = read_qrels(zf.read(_member(zf, f"qrels/{split}.tsv")).decode("utf-8"))
    qrels = {q: j for q, j in qrels_all.items() if any(v > 0 for v in j.values()) and q in queries}
    query_ids = sorted(qrels)
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError(f"{name}: duplicate document ids")
    return Dataset(
        name=name,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        query_ids=query_ids,
        query_texts=[queries[q] for q in query_ids],
        qrels=qrels,
    )
