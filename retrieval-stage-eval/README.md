# Retrieval measured on its own: BM25, dense, hybrid and reranked retrieval on five BEIR test sets

Companion code for a Medium article that follows up "Retrieval-Augmented Generation vs Continued Pretraining". In a retrieval-augmented system, the generator can only answer from what retrieval puts in front of it, so retrieval has to be measured on its own, query by query, before anyone scores the answers. This folder does that for eight retrievers on five public test sets, with paired bootstrap intervals for every comparison.

The project is repository first. The article is written from the numbers in `output.txt`, and nothing in it comes from elsewhere.

## Design

- **Data.** Five BEIR test sets small enough for CPU runners: SciFact (5,183 documents, 300 queries), NFCorpus (3,633 and 323, graded judgements), ArguAna (8,674 and 1,406), SCIDOCS (25,657 and 1,000) and FiQA-2018 (57,638 and 648). That makes 3,677 queries in all. Every evaluated query has at least one relevant document. The zips come from BEIR's server at UKP Lab and are checked against the MD5 in BEIR's README at commit `ef83d29` and against the size and SHA-256 in `../data_sources/beir-benchmark-subsets.json`, which pins the external reference `beir-benchmark-subsets` in the data registry (DiogoRibeiro7/data). The bytes are never committed.
- **Retrievers.**
  - BM25 (bm25s, Lucene variant, *k1* = 0.9, *b* = 0.4, English stop words and Snowball stemming).
  - Three dense encoders with exact cosine search: all-MiniLM-L6-v2, bge-small-en-v1.5 and bge-base-en-v1.5 (BGE queries carry their retrieval instruction).
  - Reciprocal rank fusion of BM25 with each encoder (*k* = 60, equal weights).
  - A cross-encoder (ms-marco-MiniLM-L6-v2) reranking the first 50 documents of the BM25 + bge-base fusion.

  Documents are `title + text`, cut to 256 tokens by every model. Ranked lists are 100 deep and drop a document whose id equals the query id, as BEIR does.
- **Measures, per query.** nDCG@10 (trec_eval definitions, linear gains), recall@10, recall@100, MRR@10 and hit@10 (any relevant document in the top 10).
- **Inference.** Paired percentile bootstrap over queries (10,000 resamples) for every comparison, with a two-sided p-value and the minimum detectable difference at 80% power, 2.8 times the standard error of the paired mean.
- **Model revisions** are pinned in `config.json`: MiniLM `1110a24`, bge-small `5c38ec7`, bge-base `a5beb1e`, cross-encoder `233902d`.

## What it finds

All numbers are from `output.txt`.

- **The best dense encoder beat BM25 on all five sets**, by 0.06 (SciFact) to 0.23 (ArguAna) nDCG@10, every interval clear of zero (bge-base: SciFact 0.737, NFCorpus 0.376, ArguAna 0.635, SCIDOCS 0.217, FiQA 0.401).
- **The encoders reproduce published scores.** Across the three encoders and five sets, nDCG@10 is within 0.012 of the MTEB results for the same model revisions (mean absolute gap 0.003). BM25 is within 0.012 of the Pyserini reproductions of BEIR (Kamalloo et al., 2024). ArguAna BM25 (0.409) sits with those reproductions (0.397 flat, 0.414 multifield), not with the 0.315 of the original BEIR paper.
- **Equal-weight fusion with BM25 did not help the strong encoder.** Against bge-base alone, the hybrid's nDCG@10 changed by −0.002 (SciFact) and −0.007 (NFCorpus), with both intervals including zero. It fell by 0.072 (ArguAna), 0.023 (SCIDOCS) and 0.036 (FiQA), with intervals excluding zero. Against BM25 alone, the hybrid was better everywhere.
- **Fusion helps when its two lists are close.** Over the 15 pairs of encoder and dataset, the hybrid's gain over its dense half falls as the dense lead over BM25 grows (Spearman −0.87). All four pairs with a lead of 0.026 or less gained (MiniLM and bge-small on SciFact and NFCorpus, +0.016 to +0.073). No pair with a lead of 0.053 or more gained, and seven of those eleven lost.
- **The MS MARCO cross-encoder made the fused ranking worse on three sets**: −0.051 (SciFact), −0.089 (ArguAna) and −0.021 (SCIDOCS). On NFCorpus (−0.010) and FiQA (+0.004) the intervals include zero.
- **The gate.** Each change is kept when its 95% interval is above zero, dropped when below, and otherwise undecided. Swapping BM25 for bge-base: keep on 5 of 5. Adding BM25 to bge-base by fusion: drop on 3, undecided on 2. Adding the cross-encoder after the hybrid: drop on 3, undecided on 2. bge-base instead of bge-small: keep on 4, undecided on 1. Even a change that loses on average helps some queries: the cross-encoder raised nDCG@10 on 13% (SciFact) to 28% (NFCorpus) of the queries and lowered it on 25% to 44%.
- **No retriever was best everywhere in a way the queries can show.** bge-base had the highest mean on all five sets, but on four of them at least one other retriever cannot be separated from it.
- **The ceiling.** The best retriever puts no relevant document in its top 10 for 12.0% (SciFact), 25.1% (NFCorpus), 11.4% (ArguAna), 37.7% (SCIDOCS) and 30.2% (FiQA) of the queries. No retriever of the eight finds one for 5.0%, 18.6%, 4.1%, 21.4% and 17.4%. Suppose a reader answers correctly with probability 0.8 whenever a relevant document is in the top 10, an assumption. Then retrieval accounts for 39% to 75% of the wrong answers, depending on the set.
- **Who misses what.** Queries found only by bge-base outnumber those found only by BM25 on every set (FiQA: 171 to 30, ArguAna: 332 to 36). Fusion recovers 60% to 70% of the one-sided queries.
- **Cost.** Embedding is the cost. bge-base ran at about 3.5 to 12 documents a second per runner (2 threads), MiniLM at 20 to 42. Embedding, search and reranking took 9.2 hours of runner time, about 12 hours with each job's installation.

## Reproduce

Light (every pull request): rebuild the report and figures from the committed per-query results.

```
python -m pip install numpy==2.5.5 scipy==1.18.1 bm25s==0.3.17 PyStemmer==3.1.0 matplotlib==3.11.2
python -m unittest discover -s tests -v
python report.py > output.txt
python figures.py
```

Full (on demand): run the workflow *Reproduce retrieval-stage-eval* from the Actions tab. It plans about 50 jobs from `config.json` (`shards`): encode corpus shards, then search, rerank query shards and score. It then compares the fresh report with `output.txt`. Locally, one dataset end to end:

```
python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python fetch.py --dataset scifact
python stage.py all --dataset scifact
```

## Files

- `config.json`: datasets with BEIR's MD5, BM25 settings, encoders and reranker with pinned revisions, fusion and depth, bootstrap, and shard counts.
- `fetch.py`: download and check one zip, or all of them.
- `stage.py`: the four stages (`encode`, `search`, `rerank`, `score`), `all`, and `plan` for CI.
- `src/retrieval_eval/`: `beir.py` (reader), `rank.py` (BM25, dense search, RRF, rerank), `metrics.py`, `stats.py` (paired bootstrap, overlap) and `pipeline.py` (stages).
- `results/<dataset>.json`: per-query scores of every retriever, query ids, query features, revisions, versions and timings. No dataset text.
- `report.py` writes `output.txt` and `results/summary.json`. `figures.py` writes `publication_figures/fig1` to `fig5`.
- `tests/`: metrics, fusion, reranking, BM25, statistics and the reader on cases worked by hand, plus the four stages end to end on a toy zip with stand-in models.

## Sources

Thakur et al. (2021), BEIR, NeurIPS Datasets and Benchmarks. Original datasets: Wadden et al. (2020) SciFact. Boteva et al. (2016) NFCorpus. Wachsmuth, Syed and Stein (2018) ArguAna. Cohan et al. (2020) SCIDOCS. Maia et al. (2018) FiQA. Their terms are recorded in the registry. Cormack, Clarke and Büttcher (2009), reciprocal rank fusion. Kamalloo et al. (2024), Resources for Brewing BEIR, SIGIR. Muennighoff et al. (2023), MTEB, results at embeddings-benchmark/results commit `f19e32b`. Xiao et al. (2023), C-Pack (BGE). Reimers and Gurevych (2019), Sentence-BERT.
