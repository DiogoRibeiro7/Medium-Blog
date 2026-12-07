"""Turn the per-query results of every dataset into the numbers the article uses.

    python report.py > output.txt

Reads ``results/<dataset>.json`` (written by ``run.py``) and writes ``results/summary.json`` for
``figures.py``. Every number in the article comes from this report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from retrieval_eval.stats import miss_overlap, paired_bootstrap  # noqa: E402

CONFIG = json.loads((HERE / "config.json").read_text())
DATASETS = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa"]
LABEL = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "fiqa": "FiQA-2018",
}
SYSTEMS = [
    "bm25",
    "dense-minilm",
    "dense-bge-small",
    "dense-bge-base",
    "hybrid-minilm",
    "hybrid-bge-small",
    "hybrid-bge-base",
    "rerank",
]
COMPARISONS = [
    ("dense-bge-base", "bm25", "best dense encoder vs BM25"),
    ("hybrid-bge-base", "dense-bge-base", "hybrid vs its dense half"),
    ("hybrid-bge-base", "bm25", "hybrid vs BM25"),
    ("rerank", "hybrid-bge-base", "cross-encoder rerank vs hybrid"),
    ("dense-bge-base", "dense-bge-small", "bge-base vs bge-small"),
    ("dense-bge-small", "dense-minilm", "bge-small vs MiniLM"),
]
READER_ACCURACY = (0.7, 0.8, 0.9)
# Published nDCG@10 for comparison. MTEB: embeddings-benchmark/results at f19e32b, same model revisions
# for the two BGE models (FiQA2018 from the "external" folder). BEIR: Thakur et al. (2021), Table 2,
# BM25 (Anserini) and BM25 + CE (ms-marco-MiniLM-L-6-v2 reranking the top 100 of BM25).
MTEB = {
    "dense-bge-base": {
        "scifact": 0.74345,
        "nfcorpus": 0.37367,
        "arguana": 0.63752,
        "scidocs": 0.21725,
        "fiqa": 0.40646,
    },
    "dense-bge-small": {
        "scifact": 0.71273,
        "nfcorpus": 0.34264,
        "arguana": 0.60348,
        "scidocs": 0.20518,
        "fiqa": 0.40343,
    },
    "dense-minilm": {"scifact": 0.64508, "nfcorpus": 0.31594, "arguana": 0.50167, "scidocs": 0.21641, "fiqa": 0.36867},
}
BEIR = {
    "bm25": {"scifact": 0.665, "nfcorpus": 0.325, "arguana": 0.315, "scidocs": 0.158, "fiqa": 0.236},
    "bm25+ce": {"scifact": 0.688, "nfcorpus": 0.350, "arguana": 0.311, "scidocs": 0.166, "fiqa": 0.347},
}
# BM25 reproductions in Pyserini (Kamalloo et al., SIGIR 2024): flat and multifield indexes.
BM25_PYSERINI = {
    "flat": {"scifact": 0.679, "nfcorpus": 0.322, "arguana": 0.397, "scidocs": 0.149, "fiqa": 0.236},
    "multifield": {"scifact": 0.665, "nfcorpus": 0.325, "arguana": 0.414, "scidocs": 0.158, "fiqa": 0.236},
}
GATES = [
    ("dense-bge-base", "bm25", "replace BM25 by the bge-base encoder"),
    ("hybrid-bge-base", "dense-bge-base", "add BM25 to bge-base by RRF"),
    ("rerank", "hybrid-bge-base", "add the cross-encoder after the hybrid"),
    ("dense-bge-base", "dense-bge-small", "use bge-base instead of bge-small"),
]
B = CONFIG["bootstrap"]["resamples"]
SEED = CONFIG["bootstrap"]["seed"]


def load() -> dict[str, dict]:
    out = {}
    for d in DATASETS:
        p = HERE / "results" / f"{d}.json"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        out[d] = json.loads(p.read_text())
    return out


def arr(res: dict, system: str, metric: str) -> np.ndarray:
    return np.asarray(res["scores"][system][metric], dtype=float)


def seed_for(*parts: str) -> int:
    return SEED + sum(ord(c) for c in "/".join(parts))


def mean_interval(x: np.ndarray, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap interval of a mean over queries."""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(B, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    data = load()
    summary: dict[str, object] = {"datasets": {}, "comparisons": {}, "overlap": {}, "features": {}}

    print("Retrieval measured on its own: five BEIR test sets, eight retrievers")
    print("=" * 78)
    first = data[DATASETS[0]]
    print("\nModels (revision pinned per run)")
    for repo, rev in sorted(first["revisions"].items()):
        same = all(data[d]["revisions"].get(repo) == rev for d in DATASETS)
        print(f"  {repo} @ {rev}{'' if same else '  (DIFFERS ACROSS DATASETS)'}")
    print("Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(first["versions"].items())))
    print(
        f"BM25: {CONFIG['bm25']}; fusion: RRF k = {CONFIG['rrf_k']}; depth {CONFIG['depth']}; "
        f"rerank depth {CONFIG['reranker']['depth']}; bootstrap {B:,} resamples over queries"
    )

    # 1. Datasets --------------------------------------------------------------------------
    print("\n1. Datasets (test split, queries with at least one relevant document)")
    print("   query terms: distinct BM25 tokens after stop words and stemming")
    total_q = 0
    for d in DATASETS:
        r = data[d]
        total_q += r["n_queries"]
        print(
            f"  {LABEL[d]:<10} {r['n_docs']:>7,} documents  {r['n_queries']:>5,} queries  "
            f"{r['mean_relevant_per_query']:.2f} relevant per query  graded={r['graded']}  "
            f"median query {np.median(r['features']['n_terms']):.0f} distinct terms"
        )
        summary["datasets"][d] = {
            "n_docs": r["n_docs"],
            "n_queries": r["n_queries"],
            "relevant_per_query": r["mean_relevant_per_query"],
            "graded": r["graded"],
        }
    print(f"  {total_q:,} queries in all")

    # 2. Means ------------------------------------------------------------------------------
    print("\n2. Mean per query: nDCG@10 / recall@10 / recall@100 / no relevant document in the top 10")
    means: dict[str, dict[str, dict[str, float]]] = {}
    for d in DATASETS:
        print(f"  {LABEL[d]}")
        means[d] = {}
        for s in SYSTEMS:
            m = {k: float(arr(data[d], s, k).mean()) for k in ("ndcg10", "recall10", "recall100", "hit10", "mrr10")}
            m["miss10"] = 1 - m["hit10"]
            m["ndcg10_lo"], m["ndcg10_hi"] = mean_interval(arr(data[d], s, "ndcg10"), seed_for(d, s, "mean"))
            means[d][s] = m
            print(f"    {s:<17} {m['ndcg10']:.3f}  {m['recall10']:.3f}  {m['recall100']:.3f}  {pct(m['miss10']):>6}")
        best = max(SYSTEMS, key=lambda s: means[d][s]["ndcg10"])
        print(f"    best by nDCG@10: {best}")
        summary["datasets"][d]["means"] = means[d]
        summary["datasets"][d]["best"] = best
    macro = {s: float(np.mean([means[d][s]["ndcg10"] for d in DATASETS])) for s in SYSTEMS}
    print(
        "  Unweighted mean over the five datasets (nDCG@10): "
        + ", ".join(f"{s} {v:.3f}" for s, v in sorted(macro.items(), key=lambda kv: -kv[1]))
    )
    summary["macro_ndcg10"] = macro

    # 3. The ceiling --------------------------------------------------------------------------
    print("\n3. The ceiling retrieval sets on any answer")
    for d in DATASETS:
        r = data[d]
        hits = np.vstack([arr(r, s, "hit10") for s in SYSTEMS])
        none_hit = float(np.mean(hits.max(axis=0) == 0))
        best = summary["datasets"][d]["best"]
        miss_best = means[d][best]["miss10"]
        in_11_100 = float(np.mean((arr(r, best, "hit10") == 0) & (arr(r, best, "recall100") > 0)))
        print(
            f"  {LABEL[d]:<10} best system misses {pct(miss_best)}; no system of the eight finds a relevant "
            f"document in its top 10 for {pct(none_hit)}; best system has one at ranks 11-100 for {pct(in_11_100)}"
        )
        summary["datasets"][d].update({"none_hit10": none_hit, "best_miss10": miss_best, "best_in_11_100": in_11_100})
    print("  If a reader answers correctly with probability a when a relevant document is in the top 10 and")
    print("  never otherwise (an assumption), end-to-end accuracy is a x hit@10 and the share of wrong answers")
    print("  due to retrieval is (1 - hit) / (1 - a x hit):")
    shares: dict[str, dict[str, float]] = {}
    for d in DATASETS:
        best = summary["datasets"][d]["best"]
        h = means[d][best]["hit10"]
        shares[d] = {str(a): (1 - h) / (1 - a * h) for a in READER_ACCURACY}
        print(
            f"    {LABEL[d]:<10} hit@10 {h:.3f}: "
            + ", ".join(
                f"a = {a}: end-to-end {a * h:.3f}, retrieval share {pct(shares[d][str(a)])}" for a in READER_ACCURACY
            )
        )
    summary["retrieval_share"] = shares

    # 4. Paired comparisons -----------------------------------------------------------------
    print("\n4. Paired differences in nDCG@10, bootstrap over queries (95% interval, p, minimum detectable difference)")
    for a_sys, b_sys, label in COMPARISONS:
        print(f"  {label}  ({a_sys} - {b_sys})")
        rows = {}
        clear = 0
        for d in DATASETS:
            p = paired_bootstrap(
                arr(data[d], a_sys, "ndcg10"), arr(data[d], b_sys, "ndcg10"), B, seed_for(d, a_sys, b_sys)
            )
            clear += p.excludes_zero
            rows[d] = p.__dict__
            print(
                f"    {LABEL[d]:<10} {p.diff:+.4f}  [{p.lo:+.4f}, {p.hi:+.4f}]  p = {p.p_two_sided:.4f}  "
                f"MDD {p.mdd:.4f}  n = {p.n}{'' if p.excludes_zero else '   (interval includes 0)'}"
            )
        print(f"    interval excludes zero in {clear} of {len(DATASETS)} datasets")
        summary["comparisons"][f"{a_sys}|{b_sys}"] = {"label": label, "rows": rows, "clear": clear}

    print("\n5. Is the top system distinguishable from the runner-up? (nDCG@10)")
    for d in DATASETS:
        order = sorted(SYSTEMS, key=lambda s: -means[d][s]["ndcg10"])
        p = paired_bootstrap(arr(data[d], order[0], "ndcg10"), arr(data[d], order[1], "ndcg10"), B, seed_for(d, "top"))
        tied = [
            s
            for s in order[1:]
            if not paired_bootstrap(
                arr(data[d], order[0], "ndcg10"), arr(data[d], s, "ndcg10"), B, seed_for(d, "tie", s)
            ).excludes_zero
        ]
        print(
            f"    {LABEL[d]:<10} {order[0]} over {order[1]}: {p.diff:+.4f} [{p.lo:+.4f}, {p.hi:+.4f}]; "
            f"not separable from the top: {', '.join(tied) if tied else 'none'}"
        )
        summary["datasets"][d]["order"] = order
        summary["datasets"][d]["tied_with_top"] = tied

    # 6. Who misses what -----------------------------------------------------------------------
    print("\n6. Misses at 10: BM25 against bge-base, and what the hybrid recovers")
    for d in DATASETS:
        r = data[d]
        hb, hd, hh = arr(r, "bm25", "hit10"), arr(r, "dense-bge-base", "hit10"), arr(r, "hybrid-bge-base", "hit10")
        o = miss_overlap(hb, hd)
        only_one = (hb > 0) ^ (hd > 0)
        recovered = float(np.mean(hh[only_one] > 0)) if only_one.any() else float("nan")
        lost = int(np.sum((hb > 0) & (hd > 0) & (hh == 0)))
        n = r["n_queries"]
        print(
            f"    {LABEL[d]:<10} both {o['both']:>4}  BM25 only {o['only_a']:>4}  dense only {o['only_b']:>4}  "
            f"neither {o['neither']:>4}  (n = {n}); hybrid finds {pct(recovered)} of the one-sided queries, "
            f"loses {lost} both found"
        )
        summary["overlap"][d] = {**o, "n": n, "hybrid_recovers": recovered, "hybrid_loses_both": lost}

    print("\n    Fusion gain against the gap between the two lists it fuses (nDCG@10, all three encoders)")
    print("    gap = dense minus BM25, gain = hybrid minus dense, 95% interval of the gain")
    pairs = []
    for enc in ("minilm", "bge-small", "bge-base"):
        for d in DATASETS:
            dense, hybrid, bm = (
                arr(data[d], f"{k}-{enc}" if k != "bm25" else k, "ndcg10") for k in ("dense", "hybrid", "bm25")
            )
            gap = float(np.mean(dense - bm))
            p = paired_bootstrap(hybrid, dense, B, seed_for(d, f"hybrid-{enc}", f"dense-{enc}"))
            pairs.append((gap, p.diff, p.lo, p.hi, enc, d))
    for gap, diff, lo, hi, enc, d in sorted(pairs):
        print(f"    {LABEL[d]:<10} {enc:<9} gap {gap:+.3f}  gain {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    gaps_, gains_ = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    rho = float(np.corrcoef(np.argsort(np.argsort(gaps_)), np.argsort(np.argsort(gains_)))[0, 1])
    print(
        f"    Spearman correlation of gap and gain over the 15 pairs: {rho:+.2f}. "
        f"Gain interval above zero in {sum(p[2] > 0 for p in pairs)}, below zero in {sum(p[3] < 0 for p in pairs)}"
    )
    summary["fusion_gap_gain"] = [
        {"encoder": e, "dataset": d, "gap": g, "gain": x, "lo": lo, "hi": hi} for g, x, lo, hi, e, d in pairs
    ]
    summary["fusion_gap_gain_spearman"] = rho

    # 7. Query features ---------------------------------------------------------------------
    print("\n7. Miss rate at 10 by kind of query (BM25 / bge-base / hybrid)")
    pooled: dict[str, list[np.ndarray]] = {}
    for d in DATASETS:
        r = data[d]
        digit = np.asarray(r["features"]["has_digit"]) > 0
        idf = np.asarray(r["features"]["max_idf"])
        rare = idf >= np.quantile(idf, 0.75)
        miss = {s: 1 - arr(r, s, "hit10") for s in ("bm25", "dense-bge-base", "hybrid-bge-base")}
        rows = {}
        for name, mask in (
            ("with a digit", digit),
            ("no digit", ~digit),
            ("rarest-term quartile", rare),
            ("other quartiles", ~rare),
        ):
            if mask.sum() == 0:
                continue
            vals = {s: float(miss[s][mask].mean()) for s in miss}
            rows[name] = {"n": int(mask.sum()), **vals}
            pooled.setdefault(name, []).append(
                np.vstack([miss["bm25"][mask], miss["dense-bge-base"][mask], miss["hybrid-bge-base"][mask]])
            )
        print(
            f"    {LABEL[d]}: "
            + "; ".join(
                f"{k} (n={v['n']}) {pct(v['bm25'])} / {pct(v['dense-bge-base'])} / {pct(v['hybrid-bge-base'])}"
                for k, v in rows.items()
            )
        )
        summary["features"][d] = rows
    print("    Pooled over the five datasets (each query once):")
    pooled_out = {}
    for name, blocks in pooled.items():
        m = np.hstack(blocks)
        p = paired_bootstrap(m[1], m[0], B, seed_for("pooled", name))
        pooled_out[name] = {
            "n": int(m.shape[1]),
            "bm25": float(m[0].mean()),
            "dense": float(m[1].mean()),
            "hybrid": float(m[2].mean()),
            "dense_minus_bm25": p.__dict__,
        }
        print(
            f"      {name:<20} n = {m.shape[1]:>5}: BM25 {pct(m[0].mean())}, bge-base {pct(m[1].mean())}, hybrid "
            f"{pct(m[2].mean())}; dense - BM25 {100 * p.diff:+.1f} points [{100 * p.lo:+.1f}, {100 * p.hi:+.1f}]"
        )
    summary["features_pooled"] = pooled_out

    # 8. Replication ---------------------------------------------------------------------
    print("\n8. Against published numbers (nDCG@10): this run / published")
    for d in DATASETS:
        parts = [f"{s_} {means[d][s_]['ndcg10']:.3f} / {MTEB[s_][d]:.3f}" for s_ in MTEB]
        parts.append(
            f"bm25 {means[d]['bm25']['ndcg10']:.3f} / BEIR {BEIR['bm25'][d]:.3f}, Pyserini flat "
            f"{BM25_PYSERINI['flat'][d]:.3f}, multifield {BM25_PYSERINI['multifield'][d]:.3f}"
        )
        parts.append(f"rerank {means[d]['rerank']['ndcg10']:.3f} / BEIR BM25+CE {BEIR['bm25+ce'][d]:.3f}")
        print(f"    {LABEL[d]:<10} " + "; ".join(parts))
    gaps = [means[d][s_]["ndcg10"] - MTEB[s_][d] for s_ in MTEB for d in DATASETS]
    print(f"    encoders: largest gap to MTEB {max(gaps, key=abs):+.3f}, mean absolute gap {np.mean(np.abs(gaps)):.4f}")
    summary["published"] = {
        "mteb": MTEB,
        "beir": BEIR,
        "bm25_pyserini": BM25_PYSERINI,
        "max_gap_mteb": float(max(gaps, key=abs)),
    }

    # 9. Gates -------------------------------------------------------------------------------
    print("\n9. Does each component earn its place? (nDCG@10, paired, per dataset)")
    print("    rule: keep if the 95% interval is above zero, drop if below, otherwise undecided.")
    print(
        "    for undecided cases, queries needed to detect the observed difference at 80% power = (2.8 sd / |diff|)^2"
    )
    gates = {}
    for new, old, label in GATES:
        print(f"  {label}")
        rows = {}
        for d in DATASETS:
            a, b = arr(data[d], new, "ndcg10"), arr(data[d], old, "ndcg10")
            p = paired_bootstrap(a, b, B, seed_for(d, new, old))
            verdict = "keep" if p.lo > 0 else ("drop" if p.hi < 0 else "undecided")
            need = (2.8 * p.sd_diff / abs(p.diff)) ** 2 if p.diff != 0 else float("inf")
            better, worse = int(np.sum(a > b + 1e-9)), int(np.sum(a < b - 1e-9))
            ha, hb = arr(data[d], new, "hit10"), arr(data[d], old, "hit10")
            gained, lost = int(np.sum((ha > 0) & (hb == 0))), int(np.sum((ha == 0) & (hb > 0)))
            rows[d] = {
                "verdict": verdict,
                "diff": p.diff,
                "lo": p.lo,
                "hi": p.hi,
                "queries_needed": need,
                "better": better,
                "worse": worse,
                "equal": p.n - better - worse,
                "gained10": gained,
                "lost10": lost,
                "n": p.n,
            }
            extra = f", about {need:,.0f} queries to detect it" if verdict == "undecided" else ""
            print(
                f"    {LABEL[d]:<10} {verdict:<9} {p.diff:+.4f}  better on {better}, worse on {worse}, equal on "
                f"{p.n - better - worse} queries, top-10 hit gained {gained}, lost {lost}{extra}"
            )
        counts = {v: sum(r["verdict"] == v for r in rows.values()) for v in ("keep", "drop", "undecided")}
        print(f"    keep {counts['keep']}, drop {counts['drop']}, undecided {counts['undecided']}")
        gates[f"{new}|{old}"] = {"label": label, "rows": rows, "counts": counts}
    sds = []
    for new, old, _label in GATES:
        for d in DATASETS:
            a, b = arr(data[d], new, "ndcg10"), arr(data[d], old, "ndcg10")
            sds.append(float(np.std(a - b, ddof=1)))
    sd_med = float(np.median(sds))
    print(f"  standard deviation of per-query differences: {min(sds):.3f} to {max(sds):.3f}, median {sd_med:.3f}")
    print(
        "  queries needed at the median, 80% power, two-sided 5%: "
        + ", ".join(f"{e:.2f} -> {(2.8 * sd_med / e) ** 2:,.0f}" for e in (0.01, 0.02, 0.03, 0.05))
    )
    summary["gates"] = gates
    summary["gate_sd"] = {"min": min(sds), "max": max(sds), "median": sd_med}

    # 10. Cost -------------------------------------------------------------------------------
    print("\n10. CPU time on a GitHub-hosted runner (seconds)")
    for d in DATASETS:
        t = data[d]["timings_seconds"]
        print(
            f"    {LABEL[d]:<10} "
            + ", ".join(f"{k} {v:,.0f}" for k, v in t.items())
            + f"  ({data[d]['machine']['cpus']} CPUs)"
        )
        n_docs, n_q = data[d]["n_docs"], data[d]["n_queries"]
        rates = ", ".join(f"{k} {n_docs / v:,.1f}" for k, v in t.items() if k.startswith("dense"))
        print(f"      documents per runner-second: {rates}. rerank: {t['rerank'] / n_q:.2f} s per query (50 pairs)")
    summary["timings"] = {d: data[d]["timings_seconds"] for d in DATASETS}

    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n")
    print("\nWrote results/summary.json")


if __name__ == "__main__":
    main()
