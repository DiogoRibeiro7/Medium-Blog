"""Sizing knowledge injection for 100 TB of PDFs: continued pretraining against a retrieval index.

Every number in the article is printed by this script. Nothing is downloaded and no model is run.
The inputs are published figures (each with its source in ``SOURCES``) and a handful of stated
assumptions (each labelled ``assumption`` in ``ASSUMPTIONS``). Three text-yield scenarios carry
the main uncertainty, the share of the corpus bytes that turns into text.

    python sizing.py > output.txt

The script also writes ``results/summary.json``, which ``figures.py`` reads.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

HERE: Final[Path] = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------------
# Published inputs
# --------------------------------------------------------------------------------------------

SOURCES: Final[dict[str, str]] = {
    "safedocs_bytes": "PDF Association (2023): CC-MAIN-2021-31-PDF-UNTRUNCATED, nearly 8 million PDFs, about 8 TB",
    "safedocs_docs": "Foppiano (2026), arXiv:2608.16390: 7,932,654 unique PDFs",
    "safedocs_words": "Foppiano (2026): 32,570,135,761 tokens counted by Apache Tika (whitespace/ICU, no OCR)",
    "safedocs_empty": "Foppiano (2026): about 8.1% of documents have zero tokens without OCR",
    "capacity": "Allen-Zhu and Li (2025), Physics of Language Models 3.3: 2 bits/param at 1000 exposures, "
    "about 1 bit/param at 100 (GPT-2), LLaMA architecture up to 1.3x worse at 100",
    "junk": "Allen-Zhu and Li (2025), Result 10: with 7/8 junk tokens, capacity up to 20x lower at 100 exposures",
    "entigraph": "Yang et al. (2025), Synthetic continued pretraining: 455M synthetic tokens from 1.3M real tokens",
    "llama31_hours": "Llama 3.1 model card: 1.46M (8B), 7.0M (70B), 30.84M (405B) H100-80GB hours, about 15T tokens",
    "llama3_flops": "Llama 3 Herd of Models: 405B trained with 3.8e25 FLOPs on 15.6T tokens",
    "llama2_hours": "Llama 2 paper: 70B pretrained in 1,720,320 A100-80GB hours on 2.0T tokens",
    "h100_peak": "NVIDIA H100 SXM datasheet: 989 TFLOP/s dense BF16 (1,979 with sparsity)",
    "a100_peak": "NVIDIA A100 datasheet: 312 TFLOP/s dense BF16",
    "embedder": "Qwen3-Embedding-0.6B model card: 0.6B parameters, up to 1024 dimensions",
    "diskann": "Jayaram Subramanya et al. (2019): a billion points on one workstation with 64 GB RAM and an SSD",
}

TB: Final[float] = 1e12
CORPUS_BYTES: Final[float] = 100 * TB

SAFEDOCS_BYTES: Final[float] = 8 * TB
SAFEDOCS_DOCS: Final[int] = 7_932_654
SAFEDOCS_WORDS: Final[int] = 32_570_135_761
SAFEDOCS_EMPTY_SHARE: Final[float] = 0.081

LLAMA31_TOKENS: Final[float] = 15e12
LLAMA31_HOURS: Final[dict[str, float]] = {"8B": 1.46e6, "70B": 7.0e6, "405B": 30.84e6}
MODEL_PARAMS: Final[dict[str, float]] = {"8B": 8e9, "70B": 70e9, "405B": 405e9}
LLAMA3_405B_FLOPS: Final[float] = 3.8e25
LLAMA3_405B_TOKENS: Final[float] = 15.6e12
LLAMA2_70B_HOURS: Final[float] = 1_720_320
LLAMA2_TOKENS: Final[float] = 2.0e12
H100_PEAK: Final[float] = 989e12
A100_PEAK: Final[float] = 312e12

BITS_PER_PARAM_1000: Final[float] = 2.0
BITS_PER_PARAM_100_GPT2: Final[float] = 1.0
LLAMA_PENALTY_100: Final[float] = 1.3
JUNK_PENALTY_100: Final[float] = 20.0

ENTIGRAPH_SYNTHETIC: Final[float] = 455e6
ENTIGRAPH_SOURCE: Final[float] = 1.3e6

EMBEDDER_PARAMS: Final[float] = 0.6e9
EMBED_DIM: Final[int] = 1024

# --------------------------------------------------------------------------------------------
# Stated assumptions
# --------------------------------------------------------------------------------------------

ASSUMPTIONS: Final[dict[str, str]] = {
    "tokens_per_word": "assumption: 1.3 subword tokens per Tika word (English-like text)",
    "yield_low": "assumption: 1 token per KB, a scan-heavy archive (a scanned page of 300 KB to 1 MB holds "
    "about 650 tokens once OCR has read it)",
    "yield_high": "assumption: 20 tokens per KB, born-digital text with few images (about 650 tokens in 30 KB)",
    "tokens_per_page": "assumption: a page of text is about 650 tokens (500 words)",
    "fact_bits": "assumption: a fact is 20 bits, one value out of about a million (an amount, a date and a "
    "party, a part number)",
    "chunk_tokens": "assumption: chunks of 512 tokens",
    "bytes_per_token": "assumption: 4 bytes of UTF-8 text per token",
    "pq_bytes": "assumption: 32-byte product-quantisation codes in memory",
    "graph_degree": "assumption: 64 neighbours of 4 bytes per point in the on-disk graph",
    "query_context": "assumption: 10 chunks of 512 tokens put in front of each question",
    "questions_per_day": "assumption: 100,000 questions a day",
    "monthly_new": "assumption: 1 TB of new PDFs a month",
    "invoice": "illustration: an invoice-like page carries about 30 values (header fields and line items)",
    "small_corpus": "illustration: a stable 50 MB handbook asked 10,000 questions a day",
}

TOKENS_PER_WORD: Final[float] = 1.3
YIELD_LOW: Final[float] = 1.0
YIELD_HIGH: Final[float] = 20.0
TOKENS_PER_PAGE: Final[float] = 650.0
FACT_BITS: Final[float] = 20.0
CHUNK_TOKENS: Final[int] = 512
BYTES_PER_TOKEN: Final[float] = 4.0
PQ_BYTES: Final[int] = 32
GRAPH_DEGREE: Final[int] = 64
QUERY_CHUNKS: Final[int] = 10
QUESTIONS_PER_DAY: Final[float] = 1e5
MONTHLY_NEW_BYTES: Final[float] = 1 * TB
INVOICE_VALUES: Final[int] = 30
SMALL_CORPUS_BYTES: Final[float] = 50e6
SMALL_QUESTIONS_PER_DAY: Final[float] = 1e4

EXPOSURES: Final[tuple[int, ...]] = (1, 10, 100, 350, 1000)
CLUSTER_SIZES: Final[tuple[int, ...]] = (8, 1024)


# --------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------


def central_yield_tokens_per_kb() -> float:
    """Subword tokens per kilobyte of PDF, from the SafeDocs web sample."""
    return SAFEDOCS_WORDS * TOKENS_PER_WORD / (SAFEDOCS_BYTES / 1e3)


def corpus_tokens(tokens_per_kb: float, corpus_bytes: float = CORPUS_BYTES) -> float:
    """Tokens of text in a corpus of PDFs, given a yield in tokens per kilobyte."""
    if tokens_per_kb <= 0 or corpus_bytes <= 0:
        raise ValueError("yield and corpus size must be positive")
    return corpus_bytes / 1e3 * tokens_per_kb


def training_flops(params: float, tokens: float) -> float:
    """Dense transformer training compute, C = 6 N D (Kaplan et al. 2020)."""
    return 6.0 * params * tokens


def forward_flops(params: float, tokens: float) -> float:
    """One forward pass over the tokens, 2 N D."""
    return 2.0 * params * tokens


def effective_throughput(flops: float, gpu_hours: float) -> float:
    """FLOP per second per GPU implied by a reported training run."""
    return flops / (gpu_hours * 3600.0)


def cpt_hours(model: str, tokens: float, exposures: float) -> float:
    """H100-hours to train a Llama 3.1 sized model on ``tokens`` seen ``exposures`` times.

    Scales Meta's reported pretraining hours by the token count, so utilisation is whatever Meta
    achieved at that size. ``exposures`` multiplies the tokens trained on (repeats or rephrasings).
    """
    if model not in LLAMA31_HOURS:
        raise KeyError(model)
    if exposures <= 0:
        raise ValueError("exposures must be positive")
    return LLAMA31_HOURS[model] / LLAMA31_TOKENS * tokens * exposures


def capacity_bits(params: float, bits_per_param: float) -> float:
    """Knowledge the weights can hold, in bits."""
    return params * bits_per_param


def tokens_per_fact(params: float, bits_per_param: float, tokens: float, fact_bits: float = FACT_BITS) -> float:
    """Sparsest the corpus would have to be (tokens per distinct fact) for its facts to fit."""
    facts = capacity_bits(params, bits_per_param) / fact_bits
    return tokens / facts


def break_even_queries(tokens: float, exposures: float, context_tokens: float) -> float:
    """Questions after which reading retrieved text has cost as much compute as training it in.

    Training costs 6 N D m, reading costs 2 N k c per question, so N cancels: 3 D m / (k c).
    """
    if context_tokens <= 0:
        raise ValueError("context must be positive")
    return 3.0 * tokens * exposures / context_tokens


@dataclass(frozen=True)
class IndexSize:
    """Storage of a single-vector index over the corpus, in bytes."""

    chunks: float
    float32: float
    float16: float
    int8: float
    binary: float
    pq_codes: float
    graph: float
    text: float


def index_size(tokens: float) -> IndexSize:
    """Sizes of the vectors, codes, graph and text for chunks of ``CHUNK_TOKENS``."""
    chunks = tokens / CHUNK_TOKENS
    return IndexSize(
        chunks=chunks,
        float32=chunks * EMBED_DIM * 4,
        float16=chunks * EMBED_DIM * 2,
        int8=chunks * EMBED_DIM,
        binary=chunks * EMBED_DIM / 8,
        pq_codes=chunks * PQ_BYTES,
        graph=chunks * GRAPH_DEGREE * 4,
        text=tokens * BYTES_PER_TOKEN,
    )


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def fmt(x: float, digits: int = 3) -> str:
    """Three significant figures, with thousands separators for big round numbers."""
    if x == 0:
        return "0"
    if abs(x) >= 1e15 or abs(x) < 1e-3:
        return f"{x:.{digits - 1}e}"
    mag = math.floor(math.log10(abs(x)))
    decimals = digits - 1 - mag
    if decimals <= 0:
        return f"{round(x, decimals):,.0f}"
    return f"{x:,.{decimals}f}"


def main() -> None:
    out: dict[str, object] = {}

    print("Sizing knowledge injection for 100 TB of PDFs")
    print("=" * 72)
    print("\nPublished inputs")
    for key, text in SOURCES.items():
        print(f"  [{key}] {text}")
    print("\nAssumptions")
    for key, text in ASSUMPTIONS.items():
        print(f"  [{key}] {text}")

    # 1. Text yield ------------------------------------------------------------------------
    print("\n1. Text yield")
    words_per_kb = SAFEDOCS_WORDS / (SAFEDOCS_BYTES / 1e3)
    central = central_yield_tokens_per_kb()
    mean_pdf_mb = SAFEDOCS_BYTES / SAFEDOCS_DOCS / 1e6
    words_per_doc = SAFEDOCS_WORDS / SAFEDOCS_DOCS
    bytes_per_token = 1e3 / central
    print(f"  SafeDocs mean PDF size: {fmt(mean_pdf_mb)} MB, {fmt(words_per_doc)} Tika words per PDF")
    print(
        f"  SafeDocs yield: {fmt(words_per_kb)} words per KB, {fmt(central)} tokens per KB "
        f"(one token per {fmt(bytes_per_token)} bytes of PDF)"
    )
    print(f"  Share of SafeDocs PDFs with no text layer: {SAFEDOCS_EMPTY_SHARE:.1%}")
    yields = {"low": YIELD_LOW, "central": central, "high": YIELD_HIGH}
    tokens = {name: corpus_tokens(y) for name, y in yields.items()}
    for name, d in tokens.items():
        pages = d / TOKENS_PER_PAGE
        print(
            f"  {name:>7}: {fmt(yields[name])} tokens/KB -> D = {fmt(d)} tokens "
            f"({d / 1e12:.2f} T), about {fmt(pages)} pages; "
            f"{d / LLAMA3_405B_TOKENS:.1%} of Llama 3's 15.6T, {d / LLAMA2_TOKENS:.1%} of Llama 2's 2T"
        )
    text_share = tokens["central"] * BYTES_PER_TOKEN / CORPUS_BYTES
    print(f"  Central: plain text is {text_share:.1%} of the PDF bytes")
    out["yield_tokens_per_kb"] = yields
    out["tokens"] = tokens

    # 2. Capacity --------------------------------------------------------------------------
    print("\n2. Capacity of the weights (20-bit facts)")
    bpp_100_llama = BITS_PER_PARAM_100_GPT2 / LLAMA_PENALTY_100
    regimes = {
        "1000 exposures, 2 bits/param": BITS_PER_PARAM_1000,
        "100 exposures, GPT-2, 1 bit/param": BITS_PER_PARAM_100_GPT2,
        f"100 exposures, LLaMA, {bpp_100_llama:.2f} bits/param": bpp_100_llama,
        f"100 exposures, LLaMA, 7/8 junk, {bpp_100_llama / JUNK_PENALTY_100:.3f} bits/param": bpp_100_llama
        / JUNK_PENALTY_100,
    }
    capacity_table: dict[str, dict[str, dict[str, float]]] = {}
    for model, n in MODEL_PARAMS.items():
        capacity_table[model] = {}
        print(f"  {model}:")
        for label, bpp in regimes.items():
            bits = capacity_bits(n, bpp)
            facts = bits / FACT_BITS
            row = {"bits": bits, "facts": facts, "gigabytes": bits / 8 / 1e9}
            for name, d in tokens.items():
                row[f"tokens_per_fact_{name}"] = tokens_per_fact(n, bpp, d)
            capacity_table[model][label] = row
            tpf = row["tokens_per_fact_central"]
            print(
                f"    {label}: {fmt(bits)} bits = {fmt(bits / 8 / 1e9)} GB, {fmt(facts)} facts; central corpus "
                f"fits only below one fact per {fmt(tpf)} tokens ({fmt(tpf / TOKENS_PER_PAGE)} pages); "
                f"low {fmt(row['tokens_per_fact_low'])}, high {fmt(row['tokens_per_fact_high'])}"
            )
    out["capacity"] = capacity_table
    out["bits_per_param_100_llama"] = bpp_100_llama

    # 3. Exposures -------------------------------------------------------------------------
    print("\n3. Exposures")
    amplification = ENTIGRAPH_SYNTHETIC / ENTIGRAPH_SOURCE
    print(f"  EntiGraph amplification: {fmt(amplification)}x the source tokens")
    for name, d in tokens.items():
        print(
            f"  {name:>7}: training tokens at m = 100: {fmt(d * 100)} ({d * 100 / LLAMA3_405B_TOKENS:.1f}x "
            f"Llama 3's 15.6T); at m = 350: {fmt(d * amplification)}; at m = 1000: {fmt(d * 1000)}"
        )
    out["entigraph_amplification"] = amplification
    best_tp = effective_throughput(LLAMA3_405B_FLOPS, LLAMA31_HOURS["405B"])
    gen_tokens = tokens["central"] * amplification
    gen: dict[str, float] = {"tokens": gen_tokens}
    for model in ("8B", "70B"):
        f = forward_flops(MODEL_PARAMS[model], gen_tokens)
        gen[model] = f / best_tp / 3600
        print(
            f"  Writing {fmt(gen_tokens)} synthetic tokens with the local {model} model: {fmt(f)} FLOPs, at least "
            f"{fmt(gen[model])} H100-hours (at the 405B run's training throughput, optimistic for decoding)"
        )
    out["synthetic_generation_hours"] = gen

    # 4. Training compute ------------------------------------------------------------------
    print("\n4. Continued pretraining compute")
    llama2_tp = effective_throughput(training_flops(70e9, LLAMA2_TOKENS), LLAMA2_70B_HOURS)
    print(
        f"  Llama 2 70B check: 6ND = {fmt(training_flops(70e9, LLAMA2_TOKENS))} FLOPs, "
        f"{fmt(llama2_tp / 1e12)} TFLOP/s per A100 = {llama2_tp / A100_PEAK:.1%} of peak"
    )
    print(f"  Llama 3 405B check: 6ND = {fmt(training_flops(405e9, LLAMA3_405B_TOKENS))} FLOPs against 3.8e25 reported")
    throughputs: dict[str, float] = {}
    for model, n in MODEL_PARAMS.items():
        flops = training_flops(n, LLAMA3_405B_TOKENS if model == "405B" else LLAMA31_TOKENS)
        if model == "405B":
            flops = LLAMA3_405B_FLOPS
        tp = effective_throughput(flops, LLAMA31_HOURS[model])
        throughputs[model] = tp
        print(
            f"  Llama 3.1 {model}: {fmt(LLAMA31_HOURS[model])} H100-hours -> {fmt(tp / 1e12)} TFLOP/s per GPU "
            f"= {tp / H100_PEAK:.1%} of dense peak"
        )
    out["throughput"] = throughputs
    cpt: dict[str, dict[str, dict[int, float]]] = {}
    for model in ("8B", "70B"):
        cpt[model] = {}
        for name, d in tokens.items():
            cpt[model][name] = {m: cpt_hours(model, d, m) for m in EXPOSURES}
        c = cpt[model]["central"]
        print(f"  {model} on the central corpus: " + ", ".join(f"m={m}: {fmt(h)} h" for m, h in c.items()))
        print(
            f"      low/high at m=100: {fmt(cpt[model]['low'][100])} / {fmt(cpt[model]['high'][100])} h; "
            f"m=1000 central is {c[1000] / LLAMA31_HOURS['405B']:.1f}x Llama 3.1 405B's 30.84M h; "
            f"m=100 central is {c[100] / LLAMA31_HOURS['405B']:.2f}x"
        )
    for gpus in CLUSTER_SIZES:
        parts = []
        for model in ("8B", "70B"):
            days = cpt[model]["central"][100] / gpus / 24
            parts.append(f"{model} m=100: {fmt(days)} days ({fmt(days / 365.25)} years)")
        print(f"  On {gpus:,} H100s: " + "; ".join(parts))
    lora_share = 4.0 / 6.0
    print(f"  LoRA: forward plus activation gradients is about 4ND, {lora_share:.0%} of 6ND")
    out["cpt_hours"] = cpt
    out["lora_compute_share"] = lora_share

    # 5. Index -----------------------------------------------------------------------------
    print("\n5. Building the index")
    embed: dict[str, dict[str, float]] = {}
    tp_lo, tp_hi = throughputs["8B"], throughputs["405B"]
    for name, d in tokens.items():
        f = forward_flops(EMBEDDER_PARAMS, d)
        h_hi = f / tp_lo / 3600
        h_lo = f / tp_hi / 3600
        embed[name] = {"flops": f, "hours_low": h_lo, "hours_high": h_hi}
        print(
            f"  {name:>7}: embedding {fmt(d)} tokens with a 0.6B encoder = {fmt(f)} FLOPs = "
            f"{fmt(h_lo)} to {fmt(h_hi)} H100-hours"
        )
    e = embed["central"]
    for gpus in CLUSTER_SIZES:
        print(
            f"  Central embedding pass on {gpus:,} H100s: {fmt(e['hours_low'] / gpus)} to "
            f"{fmt(e['hours_high'] / gpus)} hours"
        )
    for model in ("8B", "70B"):
        for m in (1, 100):
            r_lo = cpt[model]["central"][m] / e["hours_high"]
            r_hi = cpt[model]["central"][m] / e["hours_low"]
            print(f"  {model} CPT at m={m} costs {fmt(r_lo)} to {fmt(r_hi)} times the embedding pass")
    out["embed"] = embed
    sizes = {name: asdict(index_size(d)) for name, d in tokens.items()}
    for name, s in sizes.items():
        print(
            f"  {name:>7}: {fmt(s['chunks'])} chunks; float32 {fmt(s['float32'] / TB)} TB, float16 "
            f"{fmt(s['float16'] / TB)} TB, int8 {fmt(s['int8'] / TB)} TB, binary {fmt(s['binary'] / 1e9)} GB, "
            f"PQ codes {fmt(s['pq_codes'] / 1e9)} GB, graph {fmt(s['graph'] / 1e9)} GB, text "
            f"{fmt(s['text'] / TB)} TB"
        )
    sc = sizes["central"]
    print(
        f"  Central float32 vectors plus graph plus text: {fmt((sc['float32'] + sc['graph'] + sc['text']) / TB)} TB "
        f"= {(sc['float32'] + sc['graph'] + sc['text']) / CORPUS_BYTES:.1%} of the PDFs"
    )
    out["index"] = sizes

    # 6. Query-time cost -------------------------------------------------------------------
    print("\n6. Reading at question time")
    context = QUERY_CHUNKS * CHUNK_TOKENS
    for model in ("8B", "70B"):
        n = MODEL_PARAMS[model]
        f = forward_flops(n, context)
        secs = f / throughputs["405B"]
        print(
            f"  {model}: {context} context tokens = {fmt(f)} FLOPs, about {fmt(secs)} s of one H100 at "
            f"{fmt(throughputs['405B'] / 1e12)} TFLOP/s"
        )
    be: dict[str, dict[int, float]] = {}
    for name, d in tokens.items():
        be[name] = {m: break_even_queries(d, m, context) for m in EXPOSURES}
    for m in EXPOSURES:
        q = be["central"][m]
        years = q / QUESTIONS_PER_DAY / 365.25
        print(
            f"  m={m}: break-even after {fmt(q)} questions (low {fmt(be['low'][m])}, high {fmt(be['high'][m])}); "
            f"{fmt(years)} years at 100,000 a day"
        )
    for ctx in (2 * CHUNK_TOKENS, 4 * context):
        print(f"  context {ctx}: m=100 break-even {fmt(break_even_queries(tokens['central'], 100, ctx))}")
    out["context_tokens"] = context
    out["break_even"] = be

    # 7. Updates ---------------------------------------------------------------------------
    print("\n7. A month of new documents (1 TB of PDFs, central yield)")
    d_month = corpus_tokens(central, MONTHLY_NEW_BYTES)
    upd: dict[str, float] = {"tokens": d_month}
    for model in ("8B", "70B"):
        for m in (1, 100):
            h = cpt_hours(model, d_month, m)
            upd[f"{model}_m{m}"] = h
            print(f"  {model} at m={m}: {fmt(h)} H100-hours")
    f = forward_flops(EMBEDDER_PARAMS, d_month)
    upd["embed_low"] = f / throughputs["405B"] / 3600
    upd["embed_high"] = f / throughputs["8B"] / 3600
    print(f"  {fmt(d_month)} tokens; embedding them: {fmt(upd['embed_low'])} to {fmt(upd['embed_high'])} H100-hours")
    out["monthly_update"] = upd

    # 8. Dense pages and small corpora ----------------------------------------------------
    print("\n8. Where the balance turns")
    per_page: dict[str, float] = {}
    for model in ("8B", "70B", "405B"):
        for label, bpp in (("2bits", BITS_PER_PARAM_1000), ("100exp", bpp_100_llama)):
            v = TOKENS_PER_PAGE / tokens_per_fact(MODEL_PARAMS[model], bpp, tokens["central"])
            per_page[f"{model}_{label}"] = v
        print(
            f"  {model}: {fmt(per_page[model + '_2bits'])} facts per page at 2 bits/param, "
            f"{fmt(per_page[model + '_100exp'])} at 100 exposures (central corpus)"
        )
    print(f"  Invoice-like page ({INVOICE_VALUES} values of 20 bits): {INVOICE_VALUES * FACT_BITS:.0f} bits per page")
    small_d = corpus_tokens(central, SMALL_CORPUS_BYTES)
    small: dict[str, float] = {"tokens": small_d}
    small["train_8B_m350"] = cpt_hours("8B", small_d, amplification)
    small["write_8B_m350"] = forward_flops(MODEL_PARAMS["8B"], small_d * amplification) / best_tp / 3600
    small["break_even_m350"] = break_even_queries(small_d, amplification, context)
    small["break_even_days"] = small["break_even_m350"] / SMALL_QUESTIONS_PER_DAY
    small["embed_seconds"] = forward_flops(EMBEDDER_PARAMS, small_d) / throughputs["405B"]
    print(
        f"  A {SMALL_CORPUS_BYTES / 1e6:.0f} MB handbook: {fmt(small_d)} tokens; 350x amplification with the 8B "
        f"model: {fmt(small['write_8B_m350'])} H100-hours to write, {fmt(small['train_8B_m350'])} to train; "
        f"break-even after {fmt(small['break_even_m350'])} questions = {fmt(small['break_even_days'])} days at "
        f"{SMALL_QUESTIONS_PER_DAY:,.0f} a day; embedding it: {fmt(small['embed_seconds'])} s of one H100"
    )
    out["facts_per_page"] = per_page
    out["small_corpus"] = small

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("\nWrote results/summary.json")


if __name__ == "__main__":
    main()
