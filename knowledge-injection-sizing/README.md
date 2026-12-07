# Retrieval-augmented generation vs continued pretraining: sizing knowledge capacity and compute for 100 TB of PDFs

Companion code for a Medium article that answers an AI-engineering interview question with arithmetic: a company holds 100 TB of PDFs and wants that knowledge "embedded" into an existing, locally deployed language model, with no external API. Should the documents go into the weights (continued pretraining or fine-tuning) or into a retrieval index?

Thesis: **the weights are for skills, the index is for facts.** For the models a company runs locally, the corpus's facts do not fit in the weights or only just fit, the ones that fit must be seen about a hundred times to be learned, and that costs a large fraction of a frontier pretraining run. Embedding the corpus costs about a thousand GPU-hours.

Nothing is downloaded and no model is run. Every input is a published figure, cited in `sizing.py`, or a labelled assumption. The main uncertainty, the share of PDF bytes that becomes text, is carried through at three values.

## What it finds

All numbers are from `output.txt`.

- **Text yield.** The SafeDocs web-PDF corpus (about 8 TB, 7,932,654 PDFs, 32.6 billion Tika words, 8.1% without a text layer) gives 5.29 tokens per KB at 1.3 tokens per word. 100 TB is 0.53 trillion tokens (low 0.10T at 1 token per KB, high 2.0T at 20), 3.4% of Llama 3's 15.6T and 26.5% of Llama 2's 2T.
- **Capacity** (Allen-Zhu and Li, 2 bits per parameter at 1,000 exposures, about 0.77 for LLaMA-type models at 100, 20-bit facts). An 8B model fits the central corpus only below one fact per 662 tokens (about one per page) at 1,000 exposures, and one per 1,720 at 100. A 70B model: one per 76 and one per 197 tokens.
- **Exposures.** Synthetic continued pretraining amplified its source 350 times. For the central corpus that is 185 trillion tokens, which a local 8B model would need at least 2.4 million H100-hours just to write.
- **Training compute**, scaled from the Llama 3.1 model card (1.46M, 7.0M and 30.84M H100-hours for 8B, 70B and 405B on about 15T tokens). Central corpus, 8B: 51,500 H100-hours for one pass, 5.15M for 100 exposures, 51.5M for 1,000. 70B: 247,000, 24.7M and 247M. The 70B model at 100 exposures costs 80% of Llama 3.1 405B's whole pretraining, at 1,000 eight times as much.
- **Index.** Embedding with a 0.6B encoder: 515 to 1,290 H100-hours. 1.03 billion chunks of 512 tokens: 4.23 TB of float32 vectors, 33 GB of 32-byte product-quantisation codes, 265 GB of graph, 2.12 TB of text.
- **Break-even.** Reading *k c* retrieved tokens per question costs as much compute as training after Q = 3 D m / (k c) questions, whatever the model size. At 5,120 tokens per question: 310 million questions for one exposure (8.5 years at 100,000 a day), 31 billion for 100 (849 years).
- **Updates.** 1 TB of new PDFs a month: 5 to 13 H100-hours to embed, 51,500 to train into an 8B model at 100 exposures.
- **When training pays.** A stable 50 MB handbook (265,000 tokens) takes about 9 H100-hours to train in at 350 times amplification and breaks even after 54,300 questions, five and a half days at 10,000 a day.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the arithmetic on cases worked by hand
python sizing.py > output.txt               # every number in the article; under a second
python figures.py                           # publication_figures/fig1 to fig3
```

Python 3.13. `sizing.py` also writes `results/summary.json`, which `figures.py` reads. The workflow checks that a rerun reproduces `output.txt` exactly.

## Files

- `sizing.py`: published inputs (`SOURCES`), labelled assumptions (`ASSUMPTIONS`), text yield, capacity, exposures, training and embedding compute, index sizes, the break-even, monthly updates and the small-corpus case.
- `figures.py`: Figure 1 training hours against exposures next to one embedding pass (`fig1_compute_vs_exposures`), Figure 2 facts per page the weights can hold by model size (`fig2_capacity`), Figure 3 the break-even in questions (`fig3_break_even`).
- `tests/test_sizing.py`: the yield, 6ND against Llama 3's reported FLOPs, Llama 2's implied utilisation, the scaling of reported hours, capacity, index sizes, and the cancellation of model size in the break-even.

## Sources of the inputs

- SafeDocs corpus: PDF Association (2023) and Digital Corpora, CC-MAIN-2021-31-PDF-UNTRUNCATED. Counts: Foppiano (2026), arXiv:2608.16390.
- Capacity: Allen-Zhu and Li, *Physics of Language Models: Part 3.3*, ICLR 2025, arXiv:2404.05405.
- Amplification: Yang et al., *Synthetic continued pretraining*, ICLR 2025, arXiv:2409.07431.
- Training cost: Llama 3.1 model card, *The Llama 3 Herd of Models* (arXiv:2407.21783), *Llama 2* (arXiv:2307.09288), Kaplan et al. (arXiv:2001.08361).
- Hardware: NVIDIA H100 and A100 datasheets (dense BF16 peaks of 989 and 312 TFLOP/s).
- Encoder: Qwen3-Embedding-0.6B model card. Index at a billion points: Jayaram Subramanya et al., DiskANN, NeurIPS 2019.

## Assumptions

1.3 subword tokens per word. Low and high yields of 1 and 20 tokens per KB. 650 tokens per page. A fact is 20 bits. Chunks of 512 tokens, 1,024-dimensional vectors, 32-byte codes, 64 graph neighbours. 4 bytes of text per token. 10 chunks per question. 100,000 questions a day. 1 TB of new PDFs a month. Illustrations: a 30-value invoice page, a 50 MB handbook asked 10,000 questions a day. Throughputs are those implied by Meta's reported runs, so the hours include whatever overheads those runs carried.
