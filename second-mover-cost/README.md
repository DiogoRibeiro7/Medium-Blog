# The second model at a capability level: Kaplan-Meier on frontier records and AI prices

Reproduction code for the article *Kaplan-Meier Analysis of Frontier AI Records: Measuring the Second-Mover Discount Behind Gemini 4 Neon*.

Google's Gemini 4 Neon reached the top three of the Artificial Analysis Intelligence Index in November 2026 at a lower cost per task than Gemini 4 Carbon, released three weeks earlier. The author's intuition is that the second model to reach a capability level is far cheaper than the first. This folder measures that on public data. It treats every frontier record on a benchmark as a pioneer event, follows each record until a model from another lab matches it, until the same score costs half and a tenth of the record price, and censors the records still waiting when the panel ends, so Kaplan-Meier estimates the time to each event. It then sets Google's own 2025-2026 follower models (Gemini 3 Flash, 3.5 Flash, 4 Neon) against the trend, and puts the training-side arithmetic and Alphabet's capital spending beside it.

## Run

```
pip install -r requirements.txt
python fetch.py                  # downloads and checks the four pinned inputs into data/
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # about four minutes (two model bootstraps of 500 replicates)
python figures.py                # publication_figures/fig1 ... fig6
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/second-mover-cost.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 and point to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `epoch-llm-benchmark-efficiency.json`: Epoch AI's price and benchmark panel behind the data insight *LLM inference prices have fallen rapidly but unequally across tasks* (March 2025), read from [epoch-research/llm-benchmark-efficiency](https://github.com/epoch-research/llm-benchmark-efficiency) at commit `34b9233` (external record `epoch-llm-benchmark-efficiency`). 73 rows (model, price, date) for 66 models from 10 developers, November 2021 to February 2025, with scores on MMLU, GPQA Diamond, MATH-500 and MATH level 5. Prices are blended US dollars per million tokens, mostly from Artificial Analysis.
- `frontier-model-price-anchors-2026-12-08.json`: two tables compiled by hand on 8 December 2026, stored in the registry as `datasets/frontier-model-price-anchors-2026-12-08`. Artificial Analysis scores, costs per index task and token prices of Gemini 3 Pro, 3 Flash, 3.5 Flash, 4 Argon, 4 Carbon, 4 Neon and GPT-6 Astra; and scalar anchors (Alphabet's capital expenditure and guidance, the DeepSeek-V3 training run, Epoch AI's trend rates, coding-agent costs), each with its source.

## Scripts

- `panel.py`: reads the inputs; maps each model to its developer, flags open-weight models (priced by third-party hosts) and the 20 rows dated when a price was observed rather than at release.
- `methods.py`: frontier records, first-follower times with right censoring, the Kaplan-Meier estimator with Greenwood standard errors, the cheapest-price staircase and its log-linear decline, the follower price ratio after a given lag, a bootstrap that resamples models with all their rows, and the trend and compute arithmetic.
- `analysis.py`: prints `output.txt` in ten sections and writes `results/results.json` for the figures.
- `figures.py`: draws the six figures in `publication_figures/`.
- `tests/test_methods.py`: unit tests on constructed data (records, followers and censoring on a toy panel, Kaplan-Meier against hand-worked cases with and without censoring, Greenwood variance, a known decline rate, the trend and compute arithmetic).

## Choices that matter

- **Records.** A record on a benchmark is a date on which the best available score rose. Its price is the cheapest price, on that date, of a model reaching it. 25 records on four benchmarks; OpenAI set 23 of them and Anthropic 2.
- **Follower events.** For each record: the first model of another organization reaching the record score (rival parity); the first model of any organization reaching it at half or a tenth of the record price; and the half-price event split by the pioneer's own organization and the others. A follower must score at least the record score; a tolerance of three points is the robustness check, because a benchmark of a few hundred questions has a standard error of that order.
- **Censoring.** Follow-up ends on 5 February 2025, the last date in the panel. A record whose follower has not arrived is censored there, which is what Kaplan-Meier is for: dropping those records, or counting them as events at the end, would bias the median down.
- **Dates.** Epoch's notebook treats every date as a date of availability. In 20 rows of the second file the date is when a price was observed, later than the release, so those followers can only look late. The robustness check drops them, which can only make followers look later: the two runs bracket the effect.
- **Prices are prices.** List prices are set by the seller and, for open-weight models, by competing hosts. A fall in price is not a fall in cost. The analysis says what the second model charges, not what it costs to make.
- **Dependence.** The same models appear across the four benchmarks, so the 25 records are not independent. The intervals on the medians come from a bootstrap over models (500 replicates, each model drawn with all its rows), not from treating the records as independent.
- **Fixed thresholds.** The annual decline at a threshold is the least-squares slope of the log price of the successive new lows among models at or above it (Epoch's approach). Thresholds with fewer than five new lows are not fitted, and the bootstrap interval is shown only when at least half the replicates can be fitted.
- **Google's pairs.** Costs per Artificial Analysis index task, at standard prices, on the index of one date: Carbon (high) against Neon (xhigh) on 18 November 2026; Gemini 3 Pro Preview against 3 Flash Preview from the 17 December 2025 article ("2x cheaper"); 3 Flash against 3.5 Flash from the 19 May 2026 article ("over 5x more costly", taken as 5, a lower bound). Scores from different index dates are never compared.
- **Compute arithmetic.** Stylized, with Epoch's central trend rates: frontier training compute 5x a year, pre-training compute efficiency 3x a year. It ignores hardware price-performance, post-training and reinforcement learning compute, which the trend rates do not cover.

Contact: dfr@esmad.ipp.pt
