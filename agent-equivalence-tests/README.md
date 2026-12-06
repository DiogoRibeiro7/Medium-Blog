# Equivalence testing for AI agent comparisons: thirty agent designs and their simplest baselines, reanalysed

Companion code for a Medium article that reanalyses the thirty agent-versus-baseline comparisons of Fareed Khan's *30 AI Agents Every AI Engineer Must Build* (Level Up Coding, December 2026) from the per-item results its repository stores. Nothing is re-run and no model is called.

Thesis: **a level result on ten items is not a tie.** The scoreboard of ten "ahead", thirteen "same result", six trade-offs and one "behind" is a vote count of comparisons that mostly cannot tell designs apart. A tie has to be shown with an equivalence test against a margin set in advance, the independent unit is often a contract, a conversation or a page rather than an item, and zero failures in ten trials rule out very little.

## What it finds

All numbers are from `output.txt`.

- **Item-level outcomes.** One paired binary outcome per item for 28 chapters, coded from each chapter's main measure. Every total matches the repository's printed totals. Chapter 28's classifier is refitted (TF-IDF and logistic regression, C = 4) and reproduces the stored confusion matrix exactly. Chapter 30 is carried as reported (not item-level).
- **Readings at a ±10-point margin** (exact test at 0.05 for better or worse, 90% interval inside the band for equivalence) over the 27 measured chapters: 2 agent better on success rate (chapters 1 and 10), 1 better on tokens (chapter 7), 3 equivalent (chapters 3, 14, 15), 21 inconclusive.
- **"Same result".** 1 of 13 is shown equivalent (chapter 3: 500 decisions in 25 contracts, 90% interval ±3.2 points). Ten of ten under both designs (chapter 16) still has a 90% interval of ±13.7 points. Median half-width of the 95% intervals: 16.3 points.
- **"Ahead".** Chapter 9 is 5 to 0 on discordant trips, exact p = 0.0625 (mid-p 0.031). After Holm over 27 tests only chapter 7's token saving remains (geometric-mean ratio 3.59, 95% bootstrap interval 2.39 to 5.33, Wilcoxon p = 5.2e-6). The "answers tied" parts of chapters 7 and 8 are not shown within 10 points.
- **Clusters.** With k clusters that differ, a cluster sign-flip test cannot return p below 2 / 2^k. Chapter 21 (34 points, 5 conversations, 4 differ) has p = 0.125 at best and observed. Chapter 11's 15 records are 3 page versions and 18 model selector repairs, all accepted (lower 95% bound 84.7% per selector).
- **The three-item rule.** With 20% of items discordant, it calls a design ahead with no real difference 3.6% of the time at 10 items and 15.1% at 30. The exact McNemar test detects a true 10-point gain 0.1% of the time at 10 items and 9.9% at 30.
- **Vote counting.** Re-simulating the 19 independent-item chapters, "same result" is the majority in 98.9% of runs even when every design fixes 60% of the simple design's failures. The observed 5 "ahead" readings occur in 0.64% of runs with no net effect, so the collection does carry a signal.
- **Zero events.** Ten clean trials bound a failure rate below 25.9%. 59 are needed for 5%, 299 for 1%.
- **Sizes.** Equivalence within ±10 points with 80% power: 93, 172 and 255 items at 10%, 20% and 30% discordance. Detecting a 10-point gain: 78, 168, 249.

## Data

- **Source.** [FareedKhan-dev/thirty-agents](https://github.com/FareedKhan-dev/thirty-agents) at commit `8e681bacb117101d347eee69de1596be0e5c2b76`, MIT licensed. The analysis reads 34 files: `runs/results/chNN.json` for 28 chapters, `runs/ch05/summary.json`, and five sample files with gold labels or training rows (`data/samples/ch04/pairs.json`, `ch14/human_check.json`, `ch15/suite_check.json`, `ch28/sample.json`, `ch28/train.json`).
- **Fetching.** `fetch_data.py` downloads each file from raw.githubusercontent.com at the pinned commit into `data/` (not committed, about 12.6 MB) and checks its SHA-256 and size against `digests.txt`.
- **Licences of the samples.** Each chapter's sample keeps its own licence, listed in the source repository's manifests and `THIRD_PARTY_NOTICES.md`. The two files that carry upstream text are chapter 4's HelpSteer3 pairs and chapter 28's Aegis 2.0 prompts (CC BY 4.0, NVIDIA). Nothing from them is redistributed here.
- **Registry.** The data registry records the source as the external reference `thirty-agents-stored-results` in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data).

## Reproduce

```
python -m pip install -r requirements.txt
python fetch_data.py                        # 34 files at the pinned commit, checked against digests.txt
python -m unittest discover -s tests -v     # the methods on cases with a known answer
python analyse.py > output.txt              # every number in the article; about forty seconds
python figures.py                           # publication_figures/fig1 to fig5
```

Python 3.13. `analyse.py` also writes `results/summary.json`, which `figures.py` reads. All randomness (bootstrap and simulation) comes from one seeded generator, so a rerun with the pinned versions reproduces `output.txt`, and the workflow checks that it does. `analyse.py <path>` also runs against a full clone of the source repository.

## Files

- `extract.py`: one paired outcome per item for each chapter, with the coding of each main measure in its docstring.
- `analyse.py`: exact and mid-p McNemar tests, Agresti–Min intervals, cluster-robust intervals and cluster sign-flip permutation tests, TOST readings, Holm adjustment, token ratios, zero-event bounds, power and sample size, the three-item rule's operating characteristic, the vote-count simulation and a random-effects pool.
- `figures.py`: Figure 1 forest plot (`fig1_forest`), Figure 2 smallest attainable cluster p (`fig2_clusters`), Figure 3 rule of thumb against the exact test (`fig3_rule_of_thumb`), Figure 4 simulated scoreboards (`fig4_vote_count`), Figure 5 sample sizes and zero-event bounds (`fig5_sizes`).
- `tests/test_methods.py`: the tests against known values (Agresti's own R formula, binomial tests, Clopper–Pearson bounds, simulation).

## Codings and assumptions

- Chapter 2 counts a wrong record against a design only if it reached the books. Chapter 4 counts a pair sent to a person as not wrong. Chapter 20 uses the note (no unsupported or contradicted sentence), because sentences are not paired across notes; on sentence counts (6 of 297 against 5 of 261) the cluster permutation gives p = 1.0.
- Chapter 25's matches are recomputed from the predicted and gold codes with the chapter's rule, and must equal the stored per-note totals.
- Chapters 8, 27 and 30 rest on properties of the design and are kept apart from the 27 measured chapters. Chapter 7's verdict is read on tokens, with its answer rate reported as an accuracy check.
- Clustered chapters use cluster-robust intervals with t on K − 1 degrees of freedom and are declared equivalent only with 10 or more clusters. Better or worse is decided by the cluster sign-flip permutation test.
- The ±10-point margin is an illustration, not a recommendation. Every item in the source ran once per design, and several outcomes were scored by a model judge, so the intervals here are, if anything, too narrow.
