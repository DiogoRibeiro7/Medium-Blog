# Anomaly detection through lifted Gaussian geometry

Public research companion for Part 9 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The Gaussian lift distance is inspired by Raffo, Santoro and Panaretos, [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1 (2026). This independent benchmark uses a regularised lifted discrepancy as an anomaly score; it does not fit a generative flow or measure a lifting ratio. No external data or credentials are required.

A real-data validation on labelled faults in the SKAB pump recordings, with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research question and scope

Does the Bures covariance term improve anomaly detection beyond the squared distance between the same finite kernel means? Compare against robust Mahalanobis distance, Isolation Forest, novelty-mode LOF, one-class SVM and a regularised Gaussian block contrast. The observation unit is an independent block, not a single point or a continuously monitored stream. The covariance of a singleton empirical lift would be zero before regularisation; adding a fixed ridge would make its covariance term against a fixed reference constant across queries. We use 16-observation blocks so that covariance differences can carry information. Pointwise scores are aggregated within the same blocks. All calibration is on complete blocks; no claim about indefinite sequential monitoring is made.

## Synthetic data and alternatives

Each block has 16 observations of a scalar observable context `c` and two responses. Contexts are iid standard normal. Under the null, `y = m(c) + s(c) epsilon`, with independent centred bivariate normal residual innovations, unit variances and correlation 0.55.

- **Linear:** `m(c)=(1.1c,-0.8c)`, `s(c)=0.55`.
- **Nonlinear:** `m(c)=(1.4 sin(1.5c), tanh(1.4c))`, `s(c)=0.30+0.25 tanh(|c|)`.

Four independent alternative block mechanisms (each evaluated separately):

- **Spike:** randomly select one observation and add `+/-5s(c)` to response one, equiprobable signs. Context and response two remain unchanged.
- **Context:** reverse both conditional mean functions throughout the block; preserve context distribution, noise scale and residual law. Since both means are odd and the scale is even, symmetry of the context gives the same unconditional response-vector law as the null; the observed context-response relationship changes.
- **Cross:** change the contemporaneous residual correlation from +0.55 to -0.55 for the entire block. The one-coordinate conditional and unconditional marginals are unchanged, but conditional joint dependence differs.
- **Serial:** initialise residuals with the same bivariate normal law and evolve them with coefficient 0.8 and innovation multiplier 0.6. This preserves the one-time bivariate residual law and hence the one-time context-response law, but changes serial dependence. No change in the context law is introduced.

Five independent seed replications (11,23,37,51,79) for each process, separate random substreams for training, calibration, held-out normal and each alternative. Per replication: 180 clean normal training blocks, 400 independent clean calibration blocks, 600 independent normal test blocks and 300 independent blocks per alternative. In total 23,800 independent simulated blocks (including training and calibration), 6,000 held-out normal and 12,000 alternative blocks. The same test blocks are scored by all methods; the normal test sample is shared across the four alternatives. Results across alternatives are not independent. There is no anomaly-label tuning. All scores use the same six-dimensional current/previous context-response lag pairs (15 within-block pairs); lag pairs overlap and are not independent within a block. Standardisation is learned on the 2,700 pooled normal training lag pairs. No lag pair crosses a block boundary.

## Scores and normal-only fitting

- **Lifted BW / Nyström MMD:** fixed normal-training RBF bandwidth (median pairwise distance of 512 sampled pooled rows), 32 training landmarks, Gram stabiliser 1e-9, covariance ridge 0.005. Map each lag vector to the finite feature vector using the inverse square root of the regularised landmark Gram matrix. Estimate the pooled reference feature mean and population-normalised covariance, and the corresponding mean/covariance of each block. The matched MMD statistic is the squared feature-mean difference; Lifted BW adds `tr(S)+tr(T)-2tr[(S^(1/2) T S^(1/2))^(1/2)]`, for the regularised reference and block feature covariances. Symmetric eigendecompositions and clipping of tiny negative roundoff produce the nonnegative covariance distance. The two statistics share exactly the same features. This is a finite-feature ablation, not a claim about full characteristic-kernel MMD or the generative transport algorithm.
- **Gaussian contrast:** regularised original-coordinate Gaussian log-determinant contrast between pooled normal training rows and a block, including the between-group mean contribution to the pooled covariance; covariance ridge 0.05. This is likelihood-inspired, not an iid likelihood-ratio test with a chi-square reference. The overlapping pairs violate the usual independent-row assumption; calibration uses independent blocks.
- **Robust MD:** squared Mahalanobis distance using minimum covariance determinant on 1,000 sampled normal training rows, support fraction 0.75.
- **Isolation forest:** 100 trees, max_samples=256, single-threaded fit.
- **LOF:** 30 neighbours, novelty mode, single-threaded fit, score_samples on unseen rows.
- **One-class SVM:** RBF kernel, nu=0.05 and gamma='scale'. The nu parameter is not the final block false-positive rate.

For each of the four pointwise models, form both the maximum and arithmetic mean of the 15 pointwise scores (sign reversed for scikit-learn normality scores). These are separate pre-specified detectors, not a post-hoc choice of the better aggregation. Together with the three distributional scores this gives 11 detectors. All thresholds are independent of test or anomaly data. Hyperparameters are fixed exploratory choices, not independently optimised or matched-compute comparisons. No explicit context-residual baseline, exact full MMD or alternative-specific likelihood ratio is included; the observable context is instead part of every lag-vector representation.

## Block calibration and evaluation

For each detector, process and seed, sort the 400 independent normal calibration scores and take rank `ceil((400+1)*0.95)=381` as the threshold. An alarm is a strict exceedance. Conditional on the independent fitted detector, the calibration scores and a future normal block score are exchangeable under the known simulator. With continuous scores the marginal probability of an alarm over calibration and the new block is 20/401 (about 4.99%); ties with strict exceedance can only make it conservative. This does not guarantee 5% conditional on a realised threshold, or control the probability of at least one alarm across multiple detectors or repeated blocks. Held-out rates need not be exactly equal. The assumption of clean, independent and representative normal blocks is essential.

For each alternative and seed report held-out FPR and recall (TPR), exact operating counts, conditional Wilson intervals for the two proportions, ROC AUC, and average precision reweighted to a specified anomaly prevalence of 5%. The evaluation sample has 300 abnormal and 600 normal blocks, so raw average precision would correspond to 33.3% prevalence; the reweighting assigns total mass 0.05 to the alternatives and 0.95 to normal blocks. This is average precision (step-weighted precision-recall), not trapezoidal area. Each alternative represents a separate hypothetical population with the stated prevalence, not a measured mixture of anomaly types. Recall and ROC AUC do not require this prevalence assumption. At the calibrated threshold also report plug-in precision `0.05 TPR/(0.05 TPR+0.95 FPR)` (undefined if there are no alarms), and illustrative expected cost `0.95 FPR + 10*0.05*(1-TPR)`, with false negative cost 10 and false positive cost 1. These weights are explicit experimental choices, not estimates of application costs. No threshold is optimised for this cost.

The 440 CSV rows cover 2 processes x 5 seeds x 4 alternatives x 11 detectors. FPR and thresholds repeat across alternatives because the same normal calibration/test samples are used. Wilson intervals condition on fitted model and threshold and do not capture training/calibration uncertainty; they are not pairwise superiority tests. Summaries are means across five independently fitted replications. No inferential or universal superiority claim is made.

## Findings and limitations

The held-out per-seed FPRs range from 2.0% to 7.83%; the mean FPR for Lifted BW is about 5.3% in both processes. Under the context reversal, the Bures term improves recall over matched Nyström MMD from 10.5% to 100% in the linear case and from 13.7% to 100% in the nonlinear case (each improves in all five seeds). The covariance term clearly adds value for this strong specified relationship change. Several classical detectors also obtain 100% context recall, and the Gaussian contrast and LOF have stronger average precision. The context alternative is a block-wide reversal of both means, not an isolated contextual outlier or an arbitrary weak context change.

The results are much less favourable for other mechanisms. Lifted BW recall on spikes is 6.9%/6.7% (linear/nonlinear), close to the nominal false-alarm budget. Robust MD max reaches 99.0% in the linear case, LOF max 62.9% in the nonlinear case. For cross-channel correlation reversal, Lifted BW recalls 5.4%/6.3%, compared with 79.5% for Gaussian contrast on linear blocks and 36.2% for LOF mean on nonlinear blocks. For serial dependence, BW recalls 19.7%/15.3%; Gaussian contrast reaches 67.9%/31.2%. BW does not consistently improve the mean-only score for the serial alternative, and average precision does not improve there. These are descriptive comparisons at a common nominal budget, not identical observed FPRs or significance tests. The negative findings matter: a covariance distance in a finite nonlinear feature representation is not automatically a sensitive test of every covariance/dependence change in the original coordinates. The benchmark does not isolate a causal explanation for its poor power (e.g. block length, bandwidth, rank, ridge or alternative strength).

The synthetic benchmark covers two fixed mechanisms, a clean iid block model, one block size, one lag, fixed hyperparameters and four specified alternatives. It is not a real-data detector, point-localisation study, contaminated-training benchmark, drift or sequential false-alarm analysis, runtime comparison or exhaustive anomaly taxonomy. Real labelled data, varying severity/block length, alternative representations, robust calibration under contamination/dependence, and explicit conditional residual baselines remain follow-up work. External data acquisition is not applicable to this synthetic phase; future real-data research must follow canonical source reuse rules.

## Reproduction

Python 3.13 (local run 3.13.5), pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On Windows PowerShell set `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'`, and `$env:MKL_NUM_THREADS = '1'`. Eight tests check lag alignment, simulator invariants, PSD roots/Bures identity, matched scores, threshold rank/strict exceedance, evaluation formulas and independence of a query's scores from other queried blocks. Reproduction verifies the 440 identifiers and exact counts, with numeric absolute tolerance 5e-6 and relative tolerance 1e-7. The workflow regenerates all three original figures. Hosted validation is separate from local reproduction.

- `experiment.py`: independent block simulation, normal-only detector fitting, calibration, evaluation and plots.
- `tests/test_experiment.py`, `verify_results.py`, `results.csv`, `output.txt`: tests and deterministic evidence.
- `figures/calibrated-recall.png`, `figures/precision-recall.png`, `figures/false-positives.png`: original figures. The 5% dashed line in the recall panels is the nominal normal-block alarm rate, not a fitted recall threshold; the AP panels use the stipulated prevalence as their reference.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-anomaly-detection/REAL_DATA_DESIGN.md), before any detector was fitted to the data.

**Data.** SKAB v0.9 (Katser and Kozitsin 2020, doi:[10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952)), pinned in [data_sources/skab-lgt-anomaly-detection.json](../data_sources/skab-lgt-anomaly-detection.json). GPL-3.0. Context `Volume Flow RateRMS`, responses the two vibration channels, in the lag-vector layout of the synthetic benchmark. Each run is standardised on its first 400 readings; blocks of 16 readings follow. 41 runs (33 labelled runs and 8 anomaly-free pseudo-runs; `other/2` excluded), 1,010 normal and 763 anomalous blocks (381 `valve1`, 90 `valve2`, 292 `other`). Three-fold cross-fitting over runs, reshuffled five times.

**Results** (`real-output.txt`, `real-results.tsv`; means over five reshuffles):

- Calibration on normal blocks of other runs gives 7.0% to 8.7% held-out false-positive rates against the 5% target: the thresholds do not fully transfer between runs.
- Lifted BW and its matched Nyström MMD are close: recall 0.328 against 0.314 (`valve1`), 0.220 against 0.220 (`valve2`), 0.245 against 0.231 (`other`). The covariance term raises average precision in all five reshuffles for `valve1` and `other`, by about 0.01 to 0.02.
- Both are among the weaker detectors. The robust Mahalanobis mean reaches recall 0.494, 0.364 and 0.653 by family, the Gaussian contrast 0.473, 0.287 and 0.657.
- ROC AUC for lifted BW is 0.758, 0.733 and 0.866; for the robust Mahalanobis mean 0.800, 0.806 and 0.881.

The five reshuffles reuse the same runs and are not independent replications. Deviation from the design: none in the analysis. The contract file is named per folder.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (about 30 s after the download), then `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks the per-run standardisation, the block labelling and the detectors on standardised blocks offline. Figures: `figures/real-recall-precision.png` and `figures/real-false-positives.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (calibrated-recall, precision-recall and false-positives): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-recall-precision` was revised: the fault family over the top row only, the metric as the y label of the first column and the detectors under the bottom row only, so that no panel title runs into its neighbour. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

