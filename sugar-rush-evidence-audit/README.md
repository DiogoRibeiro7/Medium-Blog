# Sugar-rush evidence audit: observational meta-analysis

Research companion for *The Sugar Rush Myth: What the Science Actually Says About Sugar and Children*. The manuscript and protocol are in the private editorial repository. This phase implements the observational study only, not a reconstruction of the older experimental synthesis.

## Data

The three source files are canonical registered transcriptions of Shi et al. (2026), [DOI 10.3389/fnut.2026.1858738](https://doi.org/10.3389/fnut.2026.1858738), attributed under CC BY 4.0. They are pinned to [data commit 4f111147c1a208434f680a3823ac1633f47f4f59](https://github.com/DiogoRibeiro7/data/tree/4f111147c1a208434f680a3823ac1633f47f4f59/datasets/shi-2026-ssb-adhd-study-estimates) and verified by SHA-256 using the JSON source contract. Do not copy raw data into this repository. Nine independent studies, 461,109 participants and ten effect estimates; Lien's two disjoint sex strata are combined once. The converted Kim 2024 HR-to-OR is retained as published, not converted twice.

## Reproduce

From this directory, using Python 3.13:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fetch_data.py
python run_analysis.py
python figures.py
```

The source cache is untracked. An existing cache with a bad checksum fails closed; remove the corrupt file explicitly before retrieving it again. The analysis rechecks all digests offline before fitting.

## Methods and expected benchmarks

Paule–Mandel solves weighted residual Q = k−1 when common-effect Q exceeds k−1; otherwise tau² is zero. Sampling SEs derive from rounded log confidence limits, retaining the printed OR as the point estimate. Hartung–Knapp uses t_(k−1) and the residual scale q/(k−1); modified HK floors the scale at one. Common-effect and DL fits, leave-one-study-out analyses, and exploratory subsets check sensitivity. Prediction intervals use either a normal critical value or t_(k−2), with sqrt(tau² + HK mean variance). Both are approximate.

An independent SciPy calculation during preparation gives pooled OR 1.227066, HK interval 1.019598–1.476750, I² 63.3049%, tau² 0.0433336. The normal prediction interval 0.792398–1.900170 agrees with the printed 0.79–1.90; t-based interval 0.723987–2.079720 is wider. Removing Kim 2018 yields OR 1.155846, HK interval 0.999451–1.336715. The pipeline checks the primary published benchmarks with explicit tolerances for rounding and records actual differences.

The workflow uploads generated numerical outputs and two figures for review. These are not yet committed publication assets; verify the workflow artifact before pinning final article figures.

## Interpretation and limits

- All pooled estimates are observational associations, not causal estimates. Cross-sectional, case-control and cohort designs cannot be treated as one randomized intervention.
- Contrasts are not harmonized: continuous and categorical exposures, instruments and adjustment sets differ. Subset fits are exploratory; no formal subgroup interaction is claimed. No pooling for subsets with fewer than three studies.
- The 2026 review's converted HR and potential overlap between primary cohorts still require primary-source audit. Treat reported intervals and sample counts as review-level data.
- Normal and Student-t prediction intervals are different conventions, not competing measurements of the same empirical truth. Neither is a guarantee of prediction coverage.
- No new publication-bias test is claimed in this phase. With nine studies, asymmetry tests have limited interpretability; follow-up will distinguish review-reported findings from new analyses.
- 1995 experimental study-level data remain unavailable. TOST, Bayesian analysis, paired-design sensitivity and synthetic power studies are separate follow-ups. No experimental effect sizes are fabricated.
- Code Apache-2.0; source transcription CC BY 4.0 with attribution. A registry adoption record is required after the implementation is merged.
