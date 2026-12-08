# Preprocessing leakage in cross-validation: eight steps fitted before and inside the folds on five UCI datasets

Companion code for a Medium article on how much a cross-validated AUC is inflated when a preprocessing step is fitted on all the rows before the folds are cut. Median and k-nearest-neighbour imputation, standardisation, PCA, univariate feature selection, random oversampling, SMOTE and target encoding are each fitted twice, once on the whole development set ("leaky") and once inside every training fold ("honest"), with everything else identical. A held-out test set that takes part in neither estimate says which one was right, and a run with permuted labels, where every true AUC is 0.5, isolates the leak. The finding: **steps that look only at the features move the estimate by two thousandths or less, steps that look at the labels inflate it by amounts that grow with the choice they have, and steps that copy rows inflate it by up to 0.3, enough on SECOM to turn a model with a test AUC of 0.67 into one that cross-validates at 0.95. In two of the comparisons the leak reverses which pipeline looks better. Repeat patients in the hospital data, split across folds, change nothing here.**

## What it finds

All numbers below are from `output.txt`. AUC means area under the ROC curve, averaged over the five validation folds, then over repetitions.

- **Steps that see only the features.** Leaky minus honest estimate: median imputation, kNN imputation and standardisation on SECOM between −0.000 and +0.001, standardisation on the other three datasets 0.000 to three decimals, PCA between −0.001 and +0.002 except on Sonar, +0.008 (95% interval +0.006 to +0.009), the smallest and widest dataset (208 rows, 60 features). With permuted labels every one of these leaky estimates is within 0.007 of 0.5.
- **Feature selection.** Top-*k* by the ANOVA *F* statistic: +0.023 on Sonar, +0.000 on Ionosphere, +0.003 on Spambase and +0.048 on SECOM (top 20 of 474). With permuted labels the leaky estimates are 0.579, 0.568, 0.531 and 0.641, against honest estimates of 0.489 to 0.502.
- **Selection on noise.** Top 10 of *p* Gaussian features with coin-flip labels: the leaky 5-fold AUC is 0.900 with 100 rows and 5,000 candidates, 0.674 with 100 rows and 50 candidates, 0.599 with 3,000 rows and 5,000 candidates and 0.536 with 3,000 rows and 50.
- **Oversampling.** On SECOM (6.6% failures), oversampling before the folds raises the estimate from 0.647 to 0.951 (random duplication) and from 0.645 to 0.953 (SMOTE), against test AUCs of 0.669 and 0.667. With permuted labels the leaky estimates are 0.915 and 0.920.
- **Target encoding.** Hospital readmissions within 30 days, four high-cardinality codes encoded by their mean outcome: the encoder fitted on all development rows gives 0.702 (logistic regression) and 0.705 (gradient boosting), the same encoder fitted in each fold 0.660 and 0.651, test AUCs 0.658 and 0.653. scikit-learn's cross-fitted `TargetEncoder` gives 0.669 in cross-validation and 0.667 and 0.668 on test. With permuted labels the leaky plain encoder reaches 0.603.
- **Repeat patients.** Folds by encounter instead of by patient: +0.001 for logistic regression and for gradient boosting. Oversampling the readmissions before folds by encounter gives 0.705 against 0.659 honest, while the same oversampled data in folds by patient give 0.655, so the leak is the copy of the encounter, not the patient.
- **Decisions.** On the same splits, the leaky workflow says top-20 selection adds 0.082 on SECOM, the honest one 0.035 and the test set 0.027. On Sonar the leaky workflow says top-10 selection costs 0.033, the honest one 0.056, the test set 0.069. Oversampling SECOM adds 0.301 by the leaky workflow and costs 0.003 by the honest one (test: −0.005). The plain encoder beats the cross-fitted one by 0.033 (logistic) and 0.037 (boosting) by the leaky workflow, and loses by 0.010 and 0.018 by the honest one (test: −0.009 and −0.014).
- **Honest is right on average, not split by split.** The honest estimate is within 0.025 of the mean test AUC in every case, slightly pessimistic on SECOM, where the folds train on 80% of the development rows. Across repetitions its correlation with that repetition's test AUC is negative in 15 of 16 numeric cases (−0.80 to −0.34), because a development set that happens to be easy leaves a test set that is hard.

## Data

Five datasets from the UCI Machine Learning Repository, read from third-party GitHub copies pinned to commits (the UCI site could not be reached from the retrieval environment), registered as external references in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) (`uci-secom`, `uci-sonar-mines-rocks`, `uci-spambase`, `uci-ionosphere`, `uci-diabetes-130-us-hospitals`) and pinned with their sizes and SHA-256 digests in [`data_sources/preprocessing-leakage-cv.json`](../data_sources/preprocessing-leakage-cv.json). `analysis.py` downloads each file once into `.cache/` (not committed), tries the mirror if the first URL fails, and stops if a byte differs.

- **Sonar** (Sejnowski and Gorman 1988, [doi:10.24432/C5T01Q](https://doi.org/10.24432/C5T01Q)), **Spambase** (Hopkins et al. 1999, [doi:10.24432/C53G6X](https://doi.org/10.24432/C53G6X)) and **Ionosphere** (Sigillito et al. 1989, [doi:10.24432/C5W01B](https://doi.org/10.24432/C5W01B)): the tab-separated tables of the PMLB project (Romano et al. 2022) at a fixed commit.
- **SECOM** (McCann and Johnston 2008, [doi:10.24432/C54305](https://doi.org/10.24432/C54305)): 1,567 production runs, 590 measurements, 104 failures. Columns that are constant or entirely missing in the whole table are dropped before anything else, a rule that ignores the labels, leaving 474.
- **Diabetes 130-US hospitals, 1999 to 2008** (Clore et al. 2014, [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J), Strack et al. 2014): 101,766 encounters of 71,518 patients. Encounters ending in death or hospice care (discharge codes 11, 13, 14, 19, 20, 21) are removed, leaving 99,343 encounters of 69,990 patients and an 11.4% rate of readmission within 30 days. Missing codes become their own category. Weight (97% missing) and the identifiers are not features, the patient number is the grouping variable.

All five are licensed CC BY 4.0.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # encoders, resamplers, folds, the leak on synthetic data, the digest check
python analysis.py > output.txt           # everything, about 80 minutes on 2 cores
python figures.py                         # figures/fig1 to fig5, from results/
python analysis.py --quick                # 2 repetitions (1 for the hospital data, no boosting), in results/quick/
python analysis.py --from-results         # reprint the report from results/ without recomputing
```

`analysis.py --workers N` sets the number of processes, and results do not depend on it. The workflow `.github/workflows/preprocessing-leakage-cv.yml` runs the tests, reruns the study, compares the new report with `output.txt` number by number (`check_output.py`: decimals within 0.02 or 2%, integers within 2 or 2%) and draws every figure.

## Design

- **Splits.** For each repetition, a stratified 75/25 development/test split (by patient for the hospital data, so every test patient is new), then 5-fold stratified cross-validation on the development set with the same folds for the leaky and the honest run. Repetitions: Sonar and Ionosphere 200, Spambase and SECOM 100, hospital data 10. Seeds derive from 20261208 and the repetition number.
- **Leaky and honest.** Each preprocessing chain is fitted in order. The leaky run fits every step up to and including the tested one on the whole development set and the rest inside the folds, the honest run fits everything inside the folds. The final model, fitted on the whole development set and scored on the test set, is the same for both. For the two resampling steps, the leaky run resamples the development set and then cuts folds from the resampled set, as a notebook that resamples before calling `cross_val_score` does.
- **Chains.** Numeric datasets: (median imputation on SECOM,) standardisation, then PCA (10, 5, 10, 20 components) or SelectKBest with the ANOVA *F* statistic (top 10, 5, 10, 20), then logistic regression with *C* = 1. SECOM also: kNN imputation with 5 neighbours in place of the median, random oversampling and SMOTE (own implementation, 5 neighbours) until the classes are equal. Hospital data: one-hot encoding of 34 low-cardinality columns, standardisation of 8 counts, and the four high-cardinality columns (three ICD-9 diagnosis codes, medical specialty) encoded by plain category means (unseen categories get the overall mean), by scikit-learn's `TargetEncoder` (empirical Bayes shrinkage, internal 5-fold cross-fitting), then logistic regression or histogram gradient boosting (200 trees, learning rate 0.1).
- **Repeat patients.** The cross-fitted pipeline evaluated with folds by encounter (StratifiedKFold) and folds by patient (StratifiedGroupKFold).
- **Permuted labels.** The labels permuted before the development/test split, 200, 200, 100 and 50 repetitions for the numeric datasets and 5 for the hospital data (permuted across encounters, which also removes any patient effect).
- **Selection on noise.** *n* rows of *p* independent standard normal features and coin-flip labels, *n* in {100, 300, 1,000, 3,000}, *p* in {50, 500, 5,000}, top 10 chosen on all rows, 20 data sets each.
- **Decisions.** Paired differences on the same splits between the pipeline with a step and the same pipeline without it, by each workflow and on the test set, and between the plain and the cross-fitted encoder.

## Files

- **`analysis.py`**: download and digest check, the five loaders, the resamplers, the plain encoder, the leaky and honest cross-validation, the hospital cases, the noise simulation and the report.
- **`figures.py`**: the five figures.
- **`check_output.py`**: compares a rerun with `output.txt` within the tolerances above.
- **`tests/test_analysis.py`**: the plain encoder on known categories, the resamplers' counts and geometry, grouped folds, leaky selection and oversampling on synthetic noise, the digest check with a mirror, and the comparison tolerances, all without the network.
- **`output.txt`**: the printed report.

## References

- Ambroise, C. and McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS* 99(10), 6562–6566.
- Blagus, R. and Lusa, L. (2015). Joint use of over- and under-sampling techniques and cross-validation for the development and assessment of prediction models. *BMC Bioinformatics* 16, 363.
- Chawla, N. V., Bowyer, K. W., Hall, L. O. and Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research* 16, 321–357.
- Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804.
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data* 6(4), 15.
- Romano, J. D. et al. (2022). PMLB v1.0: an open-source dataset collection for benchmarking machine learning methods. *Bioinformatics* 38(3), 878–880.
- Santos, M. S., Soares, J. P., Abreu, P. H., Araújo, H. and Santos, J. (2018). Cross-validation for imbalanced datasets: avoiding overoptimistic and overfitting approaches. *IEEE Computational Intelligence Magazine* 13(4), 59–76.
- Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J. and Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International* 2014, 781670.
- Vandewiele, G. et al. (2021). Overly optimistic prediction results on imbalanced data: a case study of flaws and benefits when applying over-sampling. *Artificial Intelligence in Medicine* 111, 101987.
