# Simulated annealing for feature selection, tested against stepwise selection and the lasso on rows it never saw

Companion code for a Medium article that compares ways of choosing the inputs of one linear classifier: no selection (fixed or tuned ridge penalty), the lasso, forward stepwise selection, random search over subsets, simulated annealing at three budgets and from two kinds of start, and annealing that maximises a five-fold cross-validated score. Every procedure sees the same training and validation rows, and none sees the test rows. For each choice the study records the score that guided the search, the test AUC of the same model, and their difference, **how much the search score flatters the subset it picked.**

## What it finds

All numbers below are from `output.txt` (30 random splits per dataset, half training, a quarter validation, a quarter test).

- **The search score flatters the winner, more so the longer the search.** On SECOM the validation AUC minus test AUC of the subset annealing returns is 0.149 after 250 moves, 0.246 after 1,000 and 0.283 after 4,000 (validation 0.970, test 0.687). In the simulation it is 0.154, 0.220 and 0.243, on Sonar 0.150 to 0.185, on Ionosphere 0.102 to 0.136, and on Spambase about 0.01.
- **More moves do not buy test AUC.** From 1,000 to 4,000 moves the test AUC changes by +0.002 (SECOM), +0.001 (Sonar), +0.001 (Spambase), +0.004 (simulation) and −0.030 (Ionosphere, interval −0.047 to −0.012).
- **Against the lasso on the same split** (annealing at 4,000 moves): +0.009 on Spambase (29 of 30 splits), +0.003 on SECOM and +0.014 on Sonar (intervals include zero), −0.050 on Ionosphere and −0.038 in the simulation. Tuned ridge is the best procedure on Sonar (+0.036 over the lasso).
- **The validation set decides.** The Hanley–McNeil standard error of the validation AUC is 0.007 on Spambase (1,150 validation rows) and 0.029 to 0.058 on the other datasets, and Spambase is the only dataset where the wrappers clearly beat the lasso.
- **The subset size comes from the move.** Single-flip moves on a uniformly chosen column drift towards half the features (an Ehrenfest urn). Started from a random half, annealing returns 206.9 of about 445 SECOM features, 28.1 of 60 on Sonar and 91.6 of 200 in the simulation. Started from a tenth, it returns 193.1, 27.6 and 89.5.
- **Simulation with ten informative features of 200**, each with nine correlated look-alikes: the lasso finds 8.8 of the ten in a subset of 39, annealing 7.4 in a subset of about 92, forward stepwise 2.4.
- **Cross-validation inside the search moves the gap, it does not remove it.** The five-fold CV score of the chosen subset exceeds its AUC on untouched validation rows by 0.249 (SECOM), 0.154 (Sonar), 0.094 (Ionosphere), 0.215 (simulation) and 0.002 (Spambase). The untouched validation rows agree with the test rows to within 0.03 on every dataset.

## Data

- **SECOM** (McCann and Johnston 2008, UCI, doi:[10.24432/C54305](https://doi.org/10.24432/C54305)): 1,567 production runs, 590 measurements, 104 failures. Read from copies of the UCI files in [Aylin1/SECOM_Project](https://github.com/Aylin1/SECOM_Project) at commit `c6e3cc0a06b60155aafb6c06bb7cb39b7cf96d14`, with [halinh1512/Predictive-Model-Semiconductor-SECOM](https://github.com/halinh1512/Predictive-Model-Semiconductor-SECOM) at `a4aff0133c2e2dce5311721fdb3874f7c3b956ba` as a mirror.
- **Sonar** (Sejnowski and Gorman 1988, doi:[10.24432/C5T01Q](https://doi.org/10.24432/C5T01Q)), **Spambase** (Hopkins, Reeber, Forman and Suermondt 1999, doi:[10.24432/C53G6X](https://doi.org/10.24432/C53G6X)) and **Ionosphere** (Sigillito, Wing, Hutton and Baker 1989, doi:[10.24432/C5W01B](https://doi.org/10.24432/C5W01B)), read from the [PMLB](https://github.com/EpistasisLab/pmlb) copies (Romano et al. 2022) at commit `7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68`.
- All four are UCI datasets under CC BY 4.0. `analysis.py` downloads each file once to `.cache/` (not committed) and accepts it only if its SHA-256 matches the digest in the script. The data registry records them as external references `uci-secom`, `uci-sonar-mines-rocks`, `uci-spambase` and `uci-ionosphere` in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data).
- The simulation (600 rows, 20 blocks of 10 Gaussian features with within-block correlation 0.6, the first feature of each of the first ten blocks with coefficient 0.45 in a logistic model) is generated in `analysis.py`.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v    # AUC, ridge solve, Metropolis rule, searches, splits, pinned downloads
python analysis.py > output.txt            # every number in the article; about 7 minutes on 2 cores
python figures.py                          # figures/fig1 to fig5, from results/
python analysis.py --quick                 # 2 splits and small budgets, writes results/quick/
```

`analysis.py --workers N` sets the number of processes; results do not depend on it. The workflow `.github/workflows/simulated-annealing-feature-selection.yml` runs the tests, reruns the full study and compares it with `output.txt` through `check_output.py`, then draws every figure. The comparison allows for rounding: on a different processor the ridge scores differ in the last bits, an annealing run that meets two nearly equal AUCs can accept a different move, and averages over 30 splits move in the third decimal (the GitHub runner gets 0.963 for a test AUC printed here as 0.962, for example). Decimals must agree within 0.02 or 2%, integers within 2.

## Design

- **Model:** ridge regression on labels coded −1/+1 (a ridge-penalised Fisher discriminant), penalty 1 inside every wrapper, solved for any subset from one precomputed Gram matrix.
- **Score:** AUC (Mann–Whitney). Optimism = the score the procedure maximised minus the test AUC of the same model.
- **Annealing:** single-feature flips, Metropolis acceptance, starting temperature set so the median loss in 50 trial flips is accepted with probability one half, geometric cooling to one hundredth of it, best visited subset returned. Budgets 250, 1,000 and 4,000 moves. Start: each feature in with probability 0.5, or 0.1 for the sparse start.
- **Baselines:** all features (penalty 1, or tuned on validation over 25 values from 0.01 to 10,000), lasso (penalty chosen on validation from a path of 40), forward stepwise (up to 30 features, best step on validation), random search (4,050 random halves).
- **Splits:** stratified 50/25/25, preprocessing (missing-column filter, median imputation, constant-column filter, standardisation) fitted on training rows only. Each split has its own seed from `SeedSequence([20261205, dataset, split])`.

## Files

- **`analysis.py`**: data download and checks, splits, model, searches, the study and the printed report.
- **`figures.py`**: the five figures.
- **`check_output.py`**: the tolerant comparison of a rerun with `output.txt` that CI uses.
- **`tests/test_analysis.py`**: AUC against scikit-learn with ties and with a single class, the Hanley–McNeil formula against simulation under exponential scores (where it is exact), the subset ridge solve, the Metropolis rule, annealing on a toy objective, the starting density, forward stepwise, split and preprocessing hygiene, the digest check on downloads, and the output comparison.
- **`output.txt`**: the report printed by `analysis.py`.
