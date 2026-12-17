# Detecting change through the geometry of distributions

Public research companion for Part 3 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the private research-articles-medium repository. This is an independent application of the Gaussian lift distance in Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. No generative transport fields are fitted in this benchmark.

A real-data validation on the SKAB pump recordings, with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research question and design

Does the covariance term of the regularised Bures–Wasserstein distance between kernel Gaussian lifts add sequential change-detection power beyond the squared distance between the same feature means? We also compare exact RBF MMD, energy, a classical Gaussian contrast, and a mean CUSUM, using the same nominal 5% finite-horizon false-alarm budget. This is a fixed synthetic benchmark, not a preregistered or exhaustive assessment. There is no external dataset or hosted data dependency.

Each independent stream starts from a standard bivariate normal latent state, then evolves by `z[t] = rho*z[t-1] + sqrt(1-rho**2)*eps[t]`, with iid standard bivariate normal innovations under the null. The two null settings use rho = 0 and 0.5. Each stream has 96 reference observations followed by 120 monitoring observations. The change begins at monitoring observation 49; it is permanent. The alternatives, specified in the simulator, are:

- Mean: add 0.65 to observed channel 1 after the change.
- Variance: multiply observed channel 1 by 1.65 after the change (variance ratio 2.7225).
- Correlation: change the contemporaneous innovation correlation from zero to 0.7; with serial dependence, latent covariance approaches its new stationary value gradually.
- Copula: innovations are equally weighted mixtures of bivariate standard-marginal Gaussian distributions with correlations +0.9 and -0.9, with independent mixture signs over time and streams. This preserves Gaussian univariate marginals and zero cross-covariance while changing higher-order dependence. The filter attenuates the effect when rho = 0.5.
- Serial: change the latent AR coefficient to 0.8 while adjusting the innovation scale to preserve the one-time N(0,I) distribution. Lagged observations change; one-time marginal distributions do not.

The first five methods monitor four-dimensional lag pairs `(x[t,0], x[t,1], x[t-1,0], x[t-1,1])`. The fixed reference contains 95 lag pairs and each rolling monitoring window contains 24 lag pairs, including the last reference observation as predecessor of monitoring observation 1. Scan times are 24, 28, ..., 120. Adjacent pairs and overlapping windows are dependent even when rho = 0. The comparison uses the full monitoring schedule, including this dependence. CUSUM uses the two original channels, updates every monitoring observation, and is inspected at the same scan times.

## Detectors and calibration

- **Lifted BW**: squared distance between finite Gaussian kernel lifts, i.e. squared mean difference plus the Bures covariance term. Use a single fixed Nyström representation of rank 20 for each null setting, RBF bandwidth equal to the median pairwise distance of 512 independently generated null design lag pairs, and a Gram stabiliser 1e-8. Design data (24 independent null streams) are separate from calibration and evaluation. Both feature covariance matrices use population normalisation and ridge 0.005. The distance is computed with symmetric eigendecompositions.
- **Nystrom MMD**: squared difference of the exact same finite feature means, without the covariance term. This is the matched-representation ablation.
- **Full MMD**: exact empirical RBF MMD squared V-statistic using the same bandwidth and all reference/window lag pairs, no landmark approximation.
- **Energy**: empirical energy V-statistic on the four-dimensional lag pairs, with ordinary Euclidean distances.
- **Gaussian GLR**: ridge-stabilised Gaussian log-determinant contrast on the same lag pairs, with covariance ridge 0.05, pooled covariance including the between-group mean term. This is a Gaussian mean-and-covariance comparator, not an exact independent-observation likelihood-ratio test under the actual dependence structure.
- **CUSUM**: two-sided mean CUSUM for each original channel, centred and scaled using the stream reference, allowance k=0.5, maximum across channels and directions. It is not designed specifically for covariance or nonlinear dependence changes.

For each rho and detector, 600 independent null calibration streams give one maximum statistic each across the 25 scan times. The threshold is the order statistic with rank ceil((600+1)*0.95)=571, and a strict exceedance signals. Under exchangeability of complete null streams conditional on the independent kernel design, the marginal probability of a signal in a future null stream is at most 5% (with continuous scores, 30/601). This is not a conditional guarantee given a realised reference or threshold, and it does not control simultaneous use of all six methods as a combined alarm. Each method gets its own limit and each rho is calibrated separately. The held-out rates are estimates, not forced to be exactly equal. No alternatives are used to choose parameters or thresholds. The known null model is a calibration assumption; transferring the calibration to unknown real-world streams requires new work.

## Evaluation and evidence

600 independent null-test streams per rho estimate the probability of at least one false alarm by horizon 120 and the mean of the first alarm time capped at 120 (restricted run length, not an unrestricted ARL). The null-test reference is independently generated for each stream. For each of five alternatives and each rho, 300 independent streams are shared across the detectors. Early alarms at or before observation 48 are counted separately. Detection probability is conditional on no early alarm. Restricted delay is the average of min(first alarm,120)-48 among those at risk, including misses capped at 72; conditional median delay uses detected streams only. Conditional samples can differ across detectors; report early alarm counts and denominators rather than treating the conditional estimates as perfectly paired. An unconditional valid detection fraction is available as alarms/n. Wilson intervals describe binomial sampling uncertainty conditional on the fitted calibration limits; they do not include calibration or landmark-design uncertainty. One independent design/calibration run per rho is used, not repeated random design replications. The code uses separate deterministic random substreams for design, calibration and evaluation.

The held-out null rates range from 4.3% to 6.5%; all individual 95% Wilson intervals cover 5%. In the independent-observation null setting, lifted BW reaches 64.2% conditional detection for variance changes versus 45.1% for the matched Nyström MMD, and 18.3% versus 7.1% for correlation changes. Gaussian GLR reaches 80.0% and 84.8%, respectively. With rho=0.5 the covariance augmentation produces smaller descriptive gains for these alternatives, and Gaussian GLR remains stronger. CUSUM has the highest observed conditional mean-shift detection in both settings. The copula alternative is difficult, including for lifted BW; it should not be advertised as a successful nonlinear-dependence detector on these data. The serial alternative changes only the lag structure; strong detection at rho=0 is not evidence that an unlagged marginal-distance statistic can detect it. The comparison at rho=0.5 also has a smaller serial shift (0.5 to 0.8 rather than 0 to 0.8), so the lower serial-change power is not solely attributable to dependence. No formal pairwise significance or uniform superiority claims are made. Different realised null rates, fixed bandwidth, landmark rank and ridge, sample sizes, shift magnitudes and finite horizon limit inference. No real-data validation or runtime comparison is claimed.

## Reproduction

Run in Python 3.13 (local run: 3.13.5), with pinned dependencies:

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On Windows PowerShell, use `$env:OPENBLAS_NUM_THREADS = '1'` and `$env:OMP_NUM_THREADS = '1'`. The workflow regenerates the results and figures; exact counts, identifiers and discrete statistics are checked, and floating-point values are compared to an absolute tolerance of 5e-6. All 72 result rows are generated by the experiment. No external data or credentials are required.

- `experiment.py`: synthetic mechanisms, kernel feature design, six detectors, horizon calibration, evaluation, plots.
- `tests/test_experiment.py`: seven unit tests of matrix roots/Bures identities, change timing, causal lag alignment, exact discrepancies, the matched mean term and future invariance, calibration and strict exceedance, and restricted delay.
- `verify_results.py`: deterministic reproduction check.
- `results.csv`, `output.txt`: committed reference numerical evidence.
- `figures/false-alarms.png`, `detection-power.png`, `restricted-delay.png`: original figures.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-change-point/REAL_DATA_DESIGN.md), before any detector was applied to the data.

**Data.** Skoltech Anomaly Benchmark (SKAB) v0.9 (Katser and Kozitsin 2020, doi:[10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952)), the two vibration channels, read from `waico/SKAB` at commit `b2c0d46` and pinned in [data_sources/skab-lgt-change-point.json](../data_sources/skab-lgt-change-point.json). GPL-3.0. Each stream is 96 reference and 120 monitoring readings, standardised by its own reference. Design and calibration use only the anomaly-free run (293 overlapping calibration windows); the thresholds are then applied unchanged to 38 held-out null windows and 33 change streams from the other runs (`other/2` excluded, its change point is at reading 104).

**Results** (`real-output.txt`, `real-results.tsv`):

- Calibration on one clean recording held overall: held-out false-alarm probabilities 0% to 7.9% (3/38 for lifted BW and Nyström MMD), and every 95% Wilson interval covers 5%. By day it did not transfer evenly: 20% (2/10) for lifted BW on 8 February, the day of the anomaly-free run, and 0/23 on 9 March. With so few null windows these rates are imprecise.
- Detection on the vibration channels is weak: Gaussian GLR detected 8/33 changes, energy and CUSUM 6/33, lifted BW 5/33, Nyström MMD and full MMD 4/33. No detector raised an early alarm.
- The valve faults (`valve1`, `valve2`, 20 streams) are almost invisible in vibration: one CUSUM detection in 20. On the `other` faults, GLR detected 8/13, energy 6/13, lifted BW 5/13 and Nyström MMD 4/13.
- As in the synthetic benchmark, the covariance term adds a little over the matched mean-only statistic (5 against 4 detections) and the Gaussian GLR is stronger.

The channel pair was fixed in the design before any result; the weak valve detection is a result about these two sensors, not about the faults. Deviation from the design: none in the analysis. The contract file is named per folder.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (a few seconds after the download), then `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks the reference standardisation, the change-point reader, the data-driven design and the group relabelling offline. Figures: `figures/real-rates.png` and `figures/real-windows.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (false-alarms, detection-power and restricted-delay): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-rates` was revised: a shorter y-axis label, which the 2.2-inch height cut off, and upright method names, which keep the figure within 4.6 inches. The caption names the 95% Wilson interval. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

