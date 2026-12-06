# Penalty selection for change-point detection: PELT and binary segmentation on the Turing Change Point Dataset

Companion code for a Medium article on cost-based (offline) change-point detection. A cost-based detector chooses the segmentation of a series that minimises the sum of segment costs plus a penalty for each change point, and this study asks which choice matters more: the search that finds the minimum or the penalty that defines it. It runs exact search (optimal partitioning, the optimum PELT returns) and binary segmentation, with four Gaussian costs, over 71 penalties and the four classical ones (AIC, Hannan–Quinn, BIC, MBIC), on the 27 real-world series of the Turing Change Point Dataset that its repository distributes, each annotated by five people. A simulation with known change points then shows when the classical penalties are right. The finding: **the penalty decides, and on real series the classical penalties are wrong by an order of magnitude because the noise is autocorrelated, while no single penalty serves every series.**

## What it finds

All numbers below are from `output.txt`.

- **Baselines.** Predicting no change at all scores F1 0.634 and covering 0.540, because the benchmark's F1 counts the first index as a change found by everyone. An annotator scored against the other four reaches F1 0.828 and covering 0.715.
- **Search against penalty.** At the same penalty, exact search and binary segmentation differ by 0.024 to 0.032 in F1 on average over the 71 penalties and 27 series. Across penalties, the F1 of one series ranges by 0.39 to 0.62 on average.
- **Classical penalties.** With the change-in-mean-and-variance cost and exact search, AIC, Hannan–Quinn, BIC and MBIC score F1 0.282, 0.364, 0.471 and 0.526, and BIC finds a median of 14 changes where the median annotator marks 2. With a change-in-mean cost and a robust noise scale, BIC finds 38 and scores 0.415. In 19 of the 27 series BIC scores below predicting no change.
- **The scale hides the penalty.** Standardising each series by its whole-series SD, as the benchmark does, makes the change-in-mean cost look well calibrated (BIC F1 0.650, two changes), because the whole-series variance is a median 152 times the robust noise variance, which multiplies the penalty by as much.
- **The best penalty is much larger, and it is not one penalty.** The best single penalty for the mean-and-variance cost is 31.6 log n, ten times BIC, and scores F1 0.670, barely above predicting nothing. The best penalty for each series separately scores 0.827, as high as the annotators' agreement, and ranges from 3 to 237 times log n across series. Learned on the other 26 series and applied to the 27th, the penalty scores 0.620.
- **Why.** Around the annotators' own segmentations the residuals have a median lag-1 autocorrelation of 0.85, above 0.5 in 25 series, and the best penalty of a series rises with it (Spearman 0.63 for the mean-and-variance cost). A long-run noise scale, which assumes AR(1) noise, lifts BIC with the change-in-mean cost from F1 0.415 to 0.595.
- **Simulation.** With independent Gaussian noise, BIC finds the 5 true changes (median 5, F1 0.939). With AR(1) noise of autocorrelation 0.5 it finds 20 (F1 0.386), with t3 noise 13 (F1 0.596). Replacing the noise variance with the AR(1) long-run variance brings BIC back to 4 changes (F1 0.735) when the autocorrelation is known, and to 4 (F1 0.616) when it is estimated.

## Data

The Turing Change Point Dataset (van den Burg and Williams 2020), read from commit `e8f19a3` of [alan-turing-institute/TCPD](https://github.com/alan-turing-institute/TCPD): `annotations.json` (five annotators per series, 0-based indices) and the 27 real-world series the repository distributes itself. The five synthetic `quality_control` series and the ten series that must be built from their providers are not used. Licences are set series by series, in each series' README at that commit, and the repository's own code is MIT-licensed. The files are recorded in the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) as the external reference `turing-change-point-dataset` and pinned, with sizes and SHA-256, in [`data_sources/turing-change-point-dataset.json`](../data_sources/turing-change-point-dataset.json). `analysis.py` downloads them once into `.cache/` (not committed) and stops if a byte differs.

Each column is standardised to mean 0 and SD 1, as in the benchmark. `uk_coal_employ` has two missing values, filled by linear interpolation and reported in the output. `run_log` has two columns, and its costs are summed over them.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # metrics against the benchmark's examples, searches against brute force
python analysis.py > output.txt           # everything, about 2 minutes on 2 cores
python figures.py                         # figures/fig1 to fig5, from results/
python analysis.py --quick                # 8 penalties, 4 simulations per noise, in results/quick/
python analysis.py --from-results         # reprint the report from results/ without recomputing
```

`analysis.py --workers N` sets the number of processes, and results do not depend on it. The workflow `.github/workflows/changepoint-penalty-tcpd.yml` runs the tests, reruns the study, compares the new report with `output.txt` number by number (`check_output.py`: decimals within 0.02 or 2%, counts within 2 or 2%) and draws every figure.

## Design

- **Costs.** Twice the negative Gaussian log-likelihood of a segment. Change in mean with the noise SD set to 1 after standardising by the whole-series SD (the benchmark's setting), with a robust noise SD (MAD of first differences over √2), or with a long-run noise SD (AR(1) autocorrelation estimated from the MADs of lag-1 and lag-2 differences, capped at 0.95, long-run variance v(1 + φ)/(1 − φ)). Change in mean and variance, with the variance floored at 10⁻¹¹ as in the R package changepoint. Minimum segment length 1 for the mean and 2 for mean and variance.
- **Searches.** Optimal partitioning, the exact minimiser of cost plus penalty, which PELT also returns. Binary segmentation run to the end, accepting changes in order while each removes at least the penalty (changepoint's rule).
- **Penalties.** Per change point, with *p* parameters per segment (1 for the mean, 2 for mean and variance, times the number of columns): AIC 2(*p* + 1), Hannan–Quinn 2(*p* + 1) log log *n*, BIC (*p* + 1) log *n*, and MBIC (*p* + 2) log *n* with log(segment length) added to every segment cost, all as in changepoint. The grid is *c* log *n* for 71 values of *c* from 0.1 to 316, evenly spaced on the log scale.
- **Scores.** F1 with a margin of 5 points, precision against the union of the annotations and recall averaged over annotators, and segmentation covering averaged over annotators, both as in TCPDBench's `metrics.py`, with the first index counted as a change.
- **Penalty choices.** Best single penalty: the grid value with the highest mean F1 over the 27 series. Learned: the same choice made on the other 26 series and scored on the one left out. Oracle: the best grid value for each series. Intervals: 10,000 bootstrap resamples of the series.
- **Simulation.** 200 series per noise, 500 points, 5 changes in mean at least 40 points apart and 20 from the ends, of 1 to 2 noise SDs with random signs. Noise of unit variance: independent Gaussian, AR(1) with autocorrelation 0.5, or Student t with 3 degrees of freedom. Change-in-mean cost with the robust noise scale, exact search, the four penalties and 15 grid values, seeds `SeedSequence([20261206, noise, run])`.

## Files

- **`analysis.py`**: download and digest checks, the costs, both searches, the penalties, the metrics, the per-series runs, the simulation and the report.
- **`figures.py`**: the five figures.
- **`check_output.py`**: compares a rerun with `output.txt` within the tolerances above.
- **`tests/test_analysis.py`**: F1 and covering against the examples in TCPDBench's `metrics.py`, exact search against brute-force enumeration for every cost, binary segmentation's first split, the cost formulas, the penalty definitions, the robust and long-run scales on simulated noise, the digest check and the comparison tolerances.
- **`output.txt`**: the printed report.

## References

- Haynes, K., Eckley, I. A. and Fearnhead, P. (2017). Computationally efficient changepoint detection for a range of penalties. *Journal of Computational and Graphical Statistics* 26(1), 134–143.
- Killick, R., Fearnhead, P. and Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. *Journal of the American Statistical Association* 107(500), 1590–1598.
- Killick, R. and Eckley, I. A. (2014). changepoint: an R package for changepoint analysis. *Journal of Statistical Software* 58(3), 1–19.
- van den Burg, G. J. J. and Williams, C. K. I. (2020). An evaluation of change point detection algorithms. arXiv:2003.06222.
- Zhang, N. R. and Siegmund, D. O. (2007). A modified Bayes information criterion with applications to the analysis of comparative genomic hybridization data. *Biometrics* 63(1), 22–32.
