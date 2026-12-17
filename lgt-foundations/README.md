# Lifted Gaussian Transport: mathematical foundations

Public reproducibility companion for Part 1 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript is kept separately; the public companion is intended to contain only research code, generated results and figures. The primary method is from Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. This is an independent illustrative experiment, not a replication of the authors' QMNIST results.

## Question and data

Does the covariance contribution to a ridge-regularised RBF LGT flow improve the empirical energy discrepancy compared with a projected mean-only kernel flow in a controlled multimodal setting? The target is a synthetic four-component bivariate Gaussian mixture, fully defined in `experiment.py`. The synthetic experiment needs no external data or credentials and has no registry or platform dependency. The real-data validation below downloads two pinned public datasets. The training, validation and test samples are independently generated for each of three seeds (11, 23 and 37), and each contains 600 draws. A moment-matched Gaussian is the source. Independent source draws are used for fitting, validation and test generation. The paper's published benchmark results are cited directly in the manuscript and are not represented as replicated evidence.

Both transport methods share the landmark schedule (48 per step), bandwidth schedule (six geometric stages), initial draws, checkpoint selection metric and copy screen. The mean-only baseline removes the covariance correction; it is not a comprehensive or independently tuned MMD benchmark. The energy statistic is the empirical V-statistic. The closeness measure is a nearest-neighbour diagnostic, not a privacy guarantee. The target construction favours a Gaussian-mixture baseline, which is not yet included; there are only three replications, so this is not a superiority or significance claim. The fixed schedules are illustrative rather than optimised. There is no runtime comparison.

## Reproduce

Run in Python 3.13 (the workflow uses 3.13; the local run used the installed NumPy, SciPy and Matplotlib versions pinned below). On Linux or macOS:

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python experiment.py > reproduced.txt
python figures_geometry.py
diff -u output.txt reproduced.txt
```

On Windows PowerShell, use `$env:OPENBLAS_NUM_THREADS = '1'` and `$env:OMP_NUM_THREADS = '1'` before running the same Python commands. `output.txt` contains the exact local printed results. The fixed seeds, pinned dependencies and single-threaded linear algebra reduce numerical variability; CI checks the reported numeric values to the displayed precision.

## Real-data validation

Added in December 2026. The synthetic experiment above and its results are unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [49ac2ae](https://github.com/DiogoRibeiro7/Medium-Blog/blob/49ac2ae8b1b8bc18a0698b4b22363bea2eea2dde/lgt-foundations/REAL_DATA_DESIGN.md), before any generator was fitted to the data.

**Data.** Two datasets of the R `datasets` package, read as the Rdatasets CSV conversions at commit `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` and checked against SHA-256 pins: `faithful`, 272 eruptions of the Old Faithful geyser, eruption duration and waiting time (Azzalini and Bowman 1990, Härdle 1991), pinned in [data_sources/rdatasets-faithful-lgt-foundations.json](../data_sources/rdatasets-faithful-lgt-foundations.json), and `quakes`, 1,000 seismic events near Fiji since 1964, latitude and longitude (Harvard PRIM-H project), pinned in [data_sources/rdatasets-quakes-lgt-foundations.json](../data_sources/rdatasets-quakes-lgt-foundations.json). Both are registered in the [data registry](https://github.com/DiogoRibeiro7/data) as external references, and the files are downloaded and verified on each run. Five seeds, each a 40/20/20/20 split into training, validation, test and held-out rows, standardised with training moments. Added generators: Gaussian mixtures with 1, 2, 4 or 8 components and a Gaussian kernel density estimate with bandwidth 0.1 to 0.8, both chosen by validation energy, a resampling control and the held-out rows.

**Results** (`real-output.txt`, `real-results.tsv`):

- Old Faithful, mean test energy over five splits: LGT 0.0351, means-only flow 0.0398, mixture 0.0421, kernel density 0.0475, resampling 0.0495, Gaussian 0.1092. LGT is lower than the means-only flow, the mixture and the kernel density in 3 of 5 splits each and lower than the Gaussian in all 5. LGT kept early checkpoints (2 to 11 of 36 steps), the means-only flow 20 to 36.
- Fiji quakes: kernel density 0.0135, mixture 0.0148, LGT 0.0149, means-only flow 0.0176, resampling 0.0198, Gaussian 0.0731. LGT is lower than each of the three in 3 of 5 splits. Both flows used almost the whole budget (31 to 36 steps), the mixture eight components in four splits.
- Close shares: LGT 0.026 (faithful) and 0.025 (quakes), resampling 0.80 and 1.00, held-out rows 0.064 and 0.046.

The covariance term improves the matched means-only flow on average in both datasets, not in every split, and LGT is level with a validation-tuned mixture and kernel density estimate rather than better than them. Five splits of one sample are not independent replications. The held-out rows (56 and 200) are fewer than the 600 released draws, and the V-statistic's within-sample term grows as a sample shrinks, so the held-out energy is a rough reference, not a floor: for quakes it is above LGT, the mixture and the kernel density.

**Deviations from the design.** (1) The design names one contract, `rdatasets-lgt-foundations.json`. The runner uses two, one per dataset, because the registry records the datasets as separate external entries. Commit and pins are as designed. (2) As the design announces, the runner fits with a corrected copy of `fit`: in `experiment.py` the zero-step checkpoint is never a candidate and the ridge is only set when the Gaussian source passes the copy screen. With the correction the zero-step checkpoint was eligible and never selected. The synthetic results were not rerun with the corrected code.

**Reproduce.** `cp real-results.tsv expected.tsv`, then `python real_data.py > real-output.txt` and `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks the split sizes and disjointness, the eligibility of the zero-step checkpoint and the kernel density sampler offline. Figures: `figures/real-scatter.png` and `figures/real-energy.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, one thread), so the tables are the same on Intel and AMD machines with AVX2. Two local runs on 14 December 2026 gave byte-identical tables and printed output.

## Files

- `experiment.py`: synthetic data, kernel matrices, Bures map, stored fields, fit and generation, validation protocol, numerical results and two empirical figures.
- `tests/test_experiment.py`: kernel, matrix roots, identical-distribution and descent tests.
- `figures_geometry.py`: original explanatory illustrations.
- `output.txt`: results for each seed and aggregate means.
- `figures/`: four original PNG figures of the synthetic experiment, generated from the scripts, and the two real-data figures (`real-*.png`, print PDFs in `figures/print/`).
- `real_data.py`, `tests/test_real_data.py`, `verify_real.py`, `real-results.tsv`, `real-output.txt`: the real-data validation.

All figures are original and the explanatory diagrams are schematics, not empirical plots. The source paper is not redistributed.

## Print figures

`figures_print.py` draws the four original figures again for print, as `figures/print/<name>.pdf`: the two diagrams (forward-matching, lgt-workflow) from `figures_geometry.py`, and the synthetic-transport and energy-by-seed figures from the draws and scores of `experiment.py`. They are 4.6 inches wide, with 7 pt type, no title or credit, and readable in greyscale. The PNGs in `figures/` and `output.txt` are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-scatter` was revised: two longitude and duration ticks per panel instead of three, which ran together at 0.7 inches. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

