# Lifted Gaussian Transport: mathematical foundations

Public reproducibility companion for Part 1 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript is kept separately; the public companion is intended to contain only research code, generated results and figures. The primary method is from Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. This is an independent illustrative experiment, not a replication of the authors' QMNIST results.

## Question and data

Does the covariance contribution to a ridge-regularised RBF LGT flow improve the empirical energy discrepancy compared with a projected mean-only kernel flow in a controlled multimodal setting? The target is a synthetic four-component bivariate Gaussian mixture, fully defined in `experiment.py`. No external data or credentials are required. No registry or hosted analytical platform dependency is applicable. The training, validation and test samples are independently generated for each of three seeds (11, 23 and 37), and each contains 600 draws. A moment-matched Gaussian is the source. Independent source draws are used for fitting, validation and test generation. The paper's published benchmark results are cited directly in the manuscript and are not represented as replicated evidence.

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

## Files

- `experiment.py`: synthetic data, kernel matrices, Bures map, stored fields, fit and generation, validation protocol, numerical results and two empirical figures.
- `tests/test_experiment.py`: kernel, matrix roots, identical-distribution and descent tests.
- `figures_geometry.py`: original explanatory illustrations.
- `output.txt`: results for each seed and aggregate means.
- `figures/`: four original PNG figures, generated from the scripts.

All figures are original and the explanatory diagrams are schematics, not empirical plots. The source paper is not redistributed.
