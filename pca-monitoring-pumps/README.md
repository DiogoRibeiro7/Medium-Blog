# Principal components, and PCA monitoring of pumps across an operating envelope

Companion code for a Medium article in two halves. The first half builds principal component analysis from the covariance matrix: the first component is the unit direction of largest projected variance, the components are the eigenvectors of the covariance matrix, and keeping k of them gives the best rank-k reconstruction. The second half uses the two monitoring statistics that follow from that reconstruction, Hotelling's T² inside the kept subspace and the squared prediction error (SPE) outside it, to watch pumps, and shows where a single PCA stops working: **when the healthy readings of a machine that runs at several speeds lie on a curved surface or in separate clusters, not in one flat subspace.**

## What it finds

All numbers below are from `output.txt`.

**A simulated fleet** of variable-speed pumps that follow the affinity laws (flow ∝ speed, head ∝ speed², power ∝ speed³), with a structural resonance in vibration near 75% speed and temperatures that follow the ambient. Two faults: bearing wear (vibration +0.08, bearing temperature +0.05) and impeller wear (flow ×0.96, head ×0.93 at the same power). Every detector is set for 1% false alarms on healthy data.
- Two components keep 96.15% of the variance; PC1 is speed (correlation 0.980), PC2 the ambient temperature (0.986).
- With k = 2, PCA flags 7.4% of bearing-wear readings and 1.3% of impeller-wear readings.
- All of its false alarms come from speeds between 0.70 and 0.80, where the resonance bends the curve away from the plane of two components.
- No k works for both faults: k = 5 is best for bearings (35.2%, impeller 10.1%), k = 6 for impellers (17.0%, bearing 11.6%).
- A model of each sensor as a function of speed and ambient temperature, with a Mahalanobis distance on its errors, flags 89.5% and 54.6%. PCA fitted separately in speed bands flags 68.8% and 4.8%; nearest neighbours 49.6% and 3.5%; kernel PCA between 1.8% and 34.7% (bearings) and 1.0% and 36.6% (impellers) over six settings; an isolation forest 2.1% and 0.9%.

**SKAB**, the Skoltech Anomaly Benchmark: eight sensors on a water-circulation testbed, once a second, in 35 runs recorded on three days at three flow levels (median 126, 77 and 32 L/min). Each detector is fitted on the healthy seconds of 34 runs and tested on the remaining run, for every run.
- 69.7% of the standardised healthy variance lies between the three operating points; the operating point explains 98.7% of the variance of the PC1 score.
- A single PCA (85% rule, as in the benchmark) flags 1.6% of normal seconds and 13.2% of anomalous seconds; at the low flow point, where 20 of the 34 runs were recorded, it flags none.
- Removing each operating point's healthy mean and spread before one Mahalanobis distance flags 61.9% of anomalous seconds (58% at the low point) and 6.5% of normal seconds; PCA fitted per operating point flags 61.9% and 6.8%.
- Refitting PCA on the first 400 seconds of each run, the benchmark's own protocol, flags 88.9% of anomalous seconds and 51.1% of normal ones.
- In the benchmark's T² + Q implementation the SPE limit is a median 2.84 times the Jackson–Mudholkar limit.

## Data

- **SKAB** v0.9 (Katser and Kozitsin 2020, doi:[10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952)), read from [waico/SKAB](https://github.com/waico/SKAB) at commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`. Licence: GPL-3.0 (the repository's licence). `fetch_data.py` downloads the 35 CSV files to `data/skab/` (not committed) and checks each against its SHA-256 in `digests.txt`. Readings are nominally one per second; every run has gaps in its timestamps (2,549 steps longer than a second, the longest 247 s), so counts of "seconds" are counts of readings.
- The data registry records the source as an external reference, `skab-skoltech-anomaly-benchmark-v0-9`, in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data).
- The pump fleet is simulated in `pca_core.py`; nothing is downloaded for it.

## Reproduce

```
python -m pip install -r requirements.txt
python fetch_data.py                       # SKAB at the pinned commit, checked against digests.txt
python -m unittest discover -s tests -v    # the methods on cases with a known answer
python pca_numbers.py > output.txt         # every number in the article; about one minute
python figures.py                          # figures/fig1 to fig7
```

The workflow `.github/workflows/pca-monitoring-pumps.yml` runs all of this and fails if `output.txt` changes.

## Files

- **`pca_core.py`**: PCA from the covariance matrix and from the SVD, the projected variance, T², SPE and their combined index, the Jackson–Mudholkar limit and the limit as SKAB's implementation computes it, the pump simulator, the detectors, and the SKAB loader.
- **`pca_numbers.py`**: all numbers, printed in order, and the arrays the figures use (in `results/`, not committed).
- **`figures.py`**: the seven figures.
- **`fetch_data.py`**, **`digests.txt`**: SKAB at a pinned commit.
