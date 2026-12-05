# Measuring the Barabási–Albert attachment rule on arXiv citations

Companion code for a Medium article that measures the preferential-attachment kernel, the rate at which a paper gains citations as a function of the citations it already has, on two arXiv citation networks, and tests the measurement on simulated networks whose rule is known. The finding: **the measured kernel is close to linear on arXiv, and the same measurement is close to linear on simulated networks with no preferential attachment at all.** A paper whose citation rate grows with its count and a paper with a fixed rate drawn from a gamma distribution are the same counting process (the Pólya–Lundberg process), so the citation history cannot tell rich-get-richer from fit-get-richer.

## What it finds

All numbers below are from `output.txt` and `polya_lundberg.txt`.

- **Two mechanisms, one process.** Over 200,000 simulated paths each, a process with fixed gamma-distributed rates and a birth process with rate (*k* + 1)/(1 + *t*) give the same count distribution (mean 4.996 and 4.991, variance 29.94 and 30.03, theory 5 and 30) and the same linear mean of future events given the count (0.836 and 0.829 at *k* = 0, 9.255 and 9.164 at *k* = 10, theory 0.833 and 9.167).
- **arXiv, the textbook measurement.** Exponent of the kernel (slope of log *A* on log(*k* + 1)): degree only 0.768 (HEP-PH) and 0.875 (HEP-TH), degree with age 1.124 and 1.093.
- **Simulations with a known rule** (ten networks each, 10,800 papers, aging exp(−age/30 months)). With degree and age the measured exponent is 0.986, 0.900, 0.968 and 0.967 for true exponents 1, 0 (gamma fitness), 0 (lognormal fitness) and 0.5 (gamma fitness).
- **Fitness and attachment fitted together.** The exponent rises with the fitness prior *s* in every scenario, and the held-out year barely chooses: at the chosen priors (medians 12, 32, 32, 16) the exponents are 0.864, 0.774, 0.846 and 0.815. On arXiv: 0.870 (*s* = 8) and 0.871 (*s* = 16).
- **Prediction of the last twelve months.** Effective number of candidate papers per citation, HEP-PH: uniform 32,303, degree 20,487, degree and age 13,769, fitness and age 15,467, all three 13,397. HEP-TH: 26,011, 15,157, 8,239, 9,863, 8,057.
- **Tail of citations received.** Power-law fit (Clauset, Shalizi and Newman 2009): exponent 3.443 above 92 citations in HEP-PH (2.02% of cited papers), 2.671 above 51 in HEP-TH (5.72%).

## Data

- **SNAP cit-HepPh and cit-HepTh** (Leskovec, Kleinberg and Faloutsos 2005), arXiv data released for the 2003 KDD Cup (Gehrke, Ginsparg and Kleinberg 2003). SNAP was not reachable from the build environment, so the files come from pinned GitHub copies, each checked against its SHA-256 in `analysis.py`: HEP-PH edges and dates from `centrality/ucpay-data` at `bea6341e126e1ec5baa21e3df871165f90c2e41e`, HEP-TH edges from `MridulS/euroscipy-networkx` at `094ff65bfdf1f51637755f57934114cd0f17d3be` with `Azzaare/multiplex-carbonara` at `c911bd08aa4120a3ebf099b03eb1fa1670a3a255` as a mirror. Downloads go to `.cache/` (not committed).
- **Months come from the arXiv identifiers** (YYMMNNN, leading zeros lost in SNAP's integers). For HEP-PH they match the SNAP dates file for 98.84% of dated papers. The files called `cit-HepTh-dates.txt` in circulation are the HEP-PH dates file, so they are not used for HEP-TH.
- SNAP states no licence for these files. The data registry records them as external references `snap-cit-hepph` and `snap-cit-hepth` in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), with redistribution unresolved and no bytes stored.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v       # identifiers, histories, fits, the tail fit, pinned downloads
python polya_lundberg.py > polya_lundberg.txt # Figure 1, under a second
python analysis.py > output.txt               # everything else; about 6 minutes on 2 cores
python figures.py                             # figures/fig1 to fig7, from results/
python analysis.py --quick                    # small simulations and a short real-data run, writes results/quick/
```

`analysis.py --workers N` sets the number of processes; results do not depend on it. The workflow `.github/workflows/preferential-attachment-citations.yml` runs the tests, reruns both scripts and fails if either output changes, then draws every figure.

## Design

- **Model.** Each citation made in month *t* is a draw among the papers submitted before *t*, with probability proportional to *A*(*k*) *R*(*a*) *η*, where *k* is the citations received before *t*, *a* the age in months and *η* the paper's fitness. *A* has 24 degree bins, *R* 24 age bins, *η* one value per paper with a Gamma(*s*, *s*) prior. Fitted by minorize–maximize (each block update raises the penalised likelihood).
- **Models compared.** Uniform, degree, degree and age, fitness and age, degree, fitness and age.
- **Held-out test.** Fit on all but the last twelve months, score the log-probability of each citation in those months with the actual degrees and ages; fitness enters as its posterior mean, 1 for unseen papers. The prior *s* (2 to 256) is chosen on this score, then the model is refitted on all months.
- **Exponent.** Weighted least squares of log *A* on log(*k* + 1) over bins with *k* ≥ 1 and at least 100 citations.
- **Simulations.** 120 months, 60 to 120 new papers a month, Poisson(10) references, target probability proportional to (*k* + 1)^*α* *η* exp(−age/30). Scenarios: *α* = 1 without fitness, *α* = 0 with Gamma(1, 1) fitness, *α* = 0 with lognormal fitness (log-sd 1), *α* = 0.5 with Gamma(2, 2) fitness. Seeds from `SeedSequence([20261206, scenario, network])`.

## Files

- **`analysis.py`**: downloads and checks, identifier months, network histories, the simulator, the model and its fit, the held-out comparison, the tail fit and the report.
- **`polya_lundberg.py`**: the contagion and heterogeneity processes of Figure 1, against their closed forms.
- **`figures.py`**: the seven figures.
- **`tests/test_analysis.py`**: identifier months, the risk set of a toy network, the uniform model's score, half-open bins, fitness means, recovery of linear and flat kernels without fitness, monotone likelihood, the prior check, the tail exponent on a Pareto sample and the digest check.
- **`output.txt`**, **`polya_lundberg.txt`**: the printed reports.
