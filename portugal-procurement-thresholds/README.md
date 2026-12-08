# Portuguese direct awards: thresholds, repeat suppliers and what a bid is worth

Companion code for Part 2 of the series *Public Investment, Debt and the Rules*. It reads every public contract that IMPIC publishes from Portal BASE (2,305,354 contracts signed from 2012 to 29 November 2026) and asks where direct awards concentrate and what competition is worth in price.

## Questions and methods

1. **Bunching at the direct-award limit.** On 1 January 2018 the limit for a direct award chosen by value fell from EUR 75,000 to EUR 20,000 for goods and services and from EUR 150,000 to EUR 30,000 for works. The regime field of each contract says which code governed it, so the contracts of the old code give the price shape the new limits disturbed. `bunching.against_reference` scales the old shape to the new count in a band neither regime's limits touch (EUR 5,000-15,000) and compares counts band by band, with a Poisson bootstrap; `bunching.estimate` is the local polynomial estimator for notches (Kleven and Waseem 2013), with round-number dummies, used as a robustness check.
2. **Who bunches.** The same comparison by type of buyer, with municipalities split by population (INE, 2023).
3. **Repeat suppliers.** `repetition.cap_flags` checks the cumulative cap of article 113(2) of the code: a firm may not be invited to a value-based direct award once the same buyer has given it, in the current and two previous years, value-based direct awards of the same type adding up to the limit. "Same type" is proxied by the first 2-5 CPV digits. `repetition.repetition_vs_market` compares how often a buyer returns to a supplier with how often it would if it chose the way other buyers in the same CPV division and district do.
4. **What a bid is worth.** `prices.fit` regresses the log of contract price over base price on dummies for the number of proposals, absorbing buyer and CPV-division x year fixed effects, with errors clustered by buyer (single-lot competitive procedures under the 2018 code).
5. **Direct awards outside the limits** (material criteria, articles 24-27) and **PPPs** recorded off the government balance sheet across the EU (Eurostat gov_cl_ppp).

## Data

No data are committed here. `fetch.py` resolves three pinned datasets through the shared cache from the registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), each checked by size and SHA-256 against the contracts in `../data_sources/`:

* `portal-base-contracts-extract-2026-11-29`: a pseudonymised extract of the IMPIC files of 29 November 2026 (one gzipped CSV per year, 42 columns). Suppliers are integer codes; no supplier, bidder or invited-firm name and no free text. The raw files are identified in the registry by URL, size, SHA-1 and SHA-256.
* `ine-portugal-municipal-population-2023`: INE indicator 0008273, resident population by municipality, 2023.
* `eurostat-government-ppp-off-balance-2026-12-01`: Eurostat gov_cl_ppp, EU27, 2010-2024.

## Files

* `regimes.py`: value thresholds of the 2008, 2018 and 2026 codes.
* `parse.py`: field parsers (procedure, contract family, CPV, place, tax-number kinds).
* `panel.py`: reads the inputs; classifies legal basis, buyer type, regime; matches municipalities to INE.
* `bunching.py`, `repetition.py`, `prices.py`: the estimators, each tested on synthetic data in `tests/`.
* `analysis.py`: prints every number of the article (`output.txt` is the reference) and writes `results/results.json`.
* `figures.py`: the seven figures in `publication_figures/`.

## Reproduce

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```bash
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned inputs in their original data paths
python -m unittest discover -s tests
python analysis.py > output.txt   # about two minutes; must match the committed file
python figures.py
```

The workflow `.github/workflows/portugal-procurement-thresholds.yml` runs the same steps on every change and fails if `output.txt` differs.

## Main results

* Goods and services: the ratio of contracts in the EUR 500 below EUR 20,000 to the EUR 500 above was 0.78-0.87 every year from 2012 to 2017 and 4.49-5.11 every year from 2019 to 2025. Against the 2012-2017 price shape, the 2018 code has 3.3 times as many contracts between EUR 19,000 and 20,000 (+36,290) and 23% fewer between EUR 20,000 and 25,000.
* The pile-up appears in every type of buyer; it is weakest in health bodies (1.7) and strongest in large municipalities and municipal companies (5.5-5.6). Parishes buy 37% of their goods and services by value-based direct award.
* 12.6% of value-based direct awards in 2020-2025 went to a firm the same buyer had already taken to the cap of article 113(2) (CPV 3 digits; 10.8%-15.6% across definitions); 27% in parishes.
* Relative to a single proposal, the price is 9% lower with three proposals and 28% lower with six or more (goods and services); prior consultations, the procedure just above direct award, record one proposal or none in 63% of cases.
* Material-criteria awards, which have no value limit, were EUR 12.5 bn in 2019-2025 against EUR 3.2 bn of value-based direct awards.
* Portugal had the largest stock of off-balance PPPs in the EU in every year from 2010 to 2024 (3.8% of GDP at the 2012 peak, 1.25% in 2024).

Diogo Ribeiro, ESMAD, Politécnico do Porto (dfr@esmad.ipp.pt).
