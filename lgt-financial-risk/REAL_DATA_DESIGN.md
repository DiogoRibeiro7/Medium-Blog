# Real-data validation of Part 6: frozen design

Written on 11 December 2026, before any scenario generator was fitted to these data. Before writing it I looked only at the snapshot's coverage by country. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

The synthetic benchmark drew iid losses, so it could not ask what happens when volatility changes over time. On real equity markets, does lifted Gaussian transport give better one-month portfolio VaR and ES than historical simulation and the copulas of Part 6, and does it still add anything once volatility is filtered? In the synthetic benchmark LGT-tail had a smaller absolute ES99 error than historical simulation in only 2 of 5 stress-mixture seeds.

## Data

- OECD monthly share price indices (monthly averages, 2015 = 100, without dividends) for the United States, the United Kingdom, Germany and Japan, January 1960 to December 2025, from the registry's canonical snapshot `oecd-share-prices-bond-yields-cpi`, file `raw/finmark_share.csv`, checked against its SHA-256 in `../data_sources/oecd-share-prices-lgt-financial-risk.json`. CC BY 4.0.
- Monthly loss of market j: −100 log(P_t/P_{t−1}), local currency, positive values are losses. Portfolio loss: weights 0.4, 0.3, 0.2 and 0.1 on the US, UK, German and Japanese losses, an experimental definition as in the synthetic benchmark. Monthly averages smooth the indices, so these losses are smoother than end-of-month returns.

## Rolling backtest

- Each January from 1980 to 2025, the estimation window is the previous 240 months. Settings are selected with the first 180 months as training and the last 60 as validation, using the selection rules of `experiment.py`; each model is then refitted on all 240 months with the selected settings (for the flows, the selected number of accepted steps). The forecasts cover the twelve months of that year, January 1980 to December 2025, 552 months in all.
- Unfiltered models (Gaussian, Historical, Gaussian copula, Student copula, Mean-only, LGT-energy and LGT-tail, unchanged from `experiment.py`) give one scenario set of 20,000 losses per year, so their VaR and ES are fixed for the twelve months.
- Two filtered models are added, because volatility changes over time: **FHS**, filtered historical simulation with an exponentially weighted volatility per market (λ = 0.94, losses centred on the window mean, variance started at the first twelve months of the window), which resamples standardised residual rows and rescales them by each month's volatility forecast; and **LGT-filtered**, which applies LGT-energy to the same standardised residuals and rescales its scenarios the same way. Volatility forecasts update monthly with realised losses; the fitted residual model stays fixed within the year.
- Flow settings as in `experiment.py`: 600 fitting particles, 4,096 probe particles, 48 landmarks, five bandwidth stages of six attempted steps, checkpoint by validation energy (LGT-energy, Mean-only, LGT-filtered) or by validation FZ0 tail score (LGT-tail). Seed of year y: 20261211 + y.

## Evaluation

For each model and level (95% and 99%) over the 552 months: exceedance rate, Kupiec unconditional-coverage likelihood-ratio p-value, Christoffersen independence p-value, mean FZ0 score of the realised losses (lower is better, as in `experiment.py`), and the mean ratio of realised loss to ES in exceedance months (1 if ES is right on average). Also by sub-period (1980–2002 and 2003–2025) and in the three calendar years with the largest total portfolio loss. With 552 months, about 5.5 exceedances are expected at 99%, so the 99% tests have little power. No investment recommendation.

Any deviation from this design is recorded in the README with its reason before results are reported.
