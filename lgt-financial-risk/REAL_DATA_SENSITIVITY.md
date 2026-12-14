# Sensitivity of the Part 6 backtest to the EWMA constant: frozen design

Written on 14 December 2026, before the backtest was run with the constant below. The real-data validation (`REAL_DATA_DESIGN.md`, results at tag `lgt-financial-risk-v2`) fixed the exponentially weighted volatility constant at λ = 0.94, which is the RiskMetrics value for daily data. The RiskMetrics Technical Document (J.P. Morgan/Reuters, fourth edition, 1996) recommends 0.97 for monthly data. The published results are kept; this is a sensitivity analysis, not a replacement.

## Question

Do the conclusions about the two volatility-filtered models change with λ = 0.97: FHS's breach count and independence test, LGT-filtered's position against FHS and historical simulation, and the stress-year breaches?

## Design

`real_sensitivity.py` imports `real_data.py`, sets `LAMBDA = 0.97` and runs the same backtest: every model, window, selection rule, seed and evaluation unchanged. Only FHS and LGT-filtered use the constant. The seven unfiltered models must reproduce the λ = 0.94 tables exactly, which checks that nothing else changed. The script writes `real-sensitivity.tsv` with the rows of FHS and LGT-filtered at both constants (the λ = 0.94 rows read from `real-results.tsv`) and prints the comparison.

Any deviation from this design is recorded in the README with its reason before results are reported.
