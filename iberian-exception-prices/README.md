# Synthetic control on the Iberian exception: Spain's wholesale price under the 2022-2023 gas price cap

Companion code for Part 14 of the energy-methods series: what synthetic control, difference in differences and synthetic difference in differences say about the "Iberian exception". Spain's Real Decreto-ley 10/2022 of 13 May 2022, with a matching Portuguese decree-law, set a reference price for the gas burnt by Iberian power plants and paid those plants the difference with the market price of gas, so that their bids, and the day-ahead price they set, fell. The European Commission authorised it on 8 June 2022 (case SA.102454), the first day of delivery under it was 15 June 2022, and a later decree (Real Decreto-ley 3/2023 of 28 March 2023) extended it to 31 December 2023. The reference price was 40 EUR/MWh for six months and then rose each month, to 55 EUR/MWh in March 2023 and 65 EUR/MWh in December 2023. Consumers paid for the subsidy through an adjustment cost per MWh on top of the day-ahead price, from which energy covered by some earlier fixed-price contracts was exempt.

Spain is the treated unit, other European day-ahead prices are the donors, and the question is how far the mechanism moved Spain's wholesale price, with and without the cost consumers paid for it.

## What it finds

All numbers are from `output.txt`. Effects are average gaps in log points, shown as percentage changes.

- **When it bound.** The CNMC's components of the final price show a positive adjustment cost in every month from June 2022 to January 2023 (peak 76.6 EUR/MWh in August 2022), -0.63 EUR/MWh in February 2023 and zero from March to December 2023. The analysis therefore splits the post-period into a binding period (July 2022 to January 2023) and a slack period (February to December 2023), with June 2022 as a transition month.
- **Three weightings of 22 donors.** In the binding period, Spain's day-ahead price is 53.3% (difference in differences), 54.4% (synthetic control) and 54.9% (synthetic difference in differences) below its counterfactual. The synthetic control puts weight on Italy (0.63), Greece (0.2), Belgium (0.11) and Ireland (0.067). In euros, Spain averaged 121 EUR/MWh against 276 EUR/MWh for synthetic Spain.
- **Inference by placebo.** Refitting the synthetic control with each donor as if treated, Spain ranks first of 23 units by the post/pre error ratio and by the size of the effect in the binding period (p 0.0435, the smallest a placebo test with 23 units allows). Spain's gap is the most negative of the 23 in six of the seven binding months (Poland's is in October 2022).
- **The slack period.** From February to December 2023 the gap is -10.7% to -20.1% depending on the estimator, and Spain ranks fifth of 23 by the error ratio (p 0.217) and has a p of 0.13 by the size of the effect. The donors' own placebo effects in that window run from -22.3% to 29.2%. The gap shrinks when the cost does, but does not reach zero.
- **Price plus the cost.** Adding the CNMC's adjustment cost per MWh (averaged over all consumers) back to Spain's price, the binding-period gap is -41.8% to -43.6% (156 EUR/MWh against 276 EUR/MWh). With the hourly cost paid by non-exempt energy, which was 1.2 to 2.7 times the all-consumer average, it is -31.4% to -33.6%.
- **Robustness.** Adding France to the pool, starting the pre-period in 2015 (19 donors) or in 2021, and treating Portugal instead of Spain all give binding-period gaps from -52.9% to -57.6%. Leaving out each weighted donor gives -52.1% to -55.7%. A fake start in June 2021, before the mechanism, gives 17.1% (difference in differences), 8.75% (synthetic control) and 3.9% (synthetic difference in differences).
- **Daily check.** The daily log gap between Spain and its synthetic control (same weights) falls by 0.689 log points (-49.8%) from the 14 days before 15 June 2022 to the 16 days after. The same change computed at every day of the pre-period is as large in 18 of 1,218 days (share 0.0148), all in January and February 2021.
- **Gas, trade and demand.** From July 2022 to January 2023, against the same months a year earlier, Spain's gas-fired generation rose 4.58% while the donors' fell 11%. Spain's net imports went from -1.98 TWh to -12.3 TWh (net exports rose), and France went from net exports of 20.3 TWh to net imports of 12.7 TWh as its nuclear output fell from 214 TWh to 155 TWh.
- **Two sources agree.** Ember's monthly price for Spain and the CNMC's day-ahead component differ by 0.143 EUR/MWh on average in 2022-2023 (correlation 0.9997).

Limitations: one treated market (Spain and Portugal move together), so placebo p-values cannot go below one over 23. The pre-period fit is loose for monthly prices (pre-period RMSPE 0.119 log points for the synthetic control, with February 2021 at -41.1%), and the fake start in June 2021 gives gaps of up to 17.1%, so gaps of that size are within the noise of the method. The slack-period gap may reflect Spain's growth in solar (30.4 TWh to 42.3 TWh, February to December, year on year) as much as any leftover effect of the mechanism. The price plus cost adds an all-consumer or non-exempt average to Ember's monthly price, which weights hours by load, while the non-exempt cost is a simple mean of the published hours, and the non-exempt hourly file has no values for nine days of October 2022. The donors had their own emergency measures in 2022-2023, which become part of the counterfactual. Effects on France through exports are not estimated: France is only left out of the pool.

## Method

- **Outcome.** Log of the monthly average day-ahead price by country (Ember, from ENTSO-E, hours weighted by load). A second outcome adds the mechanism's cost per MWh to Spain's price from June 2022: the CNMC's "Mecanismo ajuste coste producción" component of the final price for all consumers, and the hourly unit cost borne by non-exempt energy, averaged by month.
- **Periods.** Pre-period January 2019 to May 2022 (41 months), June 2022 left out, binding period July 2022 to January 2023, slack period February to December 2023. The binding months are the months after June 2022 with an adjustment cost above 1 EUR/MWh in the CNMC files, and `iberian_numbers.py` stops if that ever disagrees with the periods coded in `analysis.py`.
- **Donors.** EU member states and Norway with a complete monthly price from 2019 to 2023: Austria, Belgium, Bulgaria, Croatia, Czechia, Denmark, Estonia, Finland, Germany, Greece, Hungary, Ireland, Italy, Latvia, Lithuania, Netherlands, Poland, Romania, Slovakia, Slovenia, Sweden and Norway. Left out: Portugal (in the same market and under the same mechanism), France (Spain's main export market) and Luxembourg (the same bidding zone as Germany, with an identical price).
- **Estimators** (`methods.py`, as in the carbon-pricing companion). Difference in differences: equal donor weights plus a level shift. Synthetic control: non-negative donor weights summing to one with a free intercept. Synthetic difference in differences (Arkhangelsky et al. 2021): unit weights with a ridge penalty and an intercept, time weights over the pre-period months. All solved deterministically (SLSQP from uniform weights).
- **Inference and checks.** In-space placebos ranked by the post/pre RMSPE ratio and by the size of the effect, separately for the binding, slack and whole post-periods. Leave-one-out, other pre-periods, France in the pool, Portugal as the treated unit, an in-time placebo with a fake start in June 2021, and a daily check around 15 June 2022 with the same change computed at every pre-period day.
- **Mechanism.** Gas, hydro, wind, solar and nuclear generation, net imports and demand from Ember's monthly electricity data, for Spain, Portugal, France and the donors, against the same months a year earlier.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # estimators, CNMC readers and design on synthetic data
python fetch.py                             # download and verify the seven pinned files (44 MB)
python iberian_numbers.py > output.txt      # every number in the article, a few seconds
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. Fitted quantities are rounded to three significant digits. `python fetch.py --upstream` also downloads each file from its provider and reports whether it has been revised since it was pinned. The workflow `.github/workflows/iberian-exception-prices.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Data

Pinned by URL, size and SHA-256 in [`../data_sources/iberian-exception-prices.json`](../data_sources/iberian-exception-prices.json), with the source records in the [data registry](https://github.com/DiogoRibeiro7/data). Nothing is committed here.

- **Ember, European wholesale electricity price data**: daily and monthly day-ahead prices by country, release of 7 December 2026, CC BY 4.0, read from the copies stored by the registry because Ember replaces the files every month (registry dataset `ember-european-wholesale-prices-2026-12-08`).
- **Ember, monthly electricity data**: generation by source, net imports and demand, global release of 7 December 2026, CC BY 4.0, read from the registry copy (registry dataset `ember-monthly-electricity-data-2026-12-08`).
- **CNMC, precio final de la energía**: the definitive monthly components of the final price in Spain for 2022 and 2023 (`Definitivos_2022.zip`, `Definitivos_2023.zip`), and the hourly unit cost of the adjustment mechanism borne by non-exempt energy (15 June 2022 to 31 January 2023). The registry records them as an external source (`cnmc-precio-final-energia`) without storing copies, because the CNMC states no reuse licence for them, so `fetch.py` downloads them from the CNMC on each run.

## Files

- **`fetch.py`**: download, verification and the upstream comparison.
- **`data.py`**: the readers (Ember CSV files, the nested CNMC archives and their semicolon and tab-separated text files).
- **`methods.py`**: the three estimators, placebos and leave-one-out.
- **`analysis.py`**: the design, donor pool and periods, the price plus cost, the daily check and the generation comparisons, shared by the numbers and the figures.
- **`iberian_numbers.py`**: every number in the article, in order.
- **`figures.py`**: three figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 20 checks: simplex weights and the profiled intercept, the three estimators recover a known effect, a large effect ranks first among placebos, leave-one-out, the two layouts of the CNMC monthly file and the months before the mechanism, a malformed row is refused, the nested archives are walked, decimal commas in the hourly file, the periods, the donor list, the daily change and the placebo days, and the formatting.

## Licence

Code: Apache-2.0. Data: Ember (CC BY 4.0), CNMC (downloaded from the CNMC, cited, not redistributed).
