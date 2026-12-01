# Design of the simulation study (written before the first run)

This file fixes the question, the hypotheses, the design and the performance measures before any result was computed. It was committed together with the code and the tests and before `output.txt`; the git history of this folder shows the order. Anything decided after seeing results is listed at the end under "Changes after the first run".

The structure follows ADEMP (Morris, White and Crowther 2019, *Statistics in Medicine* 38(11), 2074–2102, doi:10.1002/sim.8086): aims, data-generating mechanisms, estimands, methods, performance measures.

## Question

How does a structural break change the reliability of commonly used one-step forecasting methods?

"Reliability" is split into three questions, because a method can pass one and fail another:

1. **Accuracy.** How much larger is each method's expected squared forecast error than that of the infeasible forecast that knows the process?
2. **Selection.** If an analyst picks the method with the lowest error in one 60-step backtest, how often is that the method that is best on average for the process that generated the data, and what does the choice cost?
3. **Calibration.** Do the methods' nominal 90% prediction intervals contain 90% of the outcomes?

## Competing hypotheses and what each predicts

- **H1, "a break is just more noise".** A break raises every method's error by about the same proportion, so the ranking found in a stable world survives. Predicts: the same method has the lowest relative MSFE with and without a break.
- **H2, "adaptivity always wins".** Once there is a break, the adaptive methods (naive, rolling-window AR, exponential smoothing) beat the methods that use the whole history. Predicts: an adaptive method is best in every break scenario.
- **H3, "it is a bias–variance trade-off".** Old data add bias after a break and remove variance. Which method wins depends on the size of the break relative to the noise and on how much post-break data exist. Predicts: the expanding window still wins for small or old breaks; adaptive methods win for large recent breaks; the ordering changes with the size and the date, not with the mere presence of a break.
- **H4, "detect, then truncate".** A break test followed by estimation on post-break data recovers most of the loss. Predicts: the break-test method is close to the best method when the break is large and old enough to be located, and no better than the expanding window when it is small or recent, because with 15% trimming a break in the last 15% of the sample cannot be located at all.

The hypotheses are not mutually exclusive (H3 and H4 can both hold); H1 and H2 contradict H3.

## Data-generating mechanisms

An AR(1) process around a level:

    y_t = mu_t + u_t,   u_t = phi_t u_{t-1} + sigma_t e_t,   e_t iid with mean 0 and variance 1.

Before the break mu = 0, phi = 0.6, sigma = 1. Each replication has 301 observations (indices 0 to 300), preceded by 200 discarded burn-in steps under the pre-break regime.

Main scenarios (phi = 0.6, Gaussian e):

- no break;
- level shift of size delta = 0.5, 1 or 2 (in units of the innovation standard deviation) at tau = 120 (old: 120 observations before the first forecast origin), 220 (recent: 20 before) or 270 (inside the evaluation window, after 29 of the 60 targets);
- innovation standard deviation from 1 to 2 at tau = 220 and at tau = 270;
- persistence from 0.6 to 0.9 at tau = 220.

tau is the index of the first observation of the new regime.

Robustness variants, each run on four scenarios (no break; level shift of 1 at 220; level shift of 1 at 270; variance break at 220): phi = 0.3; phi = 0.9; Student-t innovations with 5 degrees of freedom scaled to unit variance; rolling window of 20 and of 80 instead of 40.

Replications: 2,000 per scenario. Seeds: one `SeedSequence` per (variant, scenario) from the master seed 20261201.

## Estimands and evaluation

Forecast origins t = 240, ..., 299; one-step forecasts of y_{t+1}, so 60 forecasts per replication. Every method is re-estimated at every origin using data up to t only.

- **Relative MSFE**: the mean squared error of a method over all replications and targets, divided by the same quantity for the oracle, mu_{t+1} + phi_{t+1}(y_t - mu_t). Reported for all targets and, for breaks inside the window, for the targets at or after the break. Uncertainty: 95% percentile bootstrap over replications (2,000 resamples).
- **Win share**: the share of replications in which a method has the lowest MSFE over the 60 targets (exact ties split equally). **Population best**: the method with the lowest relative MSFE in the scenario. **Selection regret**: the expected relative MSFE of the method a single backtest picks, minus that of the population best.
- **Coverage**: the share of targets inside the nominal 90% interval, forecast ± 1.645 times the method's in-sample standard deviation of one-step errors (plug-in intervals; parameter uncertainty ignored, as in common practice).
- **Mechanism diagnostics**: mean error (bias) at post-break targets; the slope of the expanding-window AR(1) at the first origin; the rejection rate of the break test and the error of its estimated break date.

## Methods

1. **Naive**: y_t.
2. **Historical mean**: mean of y_0, ..., y_t.
3. **AR(1), expanding window**: OLS of y_s on (1, y_{s-1}) for s = 1, ..., t.
4. **AR(1), rolling window**: the same on the last 40 regression observations.
5. **Simple exponential smoothing**: level started at y_0; smoothing constant chosen at each origin from 0.02, 0.04, ..., 0.98 by the in-sample sum of squared one-step errors.
6. **AR(1) after a break test**: sup-F test (Andrews 1993) for a break in intercept and slope, 15% trimming; if the statistic exceeds the 5% critical value, the AR(1) is estimated on the observations after the estimated break date, otherwise on all of them. The critical value is the 95th percentile of the statistic in 5,000 no-break replications with 240 regression observations (same seed scheme, variant index 99).

## What would count against the conclusions

- If the no-break relative MSFEs of the naive forecast and the historical mean differ from their theoretical values (2/(1+phi) = 1.25 and 1/(1-phi^2) = 1.5625, up to estimation error), the simulation or the evaluation is wrong and nothing else is reported.
- If the break test rejects in clearly more or less than 5% of no-break replications at the first origin, its critical value is wrong.
- Monte Carlo error: with 2,000 replications, differences in relative MSFE smaller than the bootstrap intervals are not interpreted.

## Changes after the first run

Made after reading the first `output.txt`; none changes a number that was already computed.

1. **Added**: a Diebold–Mariano test (Diebold and Mariano 1995) of equal squared-error loss between the rolling and the expanding AR(1), per replication (section 7b of the output). Reason: the first run showed that a single 60-step backtest often ranks the two methods against their expected order, and the natural follow-up is whether a standard test on that backtest could tell them apart.
2. **Changed (presentation only)**: the one-replication leaderboard (section 7) sorts ties in the fixed method order and reports whether the break test fired. Reason: in replication 0 the break-test forecasts are identical to the expanding-window forecasts, and an unstable sort printed them in arbitrary order. Replication 0 of the recent level shift of 1 was fixed in the code before the first run and was not changed.
