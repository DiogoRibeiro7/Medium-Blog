# Final feasibility assessment of the two documented tax reforms

Following PRs #768–#777, consolidate exact support, minimum convex
approximation error and conditional chronological prediction without
introducing a new model or post-treatment effect estimate.

The frozen [outcome hull results](results/OUTCOME_HULL_RESULTS_2026-11-24.md)
show that the original two candidates lose exact joint interpolation
when inequality features enter the design. Approximate fit and held-out
prediction provide additional descriptive evidence, but neither proves
exchangeability or identifies a policy-specific effect. The numerical
approximation and prediction artifacts must be regenerated if expired;
no unverified numerical values are reproduced here.

The new workflow joins same-panel live artifacts and records their
SHA-256 hashes, reports both fit specifications and compares held-out
RMSE against both baselines. Strictly lower RMSE than both baselines
is descriptive, not a significance test or an acceptance threshold.
No causal estimate is authorized for either case under the current
design. This conclusion concerns this design, not all possible designs
or the validity of the original Hope–Limberg research.

Further causal estimation would require independently defined taxpayer
exposure and anticipation timing, appropriate controls, a justified
fit criterion and a design that addresses future donor selection.
The appropriate next editorial step is to present these limitations
and negative identification findings alongside the published evidence,
rather than continue adding diagnostics without a new identification
strategy.

## Completed empirical assessment

See [FINAL_SYNTHESIS.md](FINAL_SYNTHESIS.md) for verified rounded numerical findings and the final stopping decision.
