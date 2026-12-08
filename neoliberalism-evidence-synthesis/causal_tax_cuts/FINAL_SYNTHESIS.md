# Final research synthesis: major tax cuts and inequality

## What we learned

Hope and Limberg (2022), [The economic consequences of major tax cuts for the rich](https://doi.org/10.1093/ser/mwab061), report higher top income shares following major tax cuts and no statistically significant effects on economic growth or unemployment in their study design. Our independent exploratory analysis is not a replication of their estimator. We investigated the conditions under which a narrower policy-specific comparison might be defensible.

Of 30 author-coded flag-years, 20 reform onsets entered the original donor-eligible cohort. Seven have reviewed statutory or contemporaneous documentary context; none has a verified unique statute-to-composite-flag attribution. Only Finland 1986 and Germany 2008 retained exact convex support on the three pre-reform macro means through year five. Neither retained exact support when pre-reform inequality levels and slopes or annual trajectories were added, even omitting the final pre-onset outcome year.

## Approximation and prediction

Source: [successful CI run 47859192181](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47859192181), [consolidated artifact 16077397064](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47859192181/artifacts/16077397064). Panel SHA-256: `8dfcdd2bb7ea8c378436d5415a70ae0a83f8f1b431f4e46c70039bf578072321`.

All outcome RMSE values below are percentage points of the top-1% income share. Training and held-out losses refer to different fits; they must not be interpreted as a paired generalization gap.

| Case | Donor horizon | Outcome-only training RMSE | Joint fit outcome RMSE | Joint fit macro standardized RMSE | Held-out convex RMSE | Equal-weight RMSE | Persistence RMSE | Largest outcome-only weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Finland 1986 | 0 | 0.244 | 0.688 | 0.202 | 0.391 | 2.432 | 0.456 | 93.3% |
| Finland 1986 | 5 | 1.489 | 1.544 | 0.243 | 1.943 | 3.001 | 0.456 | 100% |
| Germany 2008 | 0 | 0.423 | 0.549 | 0.045 | 0.927 | 0.387 | 0.855 | 59.2% |
| Germany 2008 | 5 | 0.423 | 0.549 | 0.045 | 0.927 | 0.387 | 0.855 | 59.2% |

Only Finland at horizon zero beats both baselines descriptively. At horizon five neither does. Three chronological holdouts do not support formal inference. The donor pools condition on future outcome availability and policy exposure, so this is not prospective prediction. Outcome-only weights need not be unique. A poor fit is not a test of the null of zero causal effect.

## Post-synthesis donor-screening clarification (PR #855)

The subsequent [as-of donor validation](ASOF_DONOR_VALIDATION.md)
adds a distinct retrospective screening diagnostic: candidate donors are
chosen using only the training-window outcomes and event flags, rather than
using the original fixed h=0/h=5 pools that depended on future records.
At evaluation time it separately counts selected candidates whose held-out
outcome is unavailable. This is a **methodological extension**, not an
identified causal estimator or independent historical-vintage replication.

The historical panel and country universe still reflect today's surviving
observations; reform cases are selected retrospectively. The RMSE numbers in
the table above belong **only** to the earlier, fixed-pool study and must not
be represented as results from the new as-of method. The as-of script's
quantitative results have not been independently frozen and audited in this
synthesis, so none are asserted here. This addition does not change the
stopping decision below.

## Interpretation for publication

Tax reforms are packages, not interchangeable binary interventions. Finland's 1986 statutory corporate rate reduction coexisted with delayed cash collection adjustments and capital-gains base broadening. Germany's 2008 corporate reform preceded a separate 2009 capital-income stage and coincided with the global financial crisis. These facts complicate attribution, even with macroeconomic overlap.

The existing evidence is sufficient to explain why our proposed policy-specific synthetic controls are not defensible as causal estimates. It is not sufficient to overturn the published study or establish a universal effect of neoliberalism. Distinguish published design-limited estimates from independently measured historical patterns, and from interpretations about distribution and political economy.

## Stopping decision

No new policy-specific ATT, confidence interval or p-value is reported. Further work needs a new exposure definition and identification strategy, not another specification selected for better fit. Close the current diagnostic branch and carry its negative findings into the two editorial manuscripts. The public companion retains the code, frozen earlier results and reproducible workflow. Numerical values here are rounded from the verified consolidated artifact; the source workflow regenerates the underlying manifest.

For methods see [FINAL_FEASIBILITY.md](FINAL_FEASIBILITY.md), [CONVEX_APPROXIMATION.md](CONVEX_APPROXIMATION.md), [HELDOUT_PREFIT.md](HELDOUT_PREFIT.md), and [ASOF_DONOR_VALIDATION.md](ASOF_DONOR_VALIDATION.md).
