# Retrospective as-of donor screening

This stage addresses a specific weakness of [HELDOUT_PREFIT.md](HELDOUT_PREFIT.md):
its h=0 and h=5 donor pools were constructed with post-reform outcome
availability and future donor reforms. Their chronological validation cannot
be interpreted as having selected donors at the historical training cutoff.

The new `asof_donor_validation.py` is a *separate* diagnostic. For Finland
1986 and Germany 2008, it uses the same three expanding pre-reform holdouts
(t-3, t-2, t-1). At each holdout it selects candidates from the recorded
country universe using **only training-window observations**: complete income
share values and the same observed tax-cut flag history through the year
before the holdout. It does not consult the h=5 donor list or any reform
record after the cutoff to decide eligibility.

Predictions are evaluated only for selected donors whose held-out outcome is
observed. It reports separately the as-of count, scored count and missing
holdout outcome count. Conditional scoring can still be biased when donor
outcomes are missing. The same outcome-weight optimization, equal-weight
benchmark and treated persistence comparator are retained.

**Not a historical live forecast.** The country universe and historical
records are taken from the present WID/author panel; data publication vintages
and subsequent revisions are unknown. Case selection is still retrospective.
The audit does not establish a policy-specific effect, a reliable acceptance
threshold, or an identified counterfactual. No post-reform outcome contrast
is computed. The original published donor diagnostic is left unchanged for
comparison rather than silently replaced.

Run inside `neoliberalism-evidence-synthesis` with the existing joined panel:

```bash
python -m causal_tax_cuts.asof_donor_validation \
  --panel PATH/TO/joined_panel.csv \
  --output-dir PATH/TO/asof-validation
python -m unittest discover -s causal_tax_cuts/tests
```

The next step, before substantive policy-specific causal modelling, is to
obtain true observation-vintage information, define exposure to each tax
instrument, address coincident reforms and anticipation, and justify the
design's identification assumptions. No fabricated empirical summary is
included here; run the module against the official reconstructed panel.
