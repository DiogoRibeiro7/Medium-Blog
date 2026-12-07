# Credit risk and lending-cost sensitivity

## Research question and evidence

What risk and cost assumptions could make the published 2019 chattel coupon
of 8.6% generate the same expected lender-side NPV as the published
manufactured-home mortgage coupon of 4.9%? These are the market-wide medians
in [CFPB (2021), Table 6](../published-benchmarks/README.md), **not rates
charged specifically by Clayton**. The CFPB's [report landing page](https://www.consumerfinance.gov/data-research/research-reports/manufactured-housing-finance-new-insights-hmda/)
documents differences in security, pricing, refinancing and concentration.
[Fitch's 2025 manufactured housing RMBS commentary](https://www.fitchratings.com/research/structured-finance/fitch-takes-various-actions-on-four-manufactured-housing-us-rmbs-transactions-resolves-uco-21-11-2025)
also identifies collateral, credit history, loan terms and recovery as relevant
risk factors. Neither source supplies a matched contemporaneous loan-level
loss and cost dataset here. No Fitch data were acquired or copied; no parameter
in this exercise is calibrated from that commentary.

**Every risk, cost and yield parameter in assumptions.json is hypothetical.**
The published coupon benchmarks are the only observed numerical inputs.
The assumed $60,000 principal and 20-year term are held fixed, as in the
previous benchmark analysis; they are not the median joint borrower.
The reference mortgage assumes 1% annual conditional PD, 20% LGD, 5% annual
conditional prepayment probability, 3.5% nominal required yield, $120 annual
servicing and $1,000 upfront cost. The chattel grid varies annual conditional
PD (1–10%), LGD (20–80%) and incremental required yield (0, 1, 2 percentage
points); it uses $240 annual servicing and the same upfront cost and
prepayment probability. These are exploratory grid choices, not a plausible
range inferred from the data, a prior distribution or a confidence interval.
The equal-NPV solver searches the entire [0,1] PD interval; a root outside
the displayed PD grid is still a model scenario. No scenario probability
or average across grid cells is justified.

## Cash-flow model

For principal P, term N months and monthly coupon c, use the standard
fully amortizing instalment. Let B_t denote opening principal in month t
for a loan that is still active, and S_t its probability of remaining
active at the beginning of that month. Convert each conditional annual
probability a into monthly probability 1-(1-a)^(1/12).
For default probability q and prepayment probability p conditional on
no default in the month:

    default mass = S_t * q
    prepayment mass = S_t * (1-q) * p
    scheduled payment mass = S_t * (1-q) * (1-p)

A default pays immediate recovery (1-LGD) times opening principal; prepayment
returns opening principal; other loans make the scheduled payment. All
active loans incur monthly servicing cost. Discount these expected cash
flows at nominal annual required yield divided by 12, and subtract the
initial advance and upfront cost. Update balance by contractual amortization
and survival by the scheduled payment mass; the last surviving mass matures.
Probability mass must close. This deliberately simple competing-risk model
does not include exit-month accrued interest, recovery lag, changing
hazards, borrower selection, guarantees, tax, capital dynamics, transaction
fees or other costs. LGD refers to opening principal and recovery is net of
loss in this scenario; do not add the reported discounted credit-loss
component to NPV again, since reduced recovery is already reflected.

Annual conditional PD here is the annual default probability in the absence
of competing prepayment and maturity, not an unconditional portfolio
default rate. Report implied lifetime default incidence with prepayment
and amortization for interpretability. In particular **application denial
rates are never used as default probabilities**, and refinance origination
shares are never used to calibrate prepayment. Required yield is a
risk/capital/funding/liquidity hurdle assumption, not an observed cost
of funds. Combining it with expected losses assumes the hurdle is for
the remaining return requirements after explicit expected losses; do not
double-count a separately estimated credit spread as the hurdle.

The inverse problem solves NPV_chattel(PD, LGD, hurdle, costs) =
NPV_mortgage(reference assumptions). Equal NPV in the same fixed-size
loan is a scenario comparison, not a zero-profit rate, actual profit,
fair-pricing criterion, causal estimate or legal assessment. A positive
difference is not evidence that the lender earns economic rent; missing
costs, funding arrangements, selection and other structural differences
could change it. A negative difference does not establish a lender loss.
We use a 101-point monotonicity check followed by bisection and a
numerical closure check; this is a numerical guard rather than a general
proof of monotonicity. The solver explicitly labels cases without an
interior equality. The sensitivity table changes one input at a time
from the reference chattel assumptions; it is not a joint uncertainty
analysis.

## Reproduce

From the project directory:

```bash
python -m pip install -r requirements.txt
python credit_cost_frontier.py --check --figures figures/credit-cost-frontier
python -m unittest discover -s tests -v
```

All calculations are offline and deterministic; figures use the pinned
matplotlib dependency and BOOKFIG_MEDIA=print supports 117 mm PDF output.
The committed results include the mortgage reference NPV, 12 break-even
combinations, 60 grid cells and seven sensitivity scenarios. CI independently
recomputes the numbers and uploads the two figures. Figure generation is
separate from actual HMDA acquisition. The live microdata pilot remains
blocked and has not produced estimates. The article should label these
figures "Illustrative scenarios" and place them alongside, not in place of,
the descriptive evidence.

## What empirical evidence would identify the model?

Matched longitudinal loans with originations, balance paths, defaults,
prepayments, net recoveries and dates; loan and lender funding arrangements,
guarantees and servicing/origination cost allocation; matching borrower
and collateral risk; and a defensible capital hurdle. Loan-level HMDA
alone would still lack these performance and cost measures. Even with
that evidence, a residual pricing difference would require careful
identification before interpreting it as market power or misconduct.
