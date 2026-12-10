import Mathlib.Probability.Moments.Variance

/-!
# The same ideas in Mathlib's general setting

Mathlib defines the variance of a real random variable `X` on a measure space `(Ω, μ)`
through the Lebesgue integral, and sets it to `0` when the variance is infinite.
The `#check` commands print the exact statements, hypotheses included.
-/

open MeasureTheory ProbabilityTheory

-- No hypotheses at all: the convention "infinite variance is reported as 0" makes it true.
#check @ProbabilityTheory.variance_nonneg

-- `Var[X] = E[X²] - E[X]²` needs a probability measure and a square-integrable `X`.
#check @ProbabilityTheory.variance_eq_sub

-- Chebyshev's inequality, with its hypotheses.
#check @ProbabilityTheory.meas_ge_le_variance_div_sq

/-- The hypotheses are not decoration: on a probability space, for a square-integrable `X`,
the variance is at most the second moment. -/
example {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {X : Ω → ℝ}
    (hX : MemLp X 2 μ) : variance X μ ≤ μ[X ^ 2] :=
  variance_le_expectation_sq hX.aestronglyMeasurable
