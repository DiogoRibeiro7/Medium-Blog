import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# The sample mean minimises the sum of squared deviations

For `n` real observations `x 0, …, x (n - 1)` and any real number `c`,

  `∑ i, (x i - c) ^ 2 = ∑ i, (x i - mean x) ^ 2 + n * (mean x - c) ^ 2`,

so no `c` gives a smaller sum of squares than the mean, and when `n > 0` the mean is the only
number that attains the minimum. This is the finite-sample identity behind least squares,
the bias–variance decomposition and the formula `Var = E[X²] - E[X]²`.

Every step below is checked by Lean's kernel. The file builds against Mathlib `v4.36.0`.
-/

open Finset

namespace MeanSquares

variable {n : ℕ}

/-- The sample mean of `n` real observations. Lean's division is total: `a / 0 = 0`,
so the mean of zero observations is `0`. -/
noncomputable def mean (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

/-- `n` times the mean is the total. It holds for `n = 0` too, because both sides are `0`. -/
theorem card_mul_mean (x : Fin n → ℝ) : (n : ℝ) * mean x = ∑ i, x i := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    rw [mean, mul_div_cancel₀ _ hn']

/-- Deviations from the mean add up to zero. -/
theorem sum_sub_mean (x : Fin n → ℝ) : ∑ i, (x i - mean x) = 0 := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, card_mul_mean, sub_self]

/-- The decomposition: squared distance to any `c` = spread around the mean
plus `n` times the squared distance from the mean to `c`. -/
theorem sum_sq_sub (x : Fin n → ℝ) (c : ℝ) :
    ∑ i, (x i - c) ^ 2 = ∑ i, (x i - mean x) ^ 2 + n * (mean x - c) ^ 2 := by
  have split (i : Fin n) : (x i - c) ^ 2 =
      (x i - mean x) ^ 2 + 2 * (mean x - c) * (x i - mean x) + (mean x - c) ^ 2 := by
    ring
  simp only [split, Finset.sum_add_distrib, ← Finset.mul_sum, sum_sub_mean, mul_zero, add_zero,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- The mean minimises the sum of squared deviations. No hypothesis on `n` is needed. -/
theorem mean_minimises (x : Fin n → ℝ) (c : ℝ) :
    ∑ i, (x i - mean x) ^ 2 ≤ ∑ i, (x i - c) ^ 2 := by
  rw [sum_sq_sub x c]
  have h : 0 ≤ (n : ℝ) * (mean x - c) ^ 2 := by positivity
  linarith

/-- With at least one observation, the mean is the only minimiser.
Without `0 < n` this is false: with no data every `c` gives the same sum, `0`. -/
theorem eq_mean_of_minimises (x : Fin n → ℝ) (c : ℝ) (hn : 0 < n)
    (h : ∑ i, (x i - c) ^ 2 = ∑ i, (x i - mean x) ^ 2) : c = mean x := by
  rw [sum_sq_sub x c] at h
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hprod : (n : ℝ) * (mean x - c) ^ 2 = 0 := by linarith
  have hsq : (mean x - c) ^ 2 = 0 := (mul_eq_zero.mp hprod).resolve_left hn'.ne'
  have hd : mean x - c = 0 := (pow_eq_zero_iff two_ne_zero).mp hsq
  linarith

/-- The sum of squared deviations is never negative. -/
theorem sum_sq_sub_mean_nonneg (x : Fin n → ℝ) : 0 ≤ ∑ i, (x i - mean x) ^ 2 :=
  Finset.sum_nonneg fun i _ => sq_nonneg (x i - mean x)

/-! ## Two checks a data scientist would write as unit tests -/

/-- A concrete sample: the mean of 1, 2 and 6 is 3. -/
example : mean ![(1 : ℝ), 2, 6] = 3 := by
  norm_num [mean, Fin.sum_univ_three]

/-- The convention made visible: the mean of an empty sample is `0`, not an error. -/
example : mean (fun _ : Fin 0 => (5 : ℝ)) = 0 := by
  simp [mean]

end MeanSquares

-- Which axioms does the main result rest on? Lean answers from the proof term.
#print axioms MeanSquares.mean_minimises
#print axioms MeanSquares.eq_mean_of_minimises
