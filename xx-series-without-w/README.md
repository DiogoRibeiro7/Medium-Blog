# Solving xˣ = a(x − 1) without the Lambert W function

Companion code for a Medium article that answers a reader's exercise under the earlier article on xˣ = 49 (folder [`xx-equals-49/`](../xx-equals-49/)): solve

S(x) = Σ_{n ≥ 1} x^(x − n) = a  for real a.

For x > 1 the series is geometric, S(x) = xˣ/(x − 1), so the equation is xˣ = a(x − 1), or F(x) = x ln x − ln(x − 1) = ln a. Unlike xˣ = 49, it has no closed form in terms of the Lambert function. Thesis of the article: **the method outlives the name.** The fold, a global theorem for Newton's method, the behaviour of fixed-point iterations, a convergent series and a count of the complex solutions all survive without a named inverse; only the proof that the list of complex solutions is complete does not.

## What it finds

All numbers below are printed by `xx_series_numbers.py` into `output.txt`.

**The fold.**
- F is strictly convex on (1, ∞), with its minimum at x₀ = 1.66288612806066…, where (x₀ − 1)(1 + ln x₀) = 1.
- The threshold is a₀ = S(x₀) = 3.51423074500409…. With the convention x > 0, under which the sum converges only for x > 1: no solution for a < a₀ (in particular none for a ≤ 0), a double root at a₀, two roots x₁ < x₀ < x₂ above it. Outside that convention, negative integers x = −m (m ≥ 2) give isolated convergent values S(−m) = (−1)^(m+1)/(m^m (m + 1)), printed in section 1 of the output.
- a = 4 has the exact root x₂ = 2; at a = 49 the roots are 1.020842479151133 and 3.722774083278374.

**Newton's method.**
- In x, starts left of the fold leave the domain x > 1 on their first step: 39 of 399 at a = 4, 366 at a = 49, 398 at a = 1000.
- In s = ln(x − 1) the function stays convex on the whole real line and Newton converges from every start left of the fold (0 failures; 5 steps from s = −40 at a = 49).
- Theorem: Newton in s for the small root and in x for the large root converge globally with error bounds M₁ = 0.0110848 and M₂ = 0.103612 at a = 49; the guaranteed counts to 1e-16 (3 and 5 steps) are the true ones.

**Rearrangements.** At a simple root r, a smooth rearrangement x = φ(x) with x − φ(x) = q(x)(F(x) − ln a) has multiplier 1 − q(r)F′(r). As a comes down to a₀, every rearrangement whose q stays bounded near the fold, including g, G, ψ and χ below, has multipliers tending to 1 at both roots. Newton's method is the exception: its q = 1/F′ blows up at the fold, and at the double root its multiplier is 1/2.
- g(x) = 1 + xˣ/a finds only the small root; its inverse G(x) = exp W(ln a + ln(x − 1)) finds only the large one.
- χ(x) = (ln a + ln(x − 1))/ln x converges to the large root for every a > a₀.
- ψ(x) = (a(x − 1))^(1/x): its q is not identically 1. With w = (F(x) − ln a)/x, ψ(x) = x e⁻ʷ and q(x) = (1 − e⁻ʷ)/w, positive for every x > 1 and equal to 1 only in the limit at a root, so ψ′(r) = 1 − F′(r) and ψ attracts at most one root. It period-doubles at aₚ = 63.9065589… (xₚ = 3.8573348…, where F′ = 2). At aₚ itself the multiplier is exactly −1 and the next two Taylor coefficients decide: with ψ(xₚ + d) = xₚ − d + βd² + γd³ + …, two steps give xₚ + d − 2κd³ with κ = β² + γ = 0.00776 > 0 (Schwarzian −6κ < 0). So xₚ still attracts at aₚ, sublinearly, with error ≈ 8.0/√n (0.0253 after 10⁵ steps from x = 3), and the bifurcation is a nondegenerate supercritical period-doubling: the flip coefficient ψ″²/4 + ψ‴/6 = κ = 0.00776336 is nonzero and positive, and the multiplier crosses −1 with speed dμ/da = −F″(xₚ)/(2aₚ) = −0.00299 (transversality, nonzero because F is strictly convex). The fixed point repels and the two-cycle attracts only for a > aₚ, and near aₚ the cycle matches the normal form: half-width 0.18970 against √(λ/κ) = 0.18960 and multiplier 0.998885 against 1 − 4λ = 0.998884 at a = 64, with λ = |dμ/da|(a − aₚ). The same holds for x ← k^(1/x) at k = eᵉ: κ = 1/(12e²) > 0, error ≈ e√(6/n) (0.0211 after 10⁵ steps from x = 3), while the inverse x ← ln k / ln x has κ = −1/(12e²) and is slowly repelled. Along the two-cycles a = (1 + 1/s)^s, b = (1 + 1/s)^(s+1), with u = ln(1 + 1/s), ln ln k = u eᵘ/(eᵘ − 1) + ln u − ln(eᵘ − 1) increases strictly in u from the limit 1 (its derivative is positive because 2 sinh(u/2) > u), so k > eᵉ on every cycle: none at k = eᵉ and exactly one for each k > eᵉ. Its two-cycle has multiplier 0 at a = 407.53, −0.278 at 1000, −0.9906 at 10³⁰ and −0.9943 at 10⁵⁰, approaching −1 like −1 + 1/((3/2) ln a + (1/2) ln((3/2) ln a)) without reaching it on a grid up to 10¹⁵ and at 10²⁰, 10³⁰, 10⁵⁰.

**Conditioning at the fold.** The relative condition number 1/(x|F′(x)|) is 2,507 at a₀(1 + 10⁻⁸) and 2.507 × 10⁵ at a₀(1 + 10⁻¹²). That bounds the accuracy when a is uncertain, not the accuracy for a fixed double a. Direct Newton on F(x) − ln a in double precision loses digits to the rounding of the residual (relative errors 5.8 × 10⁻¹⁴ and 1.8 × 10⁻¹¹). The same equation rewritten around the fold, x = x₀ + t with the Taylor residual Σ cₖtᵏ = ln(a/a₀), x₀ and a₀ stored as pairs of doubles and ln(a/a₀) from log1p (`fold_shift_double`), keeps full double precision for the same doubles: 5.9 × 10⁻¹⁷ and 2.7 × 10⁻¹⁷.

**A series for the small root.** By Lagrange inversion x₁ = 1 + Σ cₙ a⁻ⁿ with cₙ = 1, 1, 2, 9/2, 34/3, 121/4, …; all of c₁…c₂₀₀ are positive. The radius of convergence is 1/a₀, proved by Rouché's theorem: with τ = x₀ − 1, Φ(z) = (1 + z)^(1 + z) satisfies |Φ(z)| ≤ Φ(τ) on |z| = τ with equality only at z = τ, and τ/Φ(τ) = 1/a₀, so z − wΦ(z) has exactly one zero in |z| < τ for |w| < 1/a₀ (checked: |Φ|/Φ(τ) at most 0.999998 away from angle 0 on 3,600 angles, and one zero by the argument principle at |w| = 0.9/a₀ and 0.99/a₀). The fold, where dε/dw blows up, is the singularity at 1/a₀. The ratio test and cₙ n^(3/2)/a₀ⁿ → 0.23520 agree. The series converges exactly where the small root exists.

**Bounds.** For a > 4, exp W(ln a) < x₂ < y₊(a) with y₊^(y₊ − 1) = a: 3.2780 < 3.7228 < 3.8738 at a = 49.

**Certified digits.** Interval Newton at 60 digits encloses x₀, a₀, xₚ, aₚ and both roots at a = 49 to about 58 digits. Over the certified boxes for xₚ and aₚ, interval arithmetic also encloses ψ′ (it contains −1), the flip coefficient ψ″²/4 + ψ‴/6 in an interval of width 2 × 10⁻⁶⁰ around 0.00776335773083184, and dμ/da around −0.00298662534, so the supercritical type and the transversality of the period-doubling are proved, not only computed.

**Complex solutions of zᶻ = 49(z − 1).** The iteration z ← exp(W₀(ln a + Log(z − 1) + 2πim)) finds one solution per integer m; with the small real root they match the argument-principle counts, evaluated by quadrature as numerical estimates, in every rectangle tested (22 and 88; none in the left half-plane).

**Corrections to the earlier article** (section 13 of the output): Proposition 3 holds for every k > 1. The proof is the sharpened last step of its proof, set out in the update note at the end of the published xˣ = 49 article; the argument-principle checks at k = 1.2 and 1.4, both in (1, e^(1/e)), agree with it; 62 terms of the Taylor series of W at 0.3 already give eight digits; at k = k_min(1 + 10⁻¹²) the factor for an error in ln k is 1/p ≈ 4.29 × 10⁵.

## Files

- `xx_series_core.py` — the function in both coordinates, Newton's method, the fold, the rearrangements, the two-cycle, the Lagrange coefficients, the interval enclosures and the complex solutions (mpmath throughout).
- `xx_series_numbers.py` — prints every number of the article, in order. `output.txt` is its committed output.
- `figures.py` — draws `figures/fig1_fold_and_roots.png`, `figures/fig2_newton_coordinates.png`, `figures/fig3_bifurcation.png` and the text-free featured image `figures/featured.png`.
- `tests/test_core.py` — checks on cases with a known answer (the root 2 at a = 4, the fold conditions, inverse maps, the first Lagrange coefficients, the enclosures, a one-zero contour, the exact coefficients β = 3/(2e), γ = −13/(6e²) at k = eᵉ).
- The displayed equations of the article are rendered in [`medium-equations/science-and-mathematics/xx-series-without-w/`](../medium-equations/science-and-mathematics/xx-series-without-w/).

## Run

```bash
cd xx-series-without-w
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python xx_series_numbers.py > output.txt
python figures.py
```

The numbers take about 20 seconds and the figures about 15. Everything is computed with mpmath, so `output.txt` does not depend on the platform; the workflow `.github/workflows/xx-series-without-w.yml` reruns it and fails if it changes.

## Methods

All computations use mpmath, so the printed numbers do not depend on the platform; the figures use matplotlib.

- Roots come from the two Newton iterations of the article's Theorem 1 in 40-digit arithmetic: in s = ln(x − 1) for the small root, in x for the large one. The theorem itself is a statement in exact arithmetic. The error table is computed in 420-digit arithmetic so that rounding plays no part, and the coordinate experiment runs each of 399 evenly spaced starts in 30-digit arithmetic.
- The two-cycle of ψ is found by iterating ψ and then solving the two cycle equations by Newton's method in the variables ln(u − 1) and ln v, with 20 extra digits.
- The Lagrange coefficients are computed exactly, as fractions, for the first twelve, and in 40-digit arithmetic up to n = 200. The sign pattern of the Taylor coefficients of (1 + ε)^(1 + ε) is checked up to ε²⁰⁰.
- The enclosures use mpmath's interval arithmetic at 60 digits.
- The contour integrals use tanh-sinh quadrature on each side of the rectangle, split into six or eight pieces. There are no validated error bounds and no proof that no zero lies on a contour, so the counts are numerical estimates, not certificates. The same holds for the trapezoidal-rule count on the circle |z| = τ.
- The boundary cases (ψ at aₚ, x ← k^(1/x) at k = eᵉ) use mpmath's numerical derivatives at 40 digits for β and γ, and 20-digit iteration for the 10⁵-step orbits; the 100 random starts at aₚ run in double precision.

## Notes

- The two conjectures of the article are not proved here: that for all a > aₚ the two-cycle of ψ attracts almost every surviving orbit (weak form), or every surviving orbit except the two repelling fixed points x₁, x₂ and their preimages (strong form, which the random starts cannot test), and that the listed complex solutions are complete for every a > a₀. The scripts give the numerical evidence only. A route to the first is the theory of one-humped maps with negative Schwarzian derivative, which limits how many attracting cycles such a map can have; whether ψ has that property on the interval its orbits end up in has not been checked.
- The interval enclosures rely on mpmath's interval arithmetic rounding outward correctly.
