# Lean 4 and Mathlib: mathematics maintained like a software library

Companion code for a LinkedIn article on Lean 4 and Mathlib. Thesis: **Mathlib is mathematics maintained the way a large software library is maintained**, and that is why it matters to mathematicians and to people who work with data.

The folder has three parts: a worked proof in Lean 4, a study of Mathlib's own git history as data about a software project, and a check of what a theorem over ℝ does not say about floating point.

## What it finds

All numbers are in [`analysis/output.txt`](analysis/output.txt) and [`analysis/float_gap.txt`](analysis/float_gap.txt).

**The worked proof.** [`lean/MeanSquares/Basic.lean`](lean/MeanSquares/Basic.lean) proves, against Mathlib v4.36.0, that for *n* real numbers and any *c*, Σ(*x*ᵢ − *c*)² = Σ(*x*ᵢ − *x̄*)² + *n*(*x̄* − *c*)², so the mean minimises the sum of squared deviations, and that it is the only minimiser when *n* > 0. The uniqueness theorem needs the hypothesis `0 < n`: with no data every *c* gives the same sum. The main results depend only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). [`lean/MeanSquares/Variance.lean`](lean/MeanSquares/Variance.lean) prints Mathlib's general statements about variance, with their hypotheses.

**What the build reported.** The first build passed with a deprecation warning: `Mathlib.Data.Real.Basic` had moved to `Mathlib.Basic.Real.Basic` and left a dated stub (`deprecated_module (since := "2026-08-27")`). The fix is its own commit.

**What the proof stands on.** Its 8 direct Mathlib imports reach 1,365 of Mathlib's 8,712 files, with 410,421 lines and 44,414 written theorem and lemma statements. Their headers name 166 authors, and 502 different people authored merged changes to them in the Lean 4 era.

**Mathlib's history.**
- First commit 21 July 2017. Travis CI added on 27 July 2017. An independent checker (`leanchecker`) run in CI from 11 December 2017. GitHub Actions from January 2020.
- Written theorem and lemma statements: 3,745 in October 2017, 97,600 when the Lean 3 library froze, 192,772 in the Lean 4 library at v4.36.0 (16 November 2026), about 31,500 added in 2025.
- People who authored a merged change, bots removed: 11 in 2017, 110 in 2020, 208 in 2023, 391 in 2025, 478 in 2026 up to 16 November. About 1,050 distinct author names over the whole history (approximate: some people appear under two spellings).
- 1,400 commits by bots. 35 merged changes in 2025 and 2026 credit an AI system as author or co-author.
- Deprecation markers in the Lean 4 source: 80 in January 2023, about 5,400 in January 2025, about 3,600 in January 2026, 5,592 at v4.36.0. The fall is the policy of deleting old aliases after a grace period.

**Floating point.** The variance of 4, 7, 13 and 16 is 22.5. Shifted by 10⁹, the one-pass formula E[X²] − E[X]², which Mathlib proves exactly over ℝ, gives 0.0 with a left-to-right sum in Python and −128.0 with NumPy. Shifted by 10¹⁰ both give 16,384. The two-pass formula gives 22.5 throughout.

## What was checked, and what was not

- The Lean project compiles in this repository's GitHub workflow against Mathlib at tag `v4.36.0`, with every dependency pinned in `lake-manifest.json`. The workflow fails on any `sorry`.
- The history numbers are recomputed in the same workflow from fresh partial clones of both repositories, read only up to the pinned commits, and compared with the committed `output.txt`.
- Theorem counts are lines that open with `theorem` or `lemma` in the source. Declarations Lean generates (for example with `to_additive`) are not counted, so the counts are lower than Mathlib's statistics page, which listed 298,706 theorems in December 2026.
- People are distinct author names of first-parent commits (one per merged pull request), bots and AI systems removed. Co-author trailers mix GitHub handles with names, so the co-author-inclusive count in `output.txt` is an upper bound.
- Author names and email addresses are read but never written out: the tables hold aggregates only.

## Layout

- `lean/`: the Lean project (`lakefile.toml`, `lean-toolchain`, `lake-manifest.json`, `MeanSquares/Basic.lean`, `MeanSquares/Variance.lean`).
- `analysis/history.py`: mines both repositories and writes `analysis/output.txt` and, ignored by git, `analysis/tables/*.csv`.
- `analysis/float_gap.py`: writes `analysis/float_gap.txt`.
- `analysis/figures.py`: draws `publication_figures/fig1_mathlib_growth.png` and `publication_figures/fig2_people_and_deprecations.png` from the tables.

## Reproduce

```sh
# The proof (needs elan: https://github.com/leanprover/elan)
cd lean
lake exe cache get
lake build
lake env lean MeanSquares/Basic.lean      # prints the axioms

# The history, the float check and the figures
cd ..
python -m pip install -r requirements.txt
git clone --filter=blob:none --no-checkout https://github.com/leanprover-community/mathlib.git /tmp/mathlib3
git clone --filter=blob:none --no-checkout https://github.com/leanprover-community/mathlib4.git /tmp/mathlib4
python analysis/history.py --mathlib3 /tmp/mathlib3 --mathlib4 /tmp/mathlib4
python analysis/float_gap.py
python analysis/figures.py
```

`history.py` checks out older commits in the two clones, so give it clones made for this purpose.

## Data sources

Both repositories are registered in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) as external references, `leanprover-mathlib3-git-history` and `leanprover-mathlib4-git-history`. The contracts are [`data_sources/leanprover-mathlib3-git-history.json`](../data_sources/leanprover-mathlib3-git-history.json) and [`data_sources/leanprover-mathlib4-git-history.json`](../data_sources/leanprover-mathlib4-git-history.json). Mathlib is released under Apache-2.0 by the Lean prover community.

## Licence

Apache-2.0. Contact: Diogo Ribeiro, dfr@esmad.ipp.pt.
