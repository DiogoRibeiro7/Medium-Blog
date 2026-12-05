# Subgroup analysis in the Tennessee STAR experiment: Holm, Benjamini–Hochberg, empirical Bayes and a relabelling null

Companion code for a Medium article on searching a randomised experiment for the subgroups in which it worked best. Project STAR assigned Tennessee kindergarten children at random, within their school, to small classes (13 to 17 children) or regular ones. This study estimates the effect of a small class on eight test scores in every subgroup defined by one or two of nine characteristics recorded at entry, tests whether each subgroup's effect differs from the rest's, and then asks how much of what the search finds survives Holm and Benjamini–Hochberg corrections, empirical Bayes shrinkage, replication in the other half of the schools, and a null world in which the effect is the same for every child. The finding: **the 1,448 tests look like what the same search produces when there are no differences at all, the subgroups that look best in one half of the schools keep about an eighth of their advantage in the other half, and the two subgroups Krueger (1999) reported larger effects for, tested as pre-specified hypotheses, point the expected way but are not conclusive in this file.**

## What it finds

All numbers below are from `output.txt`.

- **Overall effect.** 6,325 kindergarten entrants in 79 schools, 1,900 in small classes. A small class raises scores by 0.19 control-group standard deviations in kindergarten (reading 0.193, math 0.188), 0.19 to 0.22 in grade 1, and 0.11 to 0.15 in grades 2 and 3, with standard errors near 0.05 (school fixed effects, clustered by school).
- **The search.** 22 one-way and 173 two-way subgroups (at least 150 children, 40 per arm and 10 schools with both arms) give 1,496 subgroup effects and 1,448 tests of a subgroup against the rest. 67 tests reach p < 0.05 (4.6%) and 18 reach p < 0.01. None survives Holm or Benjamini–Hochberg, over the whole search or within each score. The smallest p-value is 0.0020 (Black children in suburban schools, reading in grade 1, a difference of +0.41 SD), against a Bonferroni threshold of 3.5 × 10⁻⁵.
- **No differences, same search.** Relabelling at random which classrooms in each school were the small ones, with every score given the all-student effect, 1,000 times: the number of tests at p < 0.05 has a median of 65 and runs from 32 to 122 (5th to 95th percentile). 48% of these searches produce at least the observed 67. The largest |*t*| in the real search, 4.30, is exceeded in 19% of them, and a single subgroup with four of eight scores at p < 0.05 in one direction, as in the real search, turns up in 71%.
- **Classrooms, not children.** Relabelling children one by one instead of classrooms makes the null world quieter: the spread of the difference for Black children, averaged over the eight scores, is 0.068 SD against 0.088 with classrooms (and a clustered standard error of 0.111 in the real data), and the relabelling p-value of their average difference falls from 0.061 to 0.015.
- **Significant and not significant.** In 20 of 48 comparisons of the two levels of a two-level characteristic on one score (girls and boys, say), one level's effect is significant and the other's is not while the difference between them is not significant.
- **Shrinkage.** The DerSimonian–Laird estimate of the spread of true subgroup effects is zero for seven of the eight scores and 0.038 SD for math in grade 1, and zero in about two thirds of the no-difference searches too, so empirical Bayes shrinks almost every subgroup to the all-student effect.
- **Replication.** Over 500 random splits of the schools, the five subgroups with the largest effect on each score in one half average +0.575 there, +0.212 in the other half, where all children average +0.165: 12% of their advantage remains. Predicting each subgroup's effect in the other half, the subgroup's own estimate has a mean squared error of 0.056, its shrunk estimate 0.032, and the all-student effect 0.031. Benjamini–Hochberg at 10% finds anything in 2.4% of first halves, and none of its 23 discoveries replicates.
- **Krueger's subgroups, pre-specified.** The difference for Black children is positive on all eight scores and averages +0.117 SD (relabelling p 0.061). For children on free lunch it averages +0.043 (p 0.403). No single score passes Holm over these 16 tests.
- **Power.** With an extra effect of a small class planted for children on free lunch, an average over the eight scores tested as one pre-specified hypothesis finds a 0.10 SD difference in 43% of runs and a 0.20 SD difference in 95%. Benjamini–Hochberg over the whole search finds them in 4% and 47%, Holm over the search in 2% and 23%. Flagging the subgroup when any of its eight scores reaches p < 0.05 also flags it in 26% of runs with no difference at all.

## Data

Project STAR student-level public-access file (Achilles et al. 2008, [doi:10.7910/DVN/SIWH9F](https://doi.org/10.7910/DVN/SIWH9F)), as distributed in the R package AER (Kleiber and Zeileis 2008, data frame `STAR`, GPL-2 | GPL-3) and converted to CSV by Rdatasets. The file is stored in the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) as `tennessee-project-star` and pinned, with its size and SHA-256, in [`data_sources/tennessee-project-star.json`](../data_sources/tennessee-project-star.json). `analysis.py` downloads it once into `.cache/` (not committed) and stops if a byte differs.

The file has no classroom identifier. Children who share a school, a kindergarten class type and all four recorded teacher characteristics (experience, degree, career-ladder step, race) are taken to share a classroom, and a child with a missing teacher field joins the one classroom that matches every recorded field. This gives 323 kindergarten classrooms, 126 of them small, and is used only to build the null world.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # estimators against a dummy-variable regression, corrections, relabelling
python analysis.py > output.txt           # everything, about 9 minutes on 2 cores
python figures.py                         # figures/fig1 to fig6, from results/
python analysis.py --quick                # 8 relabellings of each kind, 6 splits, 4 planted runs, in results/quick/
python analysis.py --from-results         # reprint the report from results/ without recomputing
```

`analysis.py --workers N` sets the number of processes, and results do not depend on it. The workflow `.github/workflows/star-subgroup-multiplicity.yml` runs the tests, reruns the study, compares the new report with `output.txt` number by number (`check_output.py`: decimals within 0.02 or 2%, counts within 2 or 2%, because machines round differently and a test on a threshold can move a count by one) and draws every figure.

## Design

- **Sample and outcomes.** Children with a kindergarten class type. Treatment: small class in kindergarten against regular or regular with aide (intention to treat, whatever happened later). Outcomes: Stanford reading and math scores in kindergarten and grades 1 to 3, standardised on the regular-class children.
- **Subgroups.** Nine characteristics recorded in kindergarten: gender, race (Black, white), free lunch, school location (inner-city, suburban, rural, urban), birth quarter (1979 Q4 or earlier, 1980 Q1, 1980 Q2, 1980 Q3 or later), the teacher's experience (0–5, 6–12, 13+ years), degree (bachelor's, master's or more), race and career-ladder step (level 1, other). Every level and every pair of levels from two characteristics with at least 150 children, 40 in each arm and 10 schools with both arms.
- **Estimates.** Subgroup effect: regression of the score on the small-class indicator with school fixed effects, within the subgroup. Difference from the rest: y = school + *b* T + *c* S + *d* T S on the children whose levels are known, with *d* the interaction. Standard errors are cluster-robust by school (CR1), with a *t* reference whose degrees of freedom are the schools comparing the two arms within the subgroup, minus one. For a two-level characteristic only one level is tested against the rest, because the other is the same test.
- **Corrections.** Holm and Benjamini–Hochberg over the 1,448 tests. Empirical Bayes: DerSimonian–Laird random-effects mean and spread of the subgroup effects of each score, and each effect shrunk towards the mean.
- **Null world.** The scores minus the all-student effect times the indicator, the small classrooms relabelled at random within each school (each school keeps its number of small classrooms, each classroom its children), and the all-student effect added back for the new labels. The same search is run on each of 1,000 relabellings, seeds `SeedSequence([20261205, 1, draw])`. For comparison, 200 relabellings of children one by one within each school, seeds `SeedSequence([20261205, 4, draw])`.
- **Splits.** 500 random halves of the 79 schools. In half A, the five largest subgroup effects on each score, raw and shrunk, and the Benjamini–Hochberg discoveries among the differences (at least 5 schools with both arms in a half), measured again in half B.
- **Planted effects.** The null world with an extra 0.10 or 0.20 SD effect of a small class for children on free lunch, 100 runs each.

## Files

- **`analysis.py`**: download and digest check, the sample and the reconstructed classrooms, subgroups, effects and differences (vectorised over subgroups), corrections, empirical Bayes, the relabelling, splits, planted effects and the report.
- **`figures.py`**: the six figures.
- **`check_output.py`**: compares a rerun with `output.txt` within the tolerances above.
- **`tests/test_analysis.py`**: subgroup effects and differences against an explicit regression with school dummies and the cluster-robust sandwich, classrooms and relabelling, Holm and Benjamini–Hochberg on known p-values, DerSimonian–Laird on known spreads, the digest check and the comparison tolerances, all on synthetic children.
- **`output.txt`**: the printed report.

## References

- Achilles, C. M., et al. (2008). Tennessee's Student Teacher Achievement Ratio (STAR) project. Harvard Dataverse. doi:10.7910/DVN/SIWH9F.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B* 57(1), 289–300.
- DerSimonian, R. and Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials* 7(3), 177–188.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
- Kleiber, C. and Zeileis, A. (2008). *Applied Econometrics with R*. Springer.
- Krueger, A. B. (1999). Experimental estimates of education production functions. *Quarterly Journal of Economics* 114(2), 497–532.
