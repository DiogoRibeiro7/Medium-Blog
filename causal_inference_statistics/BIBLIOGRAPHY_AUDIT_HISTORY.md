# Historical bibliography and DOI audit reports

This archive preserves sixteen historical reports without updating their text or historical counts. The current [reference ledger](reference_ledger.csv) and [occurrence mapping](reference_occurrences.csv) are authoritative for current status. Historical limitations, source checks and corrections remain intact. See the [ledger guide](REFERENCE_LEDGER_README.md) for validation scope.

## Original reports

- [AUDIT_BIBLIOGRAPHY.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_2.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_2.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_3.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_3.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_4.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_4.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_5.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_5.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_6.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_6.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_7.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_7.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_8.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_8.md)
- [AUDIT_BIBLIOGRAPHY_BATCH_9.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_BATCH_9.md)
- [AUDIT_BIBLIOGRAPHY_CLASSIC_BOOKS.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_CLASSIC_BOOKS.md)
- [AUDIT_BIBLIOGRAPHY_CONSOLIDATED.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_CONSOLIDATED.md)
- [AUDIT_BIBLIOGRAPHY_GAP_REVIEW.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_GAP_REVIEW.md)
- [AUDIT_BIBLIOGRAPHY_HISTORICAL.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_BIBLIOGRAPHY_HISTORICAL.md)
- [AUDIT_DOI_LINKED_VALIDATION_BATCH_1.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_DOI_LINKED_VALIDATION_BATCH_1.md)
- [AUDIT_DOI_LINKED_VALIDATION_FINAL.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_DOI_LINKED_VALIDATION_FINAL.md)
- [AUDIT_DOI_RESOLUTION_25.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/ca1f6324614c0ee9f2bd9be1b042b8db8204c9c6/causal_inference_statistics/AUDIT_DOI_RESOLUTION_25.md)

---

<!-- Original file: AUDIT_BIBLIOGRAPHY.md -->

# Bibliography audit — first verification pass

Date: 2026-10-26. Scope: all 20 articles inventoried at the reference-section level; publisher-level verification has **not** been completed for every entry.

## Verified correction

Part 4 cited Matsouaka and Zhou (2024), *Causal Inference in the Absence of Positivity: The Role of Overlap Weights*, as *Biostatistics* 25(1), 1–18. The authoritative bibliographic entry is:

Matsouaka, R. A. and Zhou, Y. (2024). Causal Inference in the Absence of Positivity: The Role of Overlap Weights. *Biometrical Journal*, 66(4), e2300156. https://doi.org/10.1002/bimj.202300156

This was checked against Wiley, PubMed and Duke University author metadata.

## Other checked sources

- Part 5: Cinelli, Forney and Pearl, *A Crash Course in Good and Bad Controls*, DOI 10.1177/00491241221099552, was first available online in 2022 and subsequently appeared in *Sociological Methods & Research* 53(3), 1071–1104 (2024 issue). The existing citation uses the online-publication year and final issue information; it should be made stylistically explicit in the final bibliography pass rather than silently classified as an invalid DOI.
- Robins (1986), *Mathematical Modelling* 7(9–12), 1393–1512, DOI 10.1016/0270-0255(86)90088-6, was confirmed from publisher records. Parentheses inside that DOI must survive automated extraction.

## Reproducibility tool

Run `python causal_inference_statistics/audit_references.py` from the repository root to generate `bibliographic_inventory.csv` from the 20 reference sections. It preserves DOI-internal parentheses, records entries with no DOI, and marks **every row as not_verified**. It does not query Crossref, verify a URL, resolve title ambiguities, or assert metadata correctness.

## Remaining review

The full bibliography must be checked against publisher and DOI metadata (author spelling and order, year, title, journal/book, volume, issue, page range, DOI), with explicit handling of online-first versus issue years, books, conference proceedings, and working papers. Only individually checked records should be marked verified. This initial PR makes one verified correction and provides extraction infrastructure; it is not certification of all references.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_2.md -->

# Bibliography audit — batch 2 (26 October 2026)

This batch makes one source-verified normalization and records additional checks. It does not certify every reference across the 20 manuscripts.

## Verified change

Part 5: Cinelli, Forney and Pearl, *A Crash Course in Good and Bad Controls*, `10.1177/00491241221099552`, now uses **2024** because the cited journal issue is *Sociological Methods & Research* **53(3)**, 1071–1104, published August 2024. The publisher also records first online publication on 20 May 2022. Both dates are valid in different citation conventions; the series now consistently identifies the journal issue year. Verified against the SAGE article metadata and publisher PDF.

## Other references checked — no corrections

- Part 2: Ding, P. (2017). *A Paradox from Randomization-Based Causal Inference*. *Statistical Science* **32(3)**, 331–345; verified against the Institute of Mathematical Statistics issue contents and author publications.
- Part 7: Young, A. (2022). *Consistency without Inference: Instrumental Variables in Practical Application*. *European Economic Review* **147**, 104112, DOI `10.1016/j.euroecorev.2022.104112`; verified against the LSE published-version repository.
- Part 5/11/14/15: Robins (1986), *Mathematical Modelling* **7(9–12)**, 1393–1512, DOI `10.1016/0270-0255(86)90088-6`: DOI includes parentheses and should not be truncated by the reference parser. Previously checked against publisher details.

## Remaining concerns

- The inventory generator provides extraction only; individual Crossref and publisher checks are still required for every reference.
- Some source entries omit DOIs legitimately (books, working papers); absence of DOI is not automatically an error.
- Online-first publication years and journal issue years should follow a single documented bibliographic policy.
- Do not mark the full reference corpus as verified based on this selected batch.

## Sources consulted

- https://journals.sagepub.com/doi/full/10.1177/00491241221099552
- https://www.imstat.org/publications/sts/sts_32_3/sts_32_3.pdf
- https://researchonline.lse.ac.uk/id/eprint/115011/

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_3.md -->

# Bibliography audit — batch 3

Date: 2026-10-26. This is a selective external-metadata audit of Parts 4, 8 and 9, not a certification of all series references. Checked publisher records and scholarly publication listings.

## Individually verified — no metadata corrections required

| Part | Reference | Verified metadata source |
| --- | --- | --- |
| 4 | Zhou, Matsouaka and Thomas (2020), *Propensity Score Weighting Under Limited Overlap and Model Misspecification*, *Statistical Methods in Medical Research*, 29(12), 3721–3756, DOI 10.1177/0962280220940334 | SAGE publisher and PubMed |
| 8 | Cattaneo, Jansson and Ma (2020), *Simple Local Polynomial Density Estimators*, *JASA* 115(531), 1449–1455, DOI 10.1080/01621459.2019.1635480 | Taylor & Francis publisher |
| 8 | Cattaneo, Frandsen and Titiunik (2015), *Randomization Inference in the Regression Discontinuity Design*, *Journal of Causal Inference* 3(1), 1–24, DOI 10.1515/jci-2013-0010 | De Gruyter journal record |
| 8 | McCrary (2008), *Manipulation of the Running Variable in the Regression Discontinuity Design*, *Journal of Econometrics* 142(2), 698–714, DOI 10.1016/j.jeconom.2007.05.005 | Elsevier |
| 9 | Athey, Bayati, Doudchenko, Imbens and Khosravi (2021), *Matrix Completion Methods for Causal Panel Data Models*, *JASA* 116(536), 1716–1730, DOI 10.1080/01621459.2021.1891924 | Taylor & Francis and Stanford |
| 9 | Cattaneo, Feng and Titiunik (2021), *Prediction Intervals for Synthetic Control Methods*, *JASA* 116(536), 1865–1880, DOI 10.1080/01621459.2021.1979561 | Taylor & Francis and PubMed |
| 9 | Abadie, Diamond and Hainmueller (2015), *Comparative Politics and the Synthetic Control Method*, *American Journal of Political Science* 59(2), 495–510, DOI 10.1111/ajps.12116 | Wiley |

## Citation-year convention

Several verified references have different online-first and final issue dates. For instance, Abadie et al. (2015) appeared online in April 2014; Cattaneo et al. (2015) appeared online July 2014; and Cattaneo et al. (2020) appeared online in 2019. The existing bibliography uses **final issue years**. The year embedded in a DOI string is not evidence that the issue citation year is wrong.

## Source links

- https://pubmed.ncbi.nlm.nih.gov/32693715/
- https://www.tandfonline.com/doi/full/10.1080/01621459.2019.1635480
- https://www.degruyterbrill.com/document/doi/10.1515/jci-2013-0010/html
- https://www.sciencedirect.com/science/article/pii/S0304407607001133
- https://www.tandfonline.com/doi/permissions/10.1080/01621459.2021.1891924
- https://pubmed.ncbi.nlm.nih.gov/35756161/
- https://onlinelibrary.wiley.com/doi/full/10.1111/ajps.12116

## Limitations and next work

No bibliographic errors were confirmed in this checked subset, so no manuscript reference is modified. All other references still require individual checking. This log separates externally verified metadata from unverified inventory entries and avoids claiming a complete series-wide DOI audit.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_4.md -->

# Bibliography audit — batch 4 (26 October 2026)

Scope: independently checked selected references concerning doubly robust estimation, longitudinal G-computation and marginal structural models in Parts 10, 11 and 15.

## Confirmed correction

Part 15 previously attributed DOI **10.1002/sim.7497** to Kreif, Tran, Grieve, De Stavola, Tasker and Petersen (2017), and described a study in *Statistics in Medicine* 36(29), 4781–4795. That DOI actually belongs to Zhang, Chen, Soon and Zhang, *Treatment evaluation for a data-driven subgroup in adaptive enrichment designs of clinical trials*, *Statistics in Medicine* 37(1), 1–11 (2018).

The intended Kreif et al. publication is:
Kreif, N., Tran, L., Grieve, R., De Stavola, B., Tasker, R. C. and Petersen, M. (2017). Estimating the Comparative Effectiveness of Feeding Interventions in the Pediatric Intensive Care Unit: A Demonstration of Longitudinal Targeted Maximum Likelihood Estimation. *American Journal of Epidemiology*, 186(12), 1370–1379. https://doi.org/10.1093/aje/kwx213

Verified through Oxford Academic and PubMed records. The Part 15 reference has been replaced.

## Individually checked — no correction needed

- Parts 11 and 15: Daniel, Cousens, De Stavola, Kenward and Sterne (2013), *Methods for Dealing with Time-Dependent Confounding*, *Statistics in Medicine* 32(9), 1584–1618, DOI 10.1002/sim.5686. Wiley lists online-first December 2012 but issue year 2013.
- Parts 11 and 15: Naimi, Cole and Kennedy (2017), *An Introduction to G Methods*, *International Journal of Epidemiology* 46(2), 756–762, DOI 10.1093/ije/dyw323, confirmed through PubMed.
- Part 10: Chernozhukov et al. (2018), *Double/Debiased Machine Learning for Treatment and Structural Parameters*, *The Econometrics Journal* 21(1), C1–C68, DOI 10.1111/ectj.12097, confirmed through Oxford Academic.
- Part 10/11/15: Bang and Robins (2005), *Doubly Robust Estimation in Missing Data and Causal Inference Models*, *Biometrics* 61(4), 962–973, DOI 10.1111/j.1541-0420.2005.00377.x, inspected with matching citation metadata.

## Sources

- https://academic.oup.com/aje/article/186/12/1370/3886032
- https://pubmed.ncbi.nlm.nih.gov/28948633/
- https://onlinelibrary.wiley.com/doi/10.1002/sim.5686
- https://pubmed.ncbi.nlm.nih.gov/28039382/
- https://doi.org/10.1111/ectj.12097

This is a checked subset, not verification of every reference in the series. Continue marking unchecked references as unverified and avoid asserting full bibliographic clearance.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_5.md -->

# Bibliography audit — batch 5

Audit date: 2026-10-26. Focus: Bayesian causal inference (Part 14), sensitivity analysis (Part 16), and negative controls (Part 17).

## Verified corrections

1. **Part 14 — Zigler et al. (2013).** *Model Feedback in Bayesian Propensity Score Estimation*, *Biometrics* 69(1), 263–273. The manuscript incorrectly linked DOI `10.1111/biom.12006`, which belongs to Acar and Sun's unrelated generalized Kruskal–Wallis paper. Correct DOI: **10.1111/j.1541-0420.2012.01830.x**. Verified against PubMed PMID 23379793 and Oxford Academic.
2. **Part 17 — Arnold et al. (2016).** *Brief Report: Negative Controls to Detect Selection Bias and Measurement Bias in Epidemiologic Studies*, *Epidemiology* 27(5), 637–641. Correct DOI: **10.1097/EDE.0000000000000504**, not `...0507`. Verified against PubMed PMID 27182642 and journal publisher.
3. **Part 17 — Tchetgen Tchetgen et al. (2024).** Correct article title **An Introduction to Proximal Causal Inference**, not “An Introduction to Proximal Causal Learning”. *Statistical Science* 39(3), 375–390; DOI **10.1214/23-STS911**. Verified against Institute of Mathematical Statistics, issue 39(3), August 2024.

## Publisher and index evidence

- https://pubmed.ncbi.nlm.nih.gov/23379793/
- https://academic.oup.com/biometrics/article-abstract/69/1/263/7490920
- https://pubmed.ncbi.nlm.nih.gov/27182642/
- https://doi.org/10.1097/EDE.0000000000000504
- https://www.imstat.org/publications/sts/sts_39_3/sts_39_3.pdf
- https://doi.org/10.1214/23-STS911
- https://pubmed.ncbi.nlm.nih.gov/23441822/ — identifies the unrelated article mistakenly linked in Part 14

## Scope

This audit changes three individually verified references. Other entries in Parts 14, 16 and 17 have not all been independently certified against publisher records. No statistical analysis, experiment, or article conclusions have been changed.

Continue the broader bibliography audit, keeping verified and unverified entries distinct.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_6.md -->

# Bibliography audit — batch 6

Date: 2026-10-26. Selected checks for sensitivity analysis, missing-data methods, and transportability (Parts 16, 18 and 19).

## Corrected Part 19 citations

- Dahabreh, Robertson, Steingrimsson, Stuart and Hernán (2020), *Extending Inferences from a Randomized Trial to a New Target Population*, *Statistics in Medicine* 39(14), 1999–2014: corrected DOI to **10.1002/sim.8426** from 10.1002/sim.8423.
- Rudolph and van der Laan (2017), *Robust Estimation of Encouragement Design Intervention Effects Transported Across Sites*, *Journal of the Royal Statistical Society: Series B* 79(5), 1509–1525: added DOI **10.1111/rssb.12213**.

## Scope

The rest of the references in Parts 16, 18 and 19 still require entry-by-entry verification. Merely listing a source in this audit does not establish that all its citation metadata have been checked. No numerical experiments, results or manuscript scientific arguments were modified.

## DOI links

- https://doi.org/10.1002/sim.8426
- https://doi.org/10.1111/rssb.12213

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_7.md -->

# Bibliography audit — batch 7 (28 October 2026)

Scope: selected outstanding sources for sensitivity analysis (Part 16), missing-data mechanisms (Part 18) and policy decisions (Part 20). This is an entry-level metadata audit, not certification of every reference in the 20-part series.

## Checked references — no corrections required

| Part | Reference | Checked publication metadata |
| --- | --- | --- |
| 16 | Cinelli and Hazlett (2020), *Making Sense of Sensitivity: Extending Omitted Variable Bias* | *JRSS Series B*, 82(1), 39–67; DOI 10.1111/rssb.12348. Published online December 2019, issue February 2020 |
| 16 | VanderWeele, Mathur and Chen (2020), *Outcome-Wide Longitudinal Designs for Causal Inference* | *Statistical Science*, 35(3), 437–466; DOI 10.1214/19-STS728 |
| 18 | Seaman, White, Copas and Li (2012), *Combining Multiple Imputation and Inverse-Probability Weighting* | *Biometrics*, 68(1), 129–137; DOI 10.1111/j.1541-0420.2011.01666.x |
| 18 | Manski (1989), *Anatomy of the Selection Problem* | *Journal of Human Resources*, 24(3), 343–360; DOI 10.2307/145818 |
| 18 | Molenberghs, Beunckens, Sotto and Kenward (2008), *Every Missingness Not at Random Model Has a Missingness at Random Counterpart with Equal Fit* | *JRSS Series B*, 70(2), 371–388; DOI 10.1111/j.1467-9868.2007.00640.x |
| 19 | Lesko, Buchanan, Westreich, Edwards, Hudgens and Cole (2017), *Generalizing Study Results: A Potential Outcomes Perspective* | *Epidemiology*, 28(4), 553–561; DOI 10.1097/EDE.0000000000000664 |
| 20 | Athey and Wager (2021), *Policy Learning With Observational Data* | *Econometrica*, 89(1), 133–161; DOI 10.3982/ECTA15732 |

Each listed entry agrees with the currently committed reference metadata. No manuscript edits were warranted in this batch. An online-first year differing from the final issue year is not, by itself, an error.

## Sources

- https://academic.oup.com/jrsssb/article/82/1/39/7056023
- https://doi.org/10.1214/19-STS728
- https://pubmed.ncbi.nlm.nih.gov/22050039/
- https://www.jstor.org/stable/i301266
- https://doi.org/10.1111/j.1467-9868.2007.00640.x
- https://pubmed.ncbi.nlm.nih.gov/28346267/
- https://www.gsb.stanford.edu/faculty-research/publications/policy-learning-observational-data

## Remaining work

Continue individual metadata checks on unchecked references, including books, proceedings and working papers without DOIs. Do not infer verification of repeated entries just from appearance elsewhere unless author/title/publication details are identical. Final checks should include consistency of citation style and machine-readable inventory status.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_8.md -->

# Bibliography audit — batch 8

Date: 2026-10-28. Focus: books, edited-book chapters and proceedings.

## Verified improvements

- Part 7: Stock and Yogo (2005), *Testing for Weak Instruments in Linear IV Regression*. Added editors D. W. K. Andrews and J. H. Stock, full volume title *Identification and Inference for Econometric Models: Essays in Honor of Thomas Rothenberg*, pp. 80–108, chapter DOI **10.1017/CBO9780511614491.006**. Cambridge University Press confirms printed publication in 2005.
- Part 14: Bernardo and Smith (1994), *Bayesian Theory*. Added whole-book DOI **10.1002/9780470316870**. Wiley lists original publication in May 1994; later online editions/retail releases have different dates.
- Part 20: Robins (2004), *Optimal Structural Nested Models for Optimal Sequential Decisions*. Added editors D. Y. Lin and P. J. Heagerty, complete edited-volume title *Proceedings of the Second Seattle Symposium in Biostatistics: Analysis of Correlated Data*, pp. 189–326, Springer. Used **chapter-specific** DOI **10.1007/978-1-4419-9076-1_11**, not merely the whole-book DOI.

## Publisher and scholarly source records

- https://www.cambridge.org/core/services/aop-cambridge-core/content/view/8AD94FF2EFD214D05D75EE35015021E4
- https://onlinelibrary.wiley.com/book/10.1002/9780470316870
- https://doi.org/10.1007/978-1-4419-9076-1_11
- https://www.imstat.org/publications/bej/bej_31_4/bej_31_4.pdf

## Scope and remaining work

This audit makes three entry-level bibliographic improvements, rather than certifying every book, chapter, conference or working-paper entry in the series. Remaining metadata should be verified against original publishers and proceedings; online-first dates and print years must not be conflated. No statistical model, numerical CSV, or causal conclusion was altered.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_BATCH_9.md -->

# Bibliography audit — batch 9

Date: 2026-10-28. Focus: conference proceedings and working-paper publication status in the 20-part causal inference series.

## Verified changes

1. **Part 6: Wooldridge.** The 2021 working paper *Two-Way Fixed Effects, the Two-Way Mundlak Regression, and Difference-in-Differences Estimators* now has a peer-reviewed publication: Wooldridge, J. M. (2025), *Empirical Economics*, 69, 2545–2587, DOI **10.1007/s00181-025-02807-z**. The manuscript now cites the published version. The 2021 working paper remains available from the University of Chicago seminar archive, but is no longer the preferred reference.
2. **Part 5: Shpitser, VanderWeele and Robins (2010).** The original UAI proceedings list pages **527–536** (AUAI Press). Retained that original pagination and added publisher/proceedings identification and an accessible conference-paper link. Note: the 2026 PMLR reissue numbers pages **526–535**, a distinct proceedings edition; do not mix pagination conventions.
3. **Part 20: Dudík, Langford and Li (2011).** *Doubly Robust Policy Evaluation and Learning*, ICML 2011, pages **1097–1104**, verified against the ICML conference archive and dblp. Added original conference-hosted PDF URL; no DOI was fabricated.

## Authoritative records

- https://link.springer.com/article/10.1007/s00181-025-02807-z
- https://harris.uchicago.edu/files/wooldridge_ppe_seminar_paper_6-1-22_0.pdf
- https://pure.johnshopkins.edu/en/publications/on-the-validity-of-covariate-adjustment-for-estimating-causal-eff/
- https://proceedings.mlr.press/r8/shpitser10a.html
- https://icml.cc/2011/papers/554_icmlpaper.pdf
- https://dblp.org/rec/conf/icml/DudikLL11.html

## Scope

This batch verifies three references and changes only their metadata/links. No causal model, experiment, numerical results or scientific conclusions were altered. Other book, proceedings, working paper and journal references still require individual verification. This is not a series-wide bibliography certification.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_CLASSIC_BOOKS.md -->

# Bibliography audit — historical books and missing-data monographs

Date: 2026-10-29.

## Verified amendments to Part 18

- Carpenter, J. R. and Kenward, M. G. (2013), *Multiple Imputation and Its Application*, Wiley: added book DOI **10.1002/9781119942283**, checked with Wiley Online Books. Wiley notes an online-first date in December 2012 and 2013 copyright/publication year.
- Little, R. J. A. and Rubin, D. B. (2019), *Statistical Analysis with Missing Data*, 3rd ed., Wiley: added book DOI **10.1002/9781119482260**, checked with Wiley Online Books (2019).

## Historical references checked without changes

- Fisher, R. A. (1935), *The Design of Experiments*, Oliver and Boyd: historical first-edition attribution retained, without substituting a DOI from a modern reissue.
- Kish, L. (1965), *Survey Sampling*, Wiley: historic edition and publisher retained; no unsupported DOI introduced.

## Source records

- https://onlinelibrary.wiley.com/doi/book/10.1002/9781119942283
- https://onlinelibrary.wiley.com/doi/book/10.1002/9781119482260

## Scope

Two verified book identifier additions; no model, simulation or manuscript argument changes. These checks do not certify all historical books or other unverified bibliography entries. Continue tracking unchecked references individually.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_CONSOLIDATED.md -->

# Causal inference bibliography — consolidated inventory and verification status

Audit date: 2026-10-28.

## Coverage

The reference sections of all twenty articles were inspected to establish the remaining review scope. Entries include journal papers, books, conference proceedings, working papers and repeated sources. A missing DOI is **not** equivalent to incorrect metadata: historical books, conference proceedings and author-hosted editions often have alternative permanent identifiers.

Earlier batches 1–9 contain source-specific verification logs and corrections. Those checks do not establish that all unique bibliographic entries have been individually authenticated.

## New verified correction

Part 10: the Newey and Robins entry used “J. R.” and identified only the 2018 arXiv version. The reference is now recorded as **Newey, W. K. and Robins, J. M. (2017). Cross-Fitting and Fast Remainder Rates for Semiparametric Estimation. CeMMAP Working Paper CWP41/17**, DOI **10.1920/wp.cem.2017.4117**; the revised arXiv preprint 1801.09138 is retained. Working-paper dates and revised-preprint dates should not be conflated.

## Priority queue for further metadata verification

- Books and editions without a DOI: Fisher (1935), Kish (1965), Bernardo and Smith (1994), Pearl (2009), Gelman et al. (2013), Carpenter and Kenward (2013), Little and Rubin (2019).
- Proceedings without standard DOIs: Dudík et al. (2011), Kallus (2018), Shpitser et al. (2010), and historical edited-book contributions.
- Journal citations without DOIs: Nelson and Startz (1990), Rosenbaum and Rubin (1983) sensitivity analysis, Cornfield et al. (1959), Zivich et al. (2022).
- Repeat citations should be normalized once the underlying edition and publisher metadata are established; use a stable identifier, not a fabricated DOI.

## Acceptance conditions before publication

1. Build the inventory with `python causal_inference_statistics/audit_references.py`; manually or programmatically compare to authoritative bibliographic records.
2. De-duplicate references by normalized title, year and author set while preserving article-level occurrence.
3. Verify authors, issue/online-first year, source title, edition, pages and DOI for each unique record.
4. Record individual verification status and provenance, not an unsupported blanket claim.
5. Keep all unchecked records explicitly pending and proceed to the math/figure audit independently.

This PR makes a targeted source-version correction and a consolidated worklist. **The entire bibliography is not yet verified.**

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_GAP_REVIEW.md -->

# Bibliography gap review — Cambridge monograph and NeurIPS proceedings

Audit date: 2026-10-29.

## Source-verified additions

- **Part 5: Morgan and Winship, *Counterfactuals and Causal Inference: Methods and Principles for Social Research*, second edition.** Cambridge University Press identifies DOI **10.1017/CBO9781107587991** for the digital edition and confirms the authors and second edition. The manuscript retains 2015, consistent with the copyright/2015 print-edition citation; Cambridge's digital metadata also displays a 2014 online publication date. See https://www.cambridge.org/core/books/counterfactuals-and-causal-inference/5CC81E6DF63C5E5A8B88F79D45E1D1B7 .
- **Part 12: Nathan Kallus (2018), *Balanced Policy Evaluation and Learning*.** Confirmed in *Advances in Neural Information Processing Systems*, volume 31, using the original NeurIPS proceedings page, which is now linked in the manuscript. See https://proceedings.neurips.cc/paper/2018/hash/6616758da438b02b8d360ad83a5b3d77-Abstract.html .

## Review status

These two identifiers have been checked against their respective original publishers. The remaining unique references from the consolidated series inventory are **not all verified**; an absent DOI should not be treated as a problem unless the source has a verified identifier that ought to be included. No claim of complete bibliography verification is made by this PR.

## Next steps

Cross-check the remaining unique entries against publisher data, systematically record verified status and evidence per entry, and then move to mathematical notation and figure generation. Avoid additional isolated edits unless a genuine metadata inconsistency is found.

---

<!-- Original file: AUDIT_BIBLIOGRAPHY_HISTORICAL.md -->

# Bibliography audit — historical DOI-less sources

Date: 2026-10-28.

## Verified identifier additions

1. **Part 16**: Rosenbaum, P. R. and Rubin, D. B. (1983), *Assessing Sensitivity to an Unobserved Binary Covariate in an Observational Study with Binary Outcome*, *Journal of the Royal Statistical Society: Series B*, 45(2), 212–218. Added DOI **10.1111/j.2517-6161.1983.tb01242.x** from the Oxford Academic journal record, supported by JSTOR.
2. **Part 7**: Nelson, C. R. and Startz, R. (1990), *The Distribution of the Instrumental Variables Estimator and Its t-Ratio When the Instrument Is a Poor One*, *Journal of Business*, 63(1), S125–S140. Added the stable JSTOR identifier **https://www.jstor.org/stable/2353264**. NBER also records an earlier 1988 working-paper version (DOI 10.3386/t0069), but that DOI does **not** identify the 1990 journal article; it was not attached to the journal citation.

## Sources

- https://academic.oup.com/jrsssb/article/45/2/212/7027731
- https://www.jstor.org/stable/i315996
- https://www.jstor.org/stable/i340515
- https://www.nber.org/papers/t0069

## Limitations and next stage

Only these two references are verified and modified here. Other historical books, proceedings, and DOI-less journal references remain on the consolidated bibliography queue. DOI absence does not itself imply bad metadata. No numerical experiments or scientific conclusions are changed.

---

<!-- Original file: AUDIT_DOI_LINKED_VALIDATION_BATCH_1.md -->

# DOI-linked reference validation — batch 1

Date: 2026-10-30.

Of the 25 references previously placed in `doi_linked` status, 15 were promoted to `verified` after checking the corresponding journal, publisher, repository, or bibliographic-index records. Each updated reference has a source URL and a note describing the metadata checks.

The 15 entries cover Abadie & Imbens (2011); Robins, Hernán & Brumback (2000); Newey & Robins (2017); Lee & Lemieux (2010); Hernán, Brumback & Robins (2000); Funk et al. (2011); Xu (2017); Ben-Michael et al. (2021); Imbens & Lemieux (2008); VanderWeele & Ding (2017); Arkhangelsky et al. (2021); Doudchenko & Imbens (2016); Wing, Simon & Bello-Gomez (2018); Lechner (2011); and van der Laan & Rose (2011).

The remaining 10 DOI-linked entries were not promoted because their field-level metadata confirmation is not complete. A previously discovered Kennedy chapter DOI error was corrected in PR #370; its status remains pending full metadata validation.

## Current ledger totals

- Verified: 126
- DOI-linked, not fully verified: 10
- Pending: 74
- Total: 210

The presence of a DOI alone is not a certification. Continue verifying the remaining 10 records against authoritative source metadata, then work through the other pending entries. This audit does not change statistical results or mathematical claims.

---

<!-- Original file: AUDIT_DOI_LINKED_VALIDATION_FINAL.md -->

# DOI-linked bibliography validation — final batch

Date: 2026-10-30.

Completed the review of the ten entries remaining in the DOI-linked cohort from PR #369. Checked the cited bibliographic records against journal publishers, established scholarly indexes, and relevant author/institutional sources. Each ledger record now includes its evidence URL and an item-specific note.

References: Rubin (1973); VanderWeele and Shpitser (2013); Stock, Wright and Yogo (2002); Lee (2008); Thistlethwaite and Campbell (1960); Firpo and Possebom (2018); Gobillon and Magnac (2016); Kennedy (2016); Robins, Rotnitzky and Zhao (1994); Scharfstein, Rotnitzky and Robins (1999).

The Kennedy chapter retains the corrected chapter DOI from PR #370.

## Updated status

- Verified: 136
- DOI-linked, awaiting further checks: 0
- Pending: 74
- Total: 210

This completes the intermediate DOI-linked group. It does not certify the remaining pending citations, which include books, historical publications and other journal entries. No statistical code, archived result or manuscript argument was changed.

---

<!-- Original file: AUDIT_DOI_RESOLUTION_25.md -->

# Bibliography DOI-resolution audit — October 29, 2026

## Confirmed correction

Part 10, Kennedy (2016), *Semiparametric Theory and Empirical Processes in Causal Inference*: the archived DOI pointed to chapter 7 of the Springer volume, while the cited Kennedy chapter is chapter 8. The manuscript and the matching ledger entry now use **10.1007/978-3-319-41259-7_8**. The record remains marked `doi_linked` pending a complete check of the chapter's other metadata.

## DOI-linked cohort status

The 25 references classified `doi_linked` in PR #369 should not be counted as verified solely because their DOI URLs exist. One concrete mismatch was identified and corrected in this batch. Other records require field-by-field checking against their publisher records, including author order, title, year, source, volume/issue, and page range.

The ledger's citation ID is based on the reference with URLs stripped, so the DOI-only correction does not change Kennedy's occurrence mapping.

## Follow-up

Complete the publisher metadata comparison of the other DOI-linked records before promoting them to `verified`. This PR makes a confirmed correction, not a claim that all 25 records have passed metadata validation.

