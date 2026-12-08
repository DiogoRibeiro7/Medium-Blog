# Historical reference-ledger reconciliation and verification batches

This archive consolidates seventeen historical reports, without changing their text or historical counts. The current [reference ledger](reference_ledger.csv) and [occurrence mapping](reference_occurrences.csv) are authoritative for current status. Historical discrepancies, limitations and corrections are intentionally retained. The [ledger guide](REFERENCE_LEDGER_README.md) describes the scope of validation.

## Original reports

- [REFERENCE_LEDGER_RECONCILIATION_1.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_RECONCILIATION_1.md)
- [REFERENCE_LEDGER_RECONCILIATION_2.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_RECONCILIATION_2.md)
- [REFERENCE_LEDGER_RECONCILIATION_3.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_RECONCILIATION_3.md)
- [REFERENCE_LEDGER_RECONCILIATION_4.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_RECONCILIATION_4.md)
- [REFERENCE_LEDGER_RECONCILIATION_5.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_RECONCILIATION_5.md)
- [REFERENCE_LEDGER_VERIFICATION_6.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_VERIFICATION_6.md)
- [REFERENCE_LEDGER_VERIFICATION_7.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_VERIFICATION_7.md)
- [REFERENCE_LEDGER_REMAINING_BULK_1.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_REMAINING_BULK_1.md)
- [REFERENCE_LEDGER_REMAINING_BULK_2.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_REMAINING_BULK_2.md)
- [REFERENCE_LEDGER_REMAINING_BULK_3.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/95b4d2f78e6d7efd05719479a5b09b2190959973/causal_inference_statistics/REFERENCE_LEDGER_REMAINING_BULK_3.md)

---

<!-- Original file: REFERENCE_LEDGER_RECONCILIATION_1.md -->

# Reference ledger evidence reconciliation — batch 1

Date: 2026-10-29.

Nine entries previously verified in the bibliography audit were reconciled with the materialized reference ledger, using the matching citation record and its source URL. Three examples were already marked verified; the ledger now has **12 verified** and **198 pending** distinct citation strings (210 total).

Newly reconciled: Zigler et al. (2013), Arnold et al. (2016), Tchetgen Tchetgen et al. (2024), Dahabreh et al. (2020), Stock and Yogo (2005), Bernardo and Smith (1994), Wooldridge (2025), Rosenbaum and Rubin (1983; sensitivity analysis), and Little and Rubin (2019).

Evidence is recorded in `reference_ledger.csv` as publisher/DOI or bibliographic-index links and notes pointing to the corresponding prior audit batch. No pending entry was promoted without specific preceding verification evidence.

## Remaining work

The earlier audit batches include additional verified sources requiring reconciliation. Entries not yet reconciled are kept pending, not assumed verified. The ledger enumerates distinct citation strings rather than proven distinct publications; editions and formatting variants may still require review. The generated ledger must preserve verified evidence on unchanged references.

---

<!-- Original file: REFERENCE_LEDGER_RECONCILIATION_2.md -->

# Reference ledger reconciliation — batch 2

Date: 2026-10-29.

Twelve distinct references were matched to their source-backed verification records from previous bibliography audits and marked verified in `reference_ledger.csv`. These include Daniel et al., Naimi et al., Chernozhukov et al., Bang and Robins, Cinelli and Hazlett, Seaman et al., Athey and Wager, Molenberghs et al., Kallus, Morgan and Winship, Carpenter and Kenward, and Robins (1986).

**Current ledger totals:** 24 verified; 186 pending, among 210 distinct citation strings. No records were promoted without a source URL and preceding audit evidence. Exact citation-string variants that use different identifiers may still require reconciliation separately.

The manuscript text, simulation scripts, and numerical outputs remain unchanged. Additional previously audited sources still need to be reconciled before any full bibliography certification.

---

<!-- Original file: REFERENCE_LEDGER_RECONCILIATION_3.md -->

# Reference ledger reconciliation — batch 3

Date: 2026-10-29.

Twelve previously checked bibliography entries were matched to the exact citation strings in the ledger, each with a supporting publisher, indexed publication or original conference source. These include Abadie (2021), Athey et al. (2021), Cattaneo–Jansson–Ma (2020), Ding (2017), Young (2022), Manski (1989), Lesko et al. (2017), Rudolph and van der Laan (2017), Dudík et al. (2011), Shpitser et al. (2010), Zhou–Matsouaka–Thomas (2020), and Cattaneo–Feng–Titiunik (2021).

Ledger after this batch: **36 verified; 174 pending** among 210 distinct citation strings. Evidence URLs and the source audit batch are recorded per row in `reference_ledger.csv`.

No additional source records were assumed verified without matching prior documented checks. Source variants and duplicate citation strings still need independent reconciliation; completing the ledger is separate from validating all causal claims or generating publication figures.

---

<!-- Original file: REFERENCE_LEDGER_RECONCILIATION_4.md -->

# Reference ledger reconciliation — batch 4

Date: 2026-10-29.

Eight additional entries were reconciled with individual source records and recorded as verified in the bibliography ledger: Cattaneo–Frandsen–Titiunik (2015), McCrary (2008), Abadie–Diamond–Hainmueller (2010), Miao–Geng–Tchetgen Tchetgen (2018), Roth (2022), Tipton (2014), Imbens and Rubin (2015), and Hernán and Robins (2020).

Ledger now records **44 verified and 166 pending** among 210 distinct citation strings. Evidence links and provenance notes accompany the verified entries; no other entries were promoted. The same publication may have multiple citation variants that still require harmonization.

No manuscript text, experiment or numerical result was modified.

---

<!-- Original file: REFERENCE_LEDGER_RECONCILIATION_5.md -->

# Reference ledger reconciliation — batch 5

Date: 2026-10-29.

Five entries were linked to documented source checks: Abadie, Diamond and Hainmueller (2015); VanderWeele, Mathur and Chen (2020); Rambachan and Roth (2023); Chernozhukov, Wüthrich and Zhu (2021); and Calonico, Cattaneo and Titiunik (2014).

The ledger now contains **49 verified and 161 pending** reference strings (210 distinct records). Entries were promoted only when the exact citation matched and a source/earlier audit rationale was available. Unresolved items remain pending.

The next batch should consolidate verification from the original publisher evidence and then perform fresh checks for genuinely unverified publications. The ledger counts citation strings; it may include stylistic variants of the same publication.

---

<!-- Original file: REFERENCE_LEDGER_VERIFICATION_6.md -->

# Reference ledger — verification batch 6

Date: 2026-10-29.

Six reference records were checked against publication/publisher evidence and marked verified: Imbens and Kalyanaraman (2012); Abadie and Gardeazabal (2003); Ding and VanderWeele (2016); Lipsitch, Tchetgen Tchetgen and Cohen (2010); Tchetgen Tchetgen (2014); and Roth, Sant'Anna, Bilinski and Poe (2023).

Each record in `reference_ledger.csv` includes a publisher DOI or PubMed link and a provenance note. The ledger now has **55 verified** and **155 pending** of 210 citation strings. Other references have not been promoted without evidence. Manuscripts, experiments, and numerical results remain unchanged.

The bibliography is not yet fully verified; citation variants and pending references require further review.

---

<!-- Original file: REFERENCE_LEDGER_VERIFICATION_7.md -->

# Reference ledger verification — batch 7

Date: 2026-10-29.

Six journal references were checked against publication metadata and updated with source evidence: Gelman and Imbens (2019), Rubin (1976), Little (1988), Sun and Abraham (2021), Callaway and Sant'Anna (2021), and Bertrand, Duflo and Mullainathan (2004).

The ledger contains **55 verified** and **155 pending** distinct citation strings. Each newly verified record includes its journal DOI and a verification note.

This batch checks individual bibliographic metadata only. It does not certify causal identification assumptions, manuscript numeric claims, or all remaining bibliography entries. No article or simulation content was modified.

---

<!-- Original file: REFERENCE_LEDGER_REMAINING_BULK_1.md -->

# Bibliography verification — remaining-reference bulk batch 1

Date: 2026-10-30.

This batch checked 20 pending citations from the 20-part Causal Inference in Statistics series against journal and publication-index metadata. The sources cover heterogeneity, treatment rules, Bayesian inference, sensitivity analysis, missing data, and transportability.

Two manuscript corrections were necessary:
- Part 12: Hirano and Porter (2009), *Asymptotics for Statistical Treatment Rules*, DOI corrected to **10.3982/ECTA6630**.
- Part 16: Greenland (1996), *Basic Methods for Sensitivity Analysis of Biases*, DOI corrected to **10.1093/ije/25.6.1107-a**.

Both corrected identifiers were synchronized with their reference-ledger records.

The ledger now records **156 verified** and **54 pending** citation strings (210 total). Verification evidence URLs are stored with each of the 20 entries. Entries not checked in this batch remain pending.

The audit does not certify all bibliography records or imply that checking publication details validates causal assumptions. No simulation code or numerical results were altered.

---

<!-- Original file: REFERENCE_LEDGER_REMAINING_BULK_2.md -->

# Bibliography remaining-reference verification — batch 2

Date: 2026-10-30.

Eleven previously pending reference strings were updated with source links and publication-metadata notes. The checked entries concern longitudinal g-methods, heterogeneous treatment effects, semiparametric estimation, mediation, sensitivity analysis, and transportability.

References included: McGrath et al. (2020), Naimi et al. (2017), Taubman et al. (2009), Young et al. (2011), Belloni et al. (2014), Chernozhukov/Newey/Singh (2022), Daniel et al. (2015), Tipton (2013), Kitagawa/Tetenov (2018), Flanders et al. (2011), and Robinson (1988).

One candidate (Athey and Imbens 2016) was already marked verified and therefore was not counted or modified in this batch.

## Ledger status
- Verified: 167
- Pending: 43
- Total citation strings: 210

Verification notes and URLs are recorded individually in reference_ledger.csv. There were no edits to manuscripts, simulation code, or numerical data in this PR.

---

<!-- Original file: REFERENCE_LEDGER_REMAINING_BULK_3.md -->

# Bibliography reference audit — remaining batch 3

Date: 2026-10-30.

Six pending entries have been matched with independent publisher, scholarly-index, or institutional records. Evidence URLs and verification details are recorded in `reference_ledger.csv`.

- Aronow and Middleton (2013): De Gruyter / RePEc journal metadata (year, title, authors, volume, issue, pages, DOI).
- Bayarri and Berger (2004): Duke institutional bibliographic listing (title, journal, volume, issue, pages and DOI).
- Gelman and Hill (2007): Cambridge University Press title, author, first-edition publication details and DOI.
- Wooldridge (2010): MIT Press second-edition book record.
- Tsiatis (2006): Springer book metadata, including DOI.
- Chernozhukov et al. (2023): NBER working paper 24678, revised February 2023. **Scope limitation:** this source independently establishes the 2023 revision, not necessarily every field of the published journal-version citation; that distinction should be checked in the final audit.

## Status

Verified: 173; pending: 37; total citation strings: 210.

This limited batch intentionally avoids promoting unexamined citations. The residual set includes historical and edited-volume sources that require closer examination. No simulations, figures, or manuscript results are altered.


## Additional historical verification and correction reports

- [REFERENCE_LEDGER_BULK_25.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_BULK_25.md)
- [REFERENCE_LEDGER_BULK_DOI_TRIAGE.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_BULK_DOI_TRIAGE.md)
- [REFERENCE_LEDGER_BULK_NEXT.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_BULK_NEXT.md)
- [REFERENCE_LEDGER_CITATION_CORRECTIONS.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_CITATION_CORRECTIONS.md)
- [REFERENCE_LEDGER_LAST_SIX.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_LAST_SIX.md)
- [REFERENCE_LEDGER_SOURCE_BATCH_19.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_SOURCE_BATCH_19.md)
- [REFERENCE_LEDGER_SOURCE_BATCH_22.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/9881d371598fa5b15629fcf86a46b0b12fc84a2d/causal_inference_statistics/REFERENCE_LEDGER_SOURCE_BATCH_22.md)

---

<!-- Original file: REFERENCE_LEDGER_BULK_25.md -->

# Bibliography audit — 25-reference bulk verification

Date: 2026-10-29.

## Verification scope

Twenty-five previously pending journal citations were matched against publisher, journal, PubMed, or recognized institutional publication metadata. Each is marked **verified** in `reference_ledger.csv`, with an individual evidence URL and note covering its author/title, publication year, volume/issue, or page range.

The batch spans five groups:

- **Experimental design and causal foundations (7):** Freedman (2008), Holland (1986), Lin (2013), Rosenbaum and Rubin (1983), Rubin (1974), Horvitz and Thompson (1952), White (1980).
- **Matching, propensity scores and survey methods (11):** Austin (2009), Abadie and Imbens (2006, 2008), Caliendo and Kopeinig (2008), Ho et al. (2007), King and Nielsen (2019), Stuart (2010), Rosenbaum and Rubin (1985), Austin (2011), Kang and Schafer (2007), Imbens (2004).
- **Causal graphs and selection (2):** Pearl (1995); Hernán, Hernández-Díaz and Robins (2004).
- **Weighting and overlap (4):** Cole and Hernán (2008), Crump et al. (2009), Lunceford and Davidian (2004), Li, Morgan and Zaslavsky (2018).
- **Positivity (1):** Westreich and Cole (2010).

These groups total 25 distinct citations. The `verified_source` field contains a primary publisher/journal URL where available; the alternative sources are PubMed or institutional publication records. The `verification_note` field records what was matched. This PR does not alter their manuscript text because no definite metadata errors were found among these 25 checked citations.

## Deferred issue

Cochran (1965), *The Planning of Observational Studies of Human Populations*, is cited in the series with pages 234–266. Oxford Academic and Wiley's article record lists pages **234–255**, while some scholarly citations include the subsequent discussion through page 266. It remains pending until the citation convention is explicitly chosen; it was **not** counted among the 25 verified entries.

## Status

Ledger after this PR: **80 verified / 130 pending** distinct citation strings. Verifying one citation string does not automatically validate differently worded editions of the same work. The overall bibliography is not yet fully certified.

Remaining work should proceed in batches of 20–30 with similarly explicit source evidence, then audit mathematical notation and reproducible figures.

---

<!-- Original file: REFERENCE_LEDGER_BULK_DOI_TRIAGE.md -->

# Bibliography bulk audit — 25 DOI-linked citations

Date: 2026-10-29.

This batch triages **25** pending DOI-bearing citations covering matching, instrumental variables, regression discontinuity, synthetic controls, G-methods and semiparametric inference.

All 25 now have status `doi_linked`, each with its DOI URL preserved in the evidence field. This means an identifier is available for metadata validation; it **does not** mean author, title, volume, page range and year have all been independently checked. Such records must remain outside the verified count until those checks pass.

Individually cross-checked in this pass include:
- Abadie and Imbens (2011), *Journal of Business & Economic Statistics* 29(1), 1–11, via Taylor & Francis
- Lechner (2011), *Foundations and Trends in Econometrics* 4(3), 165–224, via publisher record
- Thistlethwaite and Campbell (1960), *Journal of Educational Psychology* 51(6), 309–317, via indexed bibliographic record
- Arkhangelsky et al. (2021), *American Economic Review* 111(12), 4088–4118, via AEA
- Ben-Michael et al. (2021), *JASA* 116(536), 1789–1803, via Taylor & Francis
- Doudchenko and Imbens (2016), NBER Working Paper 22791
- Xu (2017), *Political Analysis* 25(1), 57–76, via Cambridge
- Funk et al. (2011), *American Journal of Epidemiology* 173(7), 761–767, via PubMed
- Murphy (2003), *JRSS Series B* 65(2), 331–355, via Oxford (present elsewhere in series)

No unsupported DOI guess was inserted; the 25 rows already had their identifiers in the manuscripts. The changes move them into a separately actionable category for metadata review.

## Ledger status

- 111 verified
- 25 DOI-linked, awaiting full field-level verification
- 74 pending without processing in this batch

Next: use publisher/Crossref metadata to complete the 25 field-level checks and promote only matching entries to verified. Maintain the distinction between linked and verified.

No manuscript, experiment or numerical result was modified.

---

<!-- Original file: REFERENCE_LEDGER_BULK_NEXT.md -->

# Bibliography bulk verification — 25 additional references

Date: 2026-10-29.

Twenty-five pending citation records were updated with publication evidence and verification notes. These cover causal inference foundations, IV identification, difference-in-differences, regression discontinuity, mediation, and classic monographs.

Each verified ledger row records a supporting publisher, journal, indexed-publication, or institutional source URL. This PR updates only `reference_ledger.csv` and this audit note; it does not change experiments, numerical outputs or manuscript arguments.

## Verification scope

The source records include Princeton University Press, Cambridge University Press, Springer, the American Economic Association, Oxford Academic, Wiley, Elsevier, the Institute of Mathematical Statistics, PubMed, and institutional publication archives.

The entries include Abadie (2005); Pearl (2009); Rosenbaum (2002); Rubin (2005); Imbens and Rubin (2015); Angrist and Krueger (1991); Bound et al. (1995); Angrist, Imbens and Rubin (1996); Imbens and Angrist (1994); Moreira (2003); Staiger and Stock (1997); Hernán and Robins (2006); Duflo et al. (2007); Goodman-Bacon (2021); de Chaisemartin and D'Haultfœuille (2020); Imbens and Wooldridge (2009); Sant'Anna and Zhao (2020); Anderson and Rubin (1949); Hahn et al. (2001); Calonico et al. (2014); Cattaneo, Idrobo and Titiunik (2019); Pearl (2014); Elwert and Winship (2014); Westreich and Greenland (2013); and Angrist and Pischke (2009).

## Status

The ledger now contains **111 verified** and **99 pending** citation strings out of 210. Sources and metadata fields for the remaining entries still need verification, and citation variants for the same work may require normalization.

This is bibliographic verification, not proof of causal identification or numerical correctness. The earlier simulation and manuscript audits are separate.

---

<!-- Original file: REFERENCE_LEDGER_CITATION_CORRECTIONS.md -->

# Causal inference bibliography — publication metadata corrections

Date: 2026-10-30.

## Corrections made

1. **Cochran (1965)**, DOI [10.2307/2344179](https://academic.oup.com/jrsssa/article/128/2/234/7102736): change the article's pages from 234–266 to the publisher's 234–255. The later pages contain discussion published as a separate item. Updated Parts 1 and 2.
2. **Rosenbaum (1987)**, *The Role of a Second Control Group in an Observational Study*: correct the DOI from 10.1214/ss/1177013224 to [10.1214/ss/1177013232](https://doi.org/10.1214/ss/1177013232), based on [the author's publication listing](https://sites.google.com/view/paul-r-rosenbaum/quasi-experiments-campbell). Updated Part 17.
3. **Chernozhukov, Demirer, Duflo and Fernández-Val**: the original 2023 *Journal of Political Economy* entry has an unrelated DOI (10.1086/722086 belongs to Salvanes, Willage and Willén, *Journal of Labor Economics*). Updated Part 20 to the actual 2025 final [*Econometrica* publication](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA19303), volume 93 issue 4 pages 1121–1164, with its full Fisher–Schultz Lecture title and DOI 10.3982/ECTA19303. The revised 2023 working paper is a different version and would require its own explicit citation.

## Ledger consistency

- The two changed canonical citation texts have newly computed FNV-1a reference IDs. The Rosenbaum ID is unchanged because the canonicalization deliberately strips URLs.
- The `reference_ledger.csv` and `reference_occurrences.csv` identifiers have been updated consistently with the modified articles.
- There are 210 unique citation strings and 300 recorded occurrences, with **207 verified and 3 pending** entries.
- No numerical experiments, figures or analytical arguments changed.

## Still pending

The remaining records concern Hájek (1971), Spirtes–Glymour–Scheines (2000/2001 second edition), and the Zivich–Cole–Westreich (2022) citation. These need direct publication-version or bibliographic identity checks. They remain pending rather than being promoted without evidence.

---

<!-- Original file: REFERENCE_LEDGER_LAST_SIX.md -->

# Reference ledger — historical and book source batch

Date: 2026-10-30.

## Verified metadata

Fifteen references were matched to original publisher pages, trusted library catalogues, journal issue records or institutional metadata. Each ledger row has a direct evidence URL and verification note. This certifies bibliographic metadata only, not manuscript claims or experiment reproducibility.

1. `5e5f86fabe10c8ac`: WorldCat first edition Fisher 1935 Oliver and Boyd. Source: https://search.worldcat.org/title/The-design-of-experiments/oclc/2417943
2. `be897d12ef69e453`: CiNii IMS Kang Schafer 2007 Statistical Science 22(4) DOI. Source: https://cir.nii.ac.jp/crid/1362544420582650880
3. `1b9471812874d5db`: WorldCat Kish 1965 Wiley book bibliographic record. Source: https://search.worldcat.org/title/Survey-sampling/oclc/569253346
4. `9ed2bb04445de7b7`: WorldCat VanderWeele 2015 Oxford book catalogue. Source: https://search.worldcat.org/title/Explanation-in-causal-inference-%3A-methods-for-mediation-and-interaction/oclc/913231727
5. `67c6902a0760ef6b`: JSTOR Journal of Business 1990 63(1) part 2 S125-S140. Source: https://www.jstor.org/stable/i340515
6. `7c78e50f3ec4de7b`: Statistica Sinica official 2001 volume 11 issue 4 table of contents pages 920-936. Source: https://www3.stat.sinica.edu.tw/statistica/j11n4/11-4.htm
7. `1ffc57dc35b3113f`: Econometrica Frisch Waugh 1933 original DOI. Source: https://doi.org/10.2307/1907330
8. `43ee0207e4652c95`: SIAM reference lists Neyman 1959 Cramer volume pages 213-234. Source: https://epubs.siam.org/doi/10.1137/1121003
9. `a658db6a23cce3c1`: Routledge Gustafson Bayesian partially identified models book metadata. Source: https://www.routledge.com/Bayesian-Inference-for-Partially-Identified-Models-Exploring-the-Limits-of-Limited-Data/Gustafson/p/book/9780367570538
10. `778944a50e4e4caa`: National Diet Library Robins 1986 Mathematical Modelling 7(9-12) 1393-1512. Source: https://ndlsearch.ndl.go.jp/books/R100000136-I1360011143883724544
11. `5d4d8bef9a29a6a7`: Springer van der Laan Robins 2003 book DOI. Source: https://link.springer.com/book/10.1007/978-0-387-21700-0
12. `b7ca8949a556e668`: SAGE Petersen et al 2012 positivity paper DOI. Source: https://journals.sagepub.com/doi/10.1177/0962280210386207
13. `286afdab45c24734`: Oxford JNCI Cornfield et al 1959 volume 22 issue 1 pages 173-203. Source: https://doi.org/10.1093/jnci/22.1.173
14. `8a0aeb1902ba40e9`: Routledge Schafer book copyright 1997 Chapman and Hall. Source: https://www.routledge.com/Analysis-of-Incomplete-Multivariate-Data/Schafer/p/book/9780367803025
15. `062025e4ebb9f9b4`: Springer Second Seattle Symposium Robins 2004 chapter pages 189-326. Source: https://link.springer.com/book/10.1007/978-1-4419-9076-1

## Counts

- Before: 189 verified, 21 pending, 210 distinct citation strings.
- After: **204 verified, 6 pending, 210 distinct citation strings**.

## Remaining and known defects

- `57e976391e403909` — Cochran, W. G. (1965). The Planning of Observational Studies of Human Populations. *Journal of the Royal Statistical Society: Series A*, 128(2), 234–266. https://doi.org/10.2307/2344179
- `975372e382093237` — Hajek, J. (1971). Comment on 'An Essay on the Logical Foundations of Survey Sampling'. In V. P. Godambe and D. A. Sprott (eds.), *Foundations of Statistical Inference*. Holt, Rinehart and Winston.
- `5bf3761043916309` — Spirtes, P., Glymour, C. and Scheines, R. (2000). *Causation, Prediction, and Search*, 2nd edition. MIT Press.
- `78055c6653d6daa2` — Rosenbaum, P. R. (1987). The Role of a Second Control Group in an Observational Study. *Statistical Science*, 2(3), 292–306. https://doi.org/10.1214/ss/1177013224
- `415d64b8a308f7f9` — Zivich, P. N., Cole, S. R. and Westreich, D. (2022). Transportability and Generalizability of Causal Effects: A Practical Guide. *American Journal of Epidemiology*, 191(4), 722–728.
- `3a50df32bb911eae` — Chernozhukov, V., Demirer, M., Duflo, E. and Fernández-Val, I. (2023). Generic Machine Learning Inference on Heterogeneous Treatment Effects in Randomized Experiments. *Journal of Political Economy*, 131(7), 1805–1851. https://doi.org/10.1086/722086

The remaining six are deliberately not promoted. Specific discrepancies to resolve:

1. **Cochran (1965)**: The DOI `10.2307/2344179` identifies the article at pages **234–255**; the ledger citation says 234–266, which includes a separate discussion (Oxford Academic issue listing). Correct the article bibliography in all occurrences and regenerate deterministic ledger IDs.
2. **Chernozhukov et al. (2023)**: DOI `10.1086/722086` actually identifies Salvanes, Willage and Willén's *The Effect of Labor Market Shocks across the Life Cycle* in *Journal of Labor Economics* (2024), not the cited causal-ML paper. The causal-ML study's final published version is in *Econometrica* **93(4), 1121–1164 (2025)**, DOI `10.3982/ECTA19303`, under the expanded title beginning *Fisher–Schultz Lecture: Generic Machine Learning Inference...*. Resolve whether the article intends the 2023 working-paper revision or the 2025 version of record; correct every affected bibliography entry accordingly.
3. **Rosenbaum (1987)**: The ledger DOI `10.1214/ss/1177013224` appears inconsistent with the author's publication list, which links the paper to `10.1214/ss/1177013232`. Confirm article versus discussion pagination and DOI before promotion.
4. **Spirtes et al. (2000)**: second-edition copyright 2000 is supported by library records, but MIT Press's current second-edition listing uses a 2001 publication date. State which edition/printing is intended.
5. **Hájek (1971)** and **Zivich et al. (2022)**: require direct source-to-citation reconciliation rather than guessing publication details.

No manuscript text, figures, simulations, or existing citation metadata was changed in this PR. The defects above are documented for a focused correction PR.

---

<!-- Original file: REFERENCE_LEDGER_SOURCE_BATCH_19.md -->

# Bibliography audit — source-backed batch of 19

Date: 2026-10-30.

Nineteen pending citation records were checked against publisher article pages, publisher DOI resolution records, JSTOR issue metadata, or PubMed bibliographic listings. Each ledger row records a source URL and concise verification scope. The checks concern author/title, year, journal, volume/issue, pages and DOI where shown by the source; they do not independently validate manuscript claims or reproduce any published result.

## Verified records

1. Freedman, D. A — [evidence](https://www.sciencedirect.com/science/article/pii/S019688580700005X). Elsevier article: Freedman 2008 Advances in Applied Mathematics 40(2) 180-193 DOI.
2. Holland, P. W — [evidence](https://www.tandfonline.com/doi/abs/10.1080/01621459.1986.10478354). Publisher JASA: Holland 1986 volume 81 issue 396 pages 945-960 DOI.
3. Lin, W. (2013) — [evidence](https://doi.org/10.1214/12-AOAS583). IMS Annals of Applied Statistics: Lin 2013 title author and DOI metadata.
4. Rosenbaum, P. R — [evidence](https://academic.oup.com/biomet/article-abstract/70/1/41/240879). Oxford Biometrika: Rosenbaum Rubin 1983 70(1) 41-55 DOI.
5. Rubin, D. B — [evidence](https://doi.org/10.1037/h0037350). APA Journal of Educational Psychology: Rubin 1974 66(5) 688-701 DOI.
6. White, H. (1980) — [evidence](https://www.jstor.org/stable/i332747). JSTOR Econometrica issue: White 1980 48(4) 817-838; DOI in citation.
7. Abadie, A. and Imbens, G — [evidence](https://onlinelibrary.wiley.com/doi/10.1111/j.1468-0262.2006.00655.x). Wiley Econometrica: Abadie Imbens 2006 volume 74 pages 235-267 DOI.
8. Abadie, A. and Imbens, G — [evidence](https://onlinelibrary.wiley.com/doi/10.3982/ECTA6474). Wiley Econometrica: Abadie Imbens 2008 volume 76 pages 1537-1557 DOI.
9. Austin, P. C — [evidence](https://onlinelibrary.wiley.com/doi/10.1002/sim.3697). Wiley Statistics in Medicine: Austin 2009 volume 28 pages 3083-3107 DOI.
10. Austin, P. C — [evidence](https://www.tandfonline.com/doi/abs/10.1080/00273171.2011.568786). Publisher Multivariate Behavioral Research: Austin 2011 46(3) 399-424 DOI.
11. Caliendo, M. and Kopeinig, S — [evidence](https://onlinelibrary.wiley.com/doi/10.1111/j.1467-6419.2007.00527.x). Wiley Journal of Economic Surveys: Caliendo Kopeinig 2008 volume 22 pages 31-72 DOI.
12. Ho, D. E., Imai, K., King, G — [evidence](https://doi.org/10.1093/PAN/MPL013). Cambridge Political Analysis record: Ho Imai King Stuart 2007 15(3) 199-236 DOI.
13. Imbens, G. W — [evidence](https://doi.org/10.1162/003465304323023651). MIT Press Review of Economics and Statistics: Imbens 2004 86(1) 4-29 DOI.
14. King, G. and Nielsen, R — [evidence](https://www.cambridge.org/core/journals/political-analysis/article/abs/why-propensity-scores-should-not-be-used-for-matching/94DDE7ED8E2A796B693096EB714BE68B). Cambridge Political Analysis: King Nielsen 2019 27(4) 435-454 DOI.
15. Rosenbaum, P. R — [evidence](https://www.tandfonline.com/doi/abs/10.1080/00031305.1985.10479383). Publisher American Statistician: Rosenbaum Rubin 1985 volume 39 issue 1 DOI.
16. Stuart, E. A — [evidence](https://pubmed.ncbi.nlm.nih.gov/20871802/). PubMed Stuart 2010 Statistical Science 25(1) 1-21 DOI.
17. Cole, S. R — [evidence](https://doi.org/10.1093/aje/kwn164). Oxford American Journal of Epidemiology: Cole Hernan 2008 168(6) 656-664 DOI.
18. Crump, R. K., Hotz, V — [evidence](https://doi.org/10.1093/biomet/asn055). Oxford Biometrika: Crump Hotz Imbens Mitnik 2009 96(1) 187-199 DOI.
19. Horvitz, D. G — [evidence](https://www.tandfonline.com/doi/abs/10.1080/01621459.1952.10483446). Publisher JASA: Horvitz Thompson 1952 47(260) 663-685 DOI.

## Ledger status

- Before: 148 verified, 62 pending, 210 distinct citation strings.
- After: **167 verified, 43 pending, 210 distinct citation strings**.

This batch changes only ledger provenance and this report. No article text, figures, simulations, datasets or citation DOI strings were altered. The remaining 43 entries include older books, edited-volume chapters and other records requiring individual publication-version checks. Verification is not a substitute for a full source-to-claim audit.

---

<!-- Original file: REFERENCE_LEDGER_SOURCE_BATCH_22.md -->

# Bibliography audit — publisher and institutional batch of 22

Date: 2026-10-30.

## Scope

Twenty-two previously pending bibliography records have been reconciled to publisher article pages, original-book records, authoritative institutional catalogues, or PubMed. Each verification note identifies the bibliographic fields supported by its evidence URL. This check is about reference metadata and is not a source-to-claim or reproducibility audit.

## Record-level evidence

1. `bbc1d9336335e283` — Li, F., Morgan, K. L. and Zaslavsky, A. M. (2018). Balancing Covariates via Propensity Score Weighting. *Journal of the American Statistical Association*, 113(521), 390–400. https://doi.org/10.1080/01621459.2016.1260466
   - Evidence: https://www.tandfonline.com/doi/abs/10.1080/01621459.2016.1260466
   - Check: Publisher JASA 2018 113(521) 390-400; DOI and authors confirmed.

2. `9597d152374168fc` — Lunceford, J. K. and Davidian, M. (2004). Stratification and Weighting via the Propensity Score in Estimation of Causal Treatment Effects: A Comparative Study. *Statistics in Medicine*, 23(19), 2937–2960. https://doi.org/10.1002/sim.1903
   - Evidence: https://onlinelibrary.wiley.com/doi/10.1002/sim.1903/full
   - Check: Wiley Statistics in Medicine 2004 23(19) 2937-2960; authors title DOI.

3. `2ed7b8e980462d15` — Stürmer, T., Rothman, K. J., Avorn, J. and Glynn, R. J. (2010). Treatment Effects in the Presence of Unmeasured Confounding: Dealing with Observations in the Tails of the Propensity Score Distribution—A Simulation Study. *American Journal of Epidemiology*, 172(7), 843–854. https://doi.org/10.1093/aje/kwq198
   - Evidence: https://doi.org/10.1093/aje/kwq198
   - Check: Oxford AJE 2010 172(7) 843-854; authors and DOI.

4. `d5bf56a6ddfa1837` — Westreich, D. and Cole, S. R. (2010). Invited Commentary: Positivity in Practice. *American Journal of Epidemiology*, 171(6), 674–677. https://doi.org/10.1093/aje/kwp436
   - Evidence: https://doi.org/10.1093/aje/kwp436
   - Check: Oxford AJE 2010 171(6) 674-677; commentary and DOI.

5. `c7d0141c3fcdaad8` — Greenland, S., Pearl, J. and Robins, J. M. (1999). Causal Diagrams for Epidemiologic Research. *Epidemiology*, 10(1), 37–48. https://www.jstor.org/stable/3702180
   - Evidence: https://pubmed.ncbi.nlm.nih.gov/9888278/
   - Check: PubMed Greenland Pearl Robins 1999 Epidemiology 10(1) 37-48.

6. `89a5c82075868340` — Hernán, M. A., Hernández-Díaz, S. and Robins, J. M. (2004). A Structural Approach to Selection Bias. *Epidemiology*, 15(5), 615–625. https://doi.org/10.1097/01.ede.0000135174.63482.43
   - Evidence: https://pubmed.ncbi.nlm.nih.gov/15308962/
   - Check: PubMed Hernan Hernandez-Diaz Robins 2004 Epidemiology 15(5) 615-625.

7. `89c2741b8a3959d1` — Pearl, J. (1995). Causal Diagrams for Empirical Research. *Biometrika*, 82(4), 669–688. https://doi.org/10.1093/biomet/82.4.669
   - Evidence: https://doi.org/10.1093/biomet/82.4.669
   - Check: Oxford Biometrika Pearl 1995 82(4) 669-688 DOI.

8. `91726831934b1cb5` — Chernozhukov, V. et al. (2018). Double/debiased Machine Learning for Treatment and Structural Parameters. *Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097
   - Evidence: https://academic.oup.com/ectj/article/21/1/C1/5056401
   - Check: Oxford Econometrics Journal 2018 21(1) C1-C68; DOI.

9. `3ba13b2fb4169046` — Farrell, M. H. (2015). Robust Inference on Average Treatment Effects with Possibly More Covariates than Observations. *Journal of Econometrics*, 189(1), 1–23. https://doi.org/10.1016/j.jeconom.2015.06.017
   - Evidence: https://www.sciencedirect.com/science/article/pii/S0304407615001864
   - Check: Elsevier Journal of Econometrics Farrell 2015 189(1) 1-23 DOI.

10. `a785d0ae711c7a18` — Newey, W. K. (1994). The Asymptotic Variance of Semiparametric Estimators. *Econometrica*, 62(6), 1349–1382. https://doi.org/10.2307/2951752
   - Evidence: https://ideas.repec.org/a/ecm/emetrp/v62y1994i6p1349-82.html
   - Check: Econometric Society indexed record Newey 1994 62(6) 1349-1382.

11. `c9e282aa2d2acb12` — Dawid, A. P. (2000). Causal Inference without Counterfactuals. *Journal of the American Statistical Association*, 95(450), 407–424. https://doi.org/10.1080/01621459.2000.10474210
   - Evidence: https://www.tandfonline.com/doi/abs/10.1080/01621459.2000.10474210
   - Check: Publisher JASA Dawid 2000 95(450) 407-424 DOI.

12. `52e6a51ef45e1ba9` — Imbens, G. W. (2003). Sensitivity to Exogeneity Assumptions in Program Evaluation. *American Economic Review*, 93(2), 126–132. https://doi.org/10.1257/000282803321946921
   - Evidence: https://pubs.aeaweb.org/doi/10.1257/000282803321946921
   - Check: AEA American Economic Review Imbens 2003 93(2) 126-132.

13. `8b3f317d7220dd8b` — Schneeweiss, S. (2006). Sensitivity Analysis and External Adjustment for Unmeasured Confounders in Epidemiologic Database Studies of Therapeutics. *Pharmacoepidemiology and Drug Safety*, 15(5), 291–303. https://doi.org/10.1002/pds.1200
   - Evidence: https://onlinelibrary.wiley.com/doi/10.1002/pds.1200
   - Check: Wiley Schneeweiss 2006 Pharmacoepidemiology Drug Safety DOI.

14. `844d9d9e9c88b02a` — Shi, X., Miao, W. and Tchetgen Tchetgen, E. J. (2020). A Selective Review of Negative Control Methods in Epidemiology. *Current Epidemiology Reports*, 7, 190–202. https://doi.org/10.1007/s40471-020-00243-4
   - Evidence: https://pubmed.ncbi.nlm.nih.gov/33996381/
   - Check: PubMed Shi Miao Tchetgen Tchetgen 2020 Curr Epidemiology Rep 7(4) 190-202.

15. `4102cb109161359f` — Daniel, R. M., Kenward, M. G., Cousens, S. N. and De Stavola, B. L. (2012). Using Causal Diagrams to Guide Analysis in Missing Data Problems. *Statistical Methods in Medical Research*, 21(3), 243–256. https://doi.org/10.1177/0962280210394469
   - Evidence: https://journals.sagepub.com/doi/10.1177/0962280210394469
   - Check: SAGE Daniel Kenward Cousens De Stavola 2012 SMMR DOI.

16. `c07afd02fd780428` — Stuart, E. A., Cole, S. R., Bradshaw, C. P. and Leaf, P. J. (2011). The Use of Propensity Scores to Assess the Generalizability of Results from Randomized Trials. *Journal of the Royal Statistical Society: Series A*, 174(2), 369–386. https://doi.org/10.1111/j.1467-985X.2010.00673.x
   - Evidence: https://pmc.ncbi.nlm.nih.gov/articles/PMC4051511/
   - Check: PMC Stuart Cole Bradshaw Leaf 2011 JRSS A publication metadata.

17. `d06260a6c8669653` — Bansak, K., Hainmueller, J., Hopkins, D. J. and Yamamoto, T. (2018). The Number of Choice Tasks and Survey Satisficing in Conjoint Experiments. *Political Analysis*, 26(1), 112–119. https://doi.org/10.1017/pan.2017.40
   - Evidence: https://www.cambridge.org/core/journals/political-analysis/article/number-of-choice-tasks-and-survey-satisficing-in-conjoint-experiments/5BBACB75CF59C10E1B42AB20D9F085F0
   - Check: Cambridge Political Analysis Bansak et al 2018 26(1) 112-119 DOI.

18. `4854e1497c5e453a` — van der Vaart, A. W. (1998). *Asymptotic Statistics*. Cambridge University Press.
   - Evidence: https://www.cambridge.org/core/books/asymptotic-statistics/A3C7DAD3F7E66A1FA60E9C8FE132EE1D
   - Check: Cambridge van der Vaart Asymptotic Statistics 1998 book record.

19. `7f2bd4138356e02e` — Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd edition. Chapman & Hall/CRC.
   - Evidence: https://www.routledge.com/Bayesian-Data-Analysis/Gelman-Carlin-Stern-Dunson-Vehtari-Rubin/p/book/9781439840955
   - Check: Routledge CRC Bayesian Data Analysis 3rd edition copyright 2013.

20. `bf7f4f4c1d8b0ad1` — Manski, C. F. (2007). *Identification for Prediction and Decision*. Harvard University Press.
   - Evidence: https://www.jstor.org/stable/j.ctv219kxm0
   - Check: JSTOR Harvard University Press Manski 2007 monograph.

21. `6f15dc32cf687149` — Spiegelhalter, D. J., Abrams, K. R. and Myles, J. P. (2004). *Bayesian Approaches to Clinical Trials and Health-Care Evaluation*. Wiley.
   - Evidence: https://onlinelibrary.wiley.com/book/10.1002/0470092602
   - Check: Wiley Spiegelhalter Abrams Myles 2004 monograph.

22. `fa05789e8df0d182` — Angrist, J. D. and Pischke, J.-S. (2009). *Mostly Harmless Econometrics*. Princeton University Press.
   - Evidence: https://cep.lse.ac.uk/_NEW/PUBLICATIONS/abstract.asp?index=6614
   - Check: LSE institutional catalog Angrist Pischke 2009 Princeton monograph.

## Outcome

- Before: 167 verified, 43 pending, 210 distinct citation strings.
- After: **189 verified, 21 pending, 210 distinct citation strings**.
- Article text, DOI strings, numerical experiments and figures are unchanged.

## Held back

The MIT Press catalogue for Spirtes, Glymour and Scheines' *Causation, Prediction, and Search* displays a 2001 publication date for the second edition, while the 2000 copyright/edition appears in library catalogue records. This is an edition/printing provenance issue requiring explicit citation treatment, not automatic verification. Other remaining historical articles and chapters also require careful bibliographic checks.

