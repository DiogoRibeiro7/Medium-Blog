# Historical reference-ledger reconciliation and verification batches

This archive consolidates ten historical reports, without changing their text or historical counts. The current [reference ledger](reference_ledger.csv) and [occurrence mapping](reference_occurrences.csv) are authoritative for current status. Historical discrepancies, limitations and corrections are intentionally retained. The [ledger guide](REFERENCE_LEDGER_README.md) describes the scope of validation.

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

