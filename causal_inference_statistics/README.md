# Causal Inference in Statistics

Public computational companion to the twenty-part causal inference series. This directory contains the simulations, archived numerical tables, scientific reviews and reference verification evidence. Full manuscripts are maintained in the private [editorial repository](https://github.com/DiogoRibeiro7/research-articles-medium/tree/main/series/causal-inference-in-statistics); the public `article.md` files preserve historical paths as compatibility notices.

## Research and reproduction

- [Series archive inventory](SERIES_ARCHIVE_INVENTORY.md): 32 archived numerical tables (309 rows), checked for structural completeness.
- [Consolidated reproducibility audit](REPRODUCIBILITY_AUDIT.md): 21 independently reproduced tables (221 rows), including the Part 13 nuisance validation. This is a narrower scope than the inventory.
- [Detailed reproducibility reports](REPRODUCIBILITY_AUDIT_DETAILS.md): the five original independent primary-experiment audits.
- [Historical numerical audit reports](NUMERICAL_AUDIT_HISTORY.md): preliminary checks, manuscript comparisons and recorded corrections.
- [Causal identification and scientific methods review](SCIENTIFIC_METHODS_REVIEW.md): historical findings and recommendations for Parts 1–10, not a current implementation tracker.
- [Selected claims-to-evidence audit](CLAIM_EVIDENCE_AUDIT.md): selected methodological propositions across Parts 1–20.

Run from the repository root:

```bash
python causal_inference_statistics/check_causal_series_inventory.py
python verify_causal_series.py
python causal_inference_statistics/validate_reference_ledger.py
```

To rerun the primary experiments and Part 13 validation in isolation, install the numerical dependencies described in the reproducibility audit and execute `python verify_causal_series.py --recompute`. Neither fixed-seed reproduction nor a valid table schema establishes causal identification or external validity.

## Bibliography and provenance

- [Reference ledger guide](REFERENCE_LEDGER_README.md): canonical CSVs, validation commands and manuscript-dependent checks.
- [Historical bibliography and DOI audits](BIBLIOGRAPHY_AUDIT_HISTORY.md) and [ledger batch history](REFERENCE_LEDGER_BATCH_HISTORY.md): original audit findings and immutable source links.
- [Final reference resolution](REFERENCE_LEDGER_FINAL_RESOLUTION.md) and [provenance correction](REFERENCE_LEDGER_PROVENANCE_CORRECTION.md): distinct historical records of final checks and an earlier verification-status correction.

Use the canonical CSVs for current reference status rather than historical report totals. Do not regenerate published results or update source data as part of routine documentation maintenance.
