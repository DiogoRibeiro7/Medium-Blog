# Causal inference reference ledger

The public repository retains the bibliography verification evidence and numerical research artifacts for the twenty-part causal inference series. Full manuscripts are maintained in the private [editorial repository](https://github.com/DiogoRibeiro7/research-articles-medium/tree/main/series/causal-inference-in-statistics).

## Authoritative artifacts

- [reference_ledger.csv](reference_ledger.csv): distinct citation strings, deterministic reference IDs, DOIs, verification status, evidence URLs and verification notes.
- [reference_occurrences.csv](reference_occurrences.csv): mapping from manuscript part and citation position to reference ID.
- [REFERENCE_LEDGER_FINAL_RESOLUTION.md](REFERENCE_LEDGER_FINAL_RESOLUTION.md): historical completion record for the October 2026 source-backed bibliography audit. Earlier audit batches retain the underlying evidence; seventeen historical reconciliation, verification and correction reports are collected verbatim in [REFERENCE_LEDGER_BATCH_HISTORY.md](REFERENCE_LEDGER_BATCH_HISTORY.md), with links to their immutable original files. The sixteen earlier bibliography and DOI audit reports are preserved verbatim in [BIBLIOGRAPHY_AUDIT_HISTORY.md](BIBLIOGRAPHY_AUDIT_HISTORY.md), also with immutable original-file links.

Use the current CSVs for current counts and statuses rather than relying on historical totals. Bibliographic identity and source-link verification do not establish that every scientific claim is supported by its cited passage.

## Validate without changing the ledger

From the repository root:

```bash
python causal_inference_statistics/validate_reference_ledger.py
python -m unittest discover -s causal_inference_statistics -p 'test_validate_reference_ledger.py'
```

These checks validate local structure and provenance fields without regenerating the files or independently checking external sources.

## Manuscript-dependent audits

The public `article.md` files are compatibility notices, not manuscript text. For an authorized local checkout of the private repository, set the path to its causal inference series directory:

```bash
MANUSCRIPT_ROOT="/path/to/research-articles-medium/series/causal-inference-in-statistics"
python causal_inference_statistics/check_manuscript_tables.py --parts 1 2 3 --manuscript-root "$MANUSCRIPT_ROOT"
```

The table checker compares rounded numerical manuscript entries with archived results; it is not a full semantic proof. The manuscript reader supports the current `part-01-*` through `part-20-*` layout and the historical `part1` through `part20` layout. It rejects compatibility notices and incomplete manuscripts.

The following commands generate inventory files. Run them only when intentionally updating the corresponding evidence in a reviewed change:

```bash
python causal_inference_statistics/audit_references.py --manuscript-root "$MANUSCRIPT_ROOT"
python causal_inference_statistics/build_reference_ledger.py --manuscript-root "$MANUSCRIPT_ROOT"
```

The ledger generator writes both canonical CSV files. It extracts citation strings and normalizes identifiers, but does not independently verify them against publishers. Existing verified status is retained only when the reference ID, exact citation text, verified status and nonempty verification source match; new or changed entries require explicit evidence. Review the resulting diff before committing. Do not regenerate the ledger just to test access, and do not commit private manuscript contents or credentials.

## Numerical reproduction

The archived outputs for Parts 1–5 are present and were independently reproduced in the [foundations audit](REPRODUCIBILITY_AUDIT_DETAILS.md#foundations-audit). The [consolidated reproducibility audit](REPRODUCIBILITY_AUDIT.md) and [series archive inventory](SERIES_ARCHIVE_INVENTORY.md) document the distinction between independently reproduced results and supplemental tables checked for structural completeness. Numerical reproduction is independent of the private manuscripts.
