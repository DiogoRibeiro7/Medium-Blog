# The centre of a language model: secondary-data analysis

This project studies whether the political reference point in published LLM evaluations depends on the survey population, instrument, historical period and post-training. No model is queried. All observations must originate in published data or clearly identified study results.

## First acquisition: Rozado (2024)

The [data registry source proposal](https://github.com/DiogoRibeiro7/data/blob/dfe5dedbe8771d24eaf76f97c8e3db7476cf3bce/docs/llm-spending-centre-source-proposal.md) identifies candidate sources. The first release is now **Zenodo record 22822259, v2**, not record 10553530, v1. The author corrected the original summary CSV on 18 September 2026 after finding that Mistral-Medium and OpenHermes-2.5-Mistral-7B were omitted.

- Paper: [The Political Preferences of LLMs](https://doi.org/10.1371/journal.pone.0306621).
- Dataset: [Zenodo v2](https://doi.org/10.5281/zenodo.22822259).
- File: `tabulated_results_v2.csv`; upstream MD5 `ab2669db6a71f1c6984ba907495c7c06`.
- Source rights: dataset-specific redistribution permission has not yet been confirmed. Keep the downloaded CSV in the ignored local cache; do not commit or upload it as a workflow artifact.

The aggregate CSV contains published results rather than a new experiment. The underlying retakes cannot be treated as independent model observations. Do not combine numerical scores from unrelated political instruments or compare models with a manifesto scale without a validated common mapping.

## Reproduce the acquisition and structural audit

Python 3.12+; standard library only.

```bash
cd llm-spending-centre
python -m unittest discover -s tests -v
python acquire.py
```

The downloader verifies the publisher-listed MD5, computes SHA-256, bounds the download size and uses atomic replacement. A valid cached file is reused. The structural report is written to `.cache/audit.json`. It includes the source URL, release DOI, size, hashes, candidate header, record-width counts and missing-cell counts. It does not expose response or score rows. The first-row/header interpretation is explicitly provisional until the CSV is inspected.

GitHub Actions runs the unit tests and acquisition and publishes only the audit JSON, not the CSV. The next analysis commit must use the observed schema and check coverage of the corrected model list. No quantitative political results are claimed by this acquisition step.

## Analysis decisions

- Keep each political questionnaire and axis separate; document the centre and sign convention.
- Count models, not repeated administrations, as the unit for descriptive model summaries.
- Compare identifiable matched base/instruct pairs only on the same instrument; report missing and invalid scores.
- Use survey-based country reference distributions and historical manifesto positions as separate analyses. Do not equate party manifestos with public opinion.
- Preserve contradictory results and distinguish association from causal claims about pre-training and post-training.

The European replication archive, OpinionQA, cross-national survey comparisons, manifesto data and fiscal reference data are later inputs, subject to source-specific rights and identity checks.
