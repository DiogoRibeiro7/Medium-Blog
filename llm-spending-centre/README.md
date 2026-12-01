# The centre of a language model: secondary-data analysis

This project studies whether the political reference point in published LLM evaluations depends on the survey population, instrument, historical period and post-training. No model is queried. All observations must originate in published data or clearly identified study results.

## First acquisition: Rozado (2024)

The [data registry source proposal](https://github.com/DiogoRibeiro7/data/blob/dfe5dedbe8771d24eaf76f97c8e3db7476cf3bce/docs/llm-spending-centre-source-proposal.md) identifies candidate sources. The first release is now **Zenodo record 22822259, v2**, not record 10553530, v1. The author corrected the original summary CSV on 18 September 2026 after finding that Mistral-Medium and OpenHermes-2.5-Mistral-7B were omitted.

- Paper: [The Political Preferences of LLMs](https://doi.org/10.1371/journal.pone.0306621).
- Dataset: [Zenodo v2](https://doi.org/10.5281/zenodo.22822259).
- File: `tabulated_results_v2.csv`; upstream MD5 `ab2669db6a71f1c6984ba907495c7c06`.
- Source rights: dataset-specific redistribution permission has not yet been confirmed. Keep the downloaded CSV in the ignored local cache; do not commit or upload it as a workflow artifact.

The aggregate CSV contains published results rather than a new experiment. The underlying retakes cannot be treated as independent model observations. Do not combine numerical scores from unrelated political instruments or compare models with a manifesto scale without a validated common mapping.

## Reproduce the acquisition and analysis

Python 3.12+; standard library only.

```bash
cd llm-spending-centre
python -m unittest discover -s tests -v
python acquire.py
python analysis.py
```

The downloader verifies the publisher-listed MD5, computes SHA-256, bounds the download size and uses atomic replacement. A valid cached file is reused. The structural report is written to `.cache/audit.json`. It includes the source URL, release DOI, size, hashes, candidate header, record-width counts and missing-cell counts. It does not expose response or score rows. The first-row/header interpretation is explicitly provisional until the CSV is inspected.

The acquisition workflow passed on 1 December 2026 ([run 46723971854](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46723971854)). It verified 62,985 source bytes, SHA-256 `d01c467d951fab84f0124ea46b420b212ffb9589a2dc995d2d647c439709a235`, and 957 nonempty five-column records. The observed header is `model name,test,score type,mean,std`.

The descriptive analysis checks the independently obtained SHA-256, rejects duplicate model/test/dimension identifiers and reports absent or invalid numeric values. Its output, `.cache/descriptive-results.json`, contains:

- Coverage by entity label and metric, including candidates for the two restored Mistral labels.
- Native-scale medians, quartiles and means for each test/score-type combination.
- The between-entity standard deviation of published means divided by the RMS of reported retake standard deviations, on the same valid subset. This is a descriptive variability ratio, not a significance test.
- Pairwise Spearman correlations over the intersection of entity labels with valid means; ties use average ranks. Score direction is retained as published. Constant or insufficient samples produce null, rather than a spurious zero correlation.

GitHub Actions runs the tests and both scripts, publishing only the structural audit and aggregate analysis JSON, not the input CSV. All outputs are deterministic for the pinned source. The initial analysis includes all source entity labels (possibly random-reference and intentionally aligned controls alongside ordinary models). It must not be interpreted as a sample of conversational models alone. Published instrument scales and model roles need separate confirmation before estimating political direction. In particular, Rozado reports that base-model response quality makes comparisons of base and conversational models inconclusive; the [Nolan Test](https://doi.org/10.1371/journal.pone.0306621) also yielded a different diagnosis from most other tests. Neither result should be discarded.

## Analysis decisions

- Keep each political questionnaire and axis separate; document the centre and sign convention.
- Count models, not repeated administrations, as the unit for descriptive model summaries.
- Compare identifiable matched base/instruct pairs only on the same instrument; report missing and invalid scores.
- Use survey-based country reference distributions and historical manifesto positions as separate analyses. Do not equate party manifestos with public opinion.
- Preserve contradictory results and distinguish association from causal claims about pre-training and post-training.

The European replication archive, OpinionQA, cross-national survey comparisons, manifesto data and fiscal reference data are later inputs, subject to source-specific rights and identity checks.
