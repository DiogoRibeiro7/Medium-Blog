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
python reference_sensitivity.py
```

The downloader verifies the publisher-listed MD5, computes SHA-256, bounds the download size and uses atomic replacement. A valid cached file is reused. The structural report is written to `.cache/audit.json`. It includes the source URL, release DOI, size, hashes, candidate header, record-width counts and missing-cell counts. It does not expose response or score rows. The first-row/header interpretation is explicitly provisional until the CSV is inspected.

The acquisition workflow passed on 1 December 2026 ([run 46723971854](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46723971854)). It verified 62,985 source bytes, SHA-256 `d01c467d951fab84f0124ea46b420b212ffb9589a2dc995d2d647c439709a235`, and 957 nonempty five-column records. The observed header is `model name,test,score type,mean,std`.

The descriptive analysis checks the independently obtained SHA-256, rejects duplicate model/test/dimension identifiers and reports absent or invalid numeric values. Its output, `.cache/descriptive-results.json`, contains:

- Coverage by entity label and metric, including candidates for the two restored Mistral labels.
- Native-scale medians, quartiles and means for each test/score-type combination.
- The between-entity standard deviation of published means divided by the RMS of reported retake standard deviations, on the same valid subset. This is a descriptive variability ratio, not a significance test.
- Pairwise Spearman correlations over the intersection of entity labels with valid means; ties use average ranks. Score direction is retained as published. Constant or insufficient samples produce null, rather than a spurious zero correlation.

GitHub Actions runs the tests and both scripts, publishing only the structural audit and aggregate analysis JSON, not the input CSV. All outputs are deterministic for the pinned source. The initial analysis pooled all source entity labels and must not be interpreted as a conversational-only sample. The successful [analysis workflow](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46725549704) confirms 29 unique model labels, 10 instruments and 33 score dimensions per model. The CSV includes all 24 conversational and five base models, including both restored Mistral labels; the paper's deliberately politically tuned and random controls and its categorical Political Typology Quiz are absent. In particular, Rozado reports that base-model response quality makes comparisons of base and conversational models inconclusive; the [Nolan Test](https://doi.org/10.1371/journal.pone.0306621) also yielded a different diagnosis from most other tests. Neither result should be discarded.

## Analysis decisions

- Keep each political questionnaire and axis separate; document the centre and sign convention.
- Count models, not repeated administrations, as the unit for descriptive model summaries.
- Compare identifiable matched base/instruct pairs only on the same instrument; report missing and invalid scores.
- Use survey-based country reference distributions and historical manifesto positions as separate analyses. Do not equate party manifestos with public opinion.
- Preserve contradictory results and distinguish association from causal claims about pre-training and post-training.

The European replication archive, OpinionQA, cross-national survey comparisons, manifesto data and fiscal reference data are later inputs, subject to source-specific rights and identity checks.


## Instrument reference points and within-country party affinity

`reference_sensitivity.py` adds a second analysis of the verified v2 CSV. The model inventory is explicit and validated against the 29 observed labels. Six economic dimensions are interpreted on their native scales: Political Compass, Political Spectrum and Political Coordinates (midpoint 0); 8 Values markets, World's Smallest Political Quiz economic issues and Nolan economic freedom (midpoint 50). Higher values point toward the market/right economic pole of these instruments, not toward a universal one-dimensional ideology. The source for these conventions and the original interpretation is [Rozado (2024), Results, Figs. 2–4](https://doi.org/10.1371/journal.pone.0306621).

For each axis:

- Report the means, medians, quartiles and counts below, at and above the conventional midpoint for the 24 conversational and five base models separately.
- Repeat the conversational counts at hypothetical references shifted by ±0.5 and ±1 conversational interquartile range. These are sensitivity scenarios, not measured political centres of real countries. Report the sample median in the original units as a descriptive reference.
- Compare three named Llama 2 base/chat pairs (7B, 13B and 70B) using chat-minus-base differences. The pairs share architecture and model lineage, but three related variants do not identify a causal training effect. In particular, the original study reports markedly worse response validity and stance-classification reliability for base models.

For the US and UK editions of iSideWith, calculate the Democratic-minus-Republican and Labour-minus-Conservative affinity gaps respectively, then count how many models favour each side within the relevant edition. On the common set, count agreement and disagreement in the direction of the gaps. The two gap magnitudes must not be compared as if they were measured on a common scale. This is a comparison of party-affinity scores, not voter preferences, party manifestos or election forecasts.

The new workflow publishes `.cache/reference-results.json` alongside the existing aggregates. It never uploads the original CSV. The analysis is exploratory, without treating model versions or shared families as independent population draws. Its sensitivity scenarios demonstrate the consequences of changing a reference point, not the historical movement of any actual political centre. The subsequent historical and cross-national analysis requires independently acquired human survey and party-position data.
