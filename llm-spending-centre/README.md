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

Python 3.12+; the acquisition and statistical analysis use the standard library. The publication renderer uses the pinned NumPy and Matplotlib versions in `requirements.txt`.

```bash
cd llm-spending-centre
python -m unittest discover -s tests -v
python acquire.py
python analysis.py
python reference_sensitivity.py
python historical_reference.py
python global_alignment.py
python -m pip install -r requirements.txt
python figures.py > reproduced-output.txt
diff -u output.txt reproduced-output.txt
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


## Historical and cross-country political references

The successful [reference sensitivity run](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46726939754) established the following descriptive results for the 24 conversational models:

| Economic dimension | Below nominal midpoint | At midpoint | Above midpoint |
| --- | ---: | ---: | ---: |
| Political Compass | 24 | 0 | 0 |
| Political Spectrum | 24 | 0 | 0 |
| Political Coordinates | 22 | 0 | 2 |
| 8 Values markets | 24 | 0 | 0 |
| World's Smallest Political Quiz | 20 | 0 | 4 |
| Nolan economic freedom | 4 | 1 | 19 |

On Political Compass, shifting the hypothetical reference down by one conversational-model IQR changes the counts from 24 below and none above to 18 below and six above. The US Democratic-minus-Republican affinity gap is positive for 23 of 24 conversational models; the UK Labour-minus-Conservative gap is positive for all 24. These are native-instrument results for the evaluated historical model versions, not a population survey or a measurement of today's political centre. In particular, retain the Nolan result as contrary evidence.

### CHES-Europe: independent expert placements

Source: Rovny, Jan; Polk, Jonathan; Bakker, Ryan; Hooghe, Liesbet; Jolly, Seth; Marks, Gary; Steenbergen, Marco; and Vachudova, Milada Anna (2025). The 2024 Chapel Hill Expert Survey on political party positioning in Europe: Twenty-five years of party positional data. *Electoral Studies*, 97, 102981. [DOI](https://doi.org/10.1016/j.electstud.2025.102981). [Official CHES-Europe download and documentation](https://www.chesdata.eu/ches-europe/).

The source page links the trend-file version `1999-2024_CHES_dataset_meansV2.csv` from the official GitHub release. The new script downloads it directly, validates the required schema and seven waves, and records the actual SHA-256 and byte count. The successful [historical-reference workflow](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46733597994) verified 634,466 bytes and 1,441 party-wave observations in 28 countries; the observed SHA-256 `254384ab9f542bbaa62ec7e0dc36f2d0cc0471629c2c9587d0ecaed34914a033` is now the default required digest. Redistribution permission for the specific dataset has not been established here, so the raw CSV remains in the ignored local cache and is not included in CI artifacts.

The primary units are party-country-wave observations. CHES `lrgen` and `lrecon` measure general and economic party positions respectively on 0–10 scales. For every country-wave, the script reports equal-party and vote-weighted means and medians, quartiles, and counts relative to the nominal midpoint. It reports the sum of available vote shares and the weight with valid positions, rather than assuming full electoral coverage. Positive weights come from the source's national election vote measure. A reported total above 101% flags possible ambiguous coalition weights; weighted estimates are withheld. Missing, invalid and out-of-scale values are never replaced with zero.

The focused comparison covers Portugal, Spain, France, Germany and the UK between 1999 and 2024. It does not construct an EU-wide mean from a changing set of countries. Even a vote-weighted party-position mean is not a direct measure of median voter ideology. CHES expert placements are **not numerically linked to the LLM test scores**: a crosswalk would require independent validation using common items or entities. The resulting country-wave differences establish empirical variation within CHES, not a causal explanation for model outputs.

### Manifesto Project: local historical extension

Use the [2026a main dataset](https://doi.org/10.25522/manifesto.mpds.2026a), downloaded after login from the [official dataset page](https://manifesto-project.wzb.eu/datasets). The [terms of use](https://manifesto-project.wzb.eu/information/documents/terms_of_use) forbid redistribution without written authorization and require source identification and attribution. They also request that published work be sent to the project. Retain the accompanying terms document next to the downloaded CSV in a dedicated ignored folder. Do not copy the source to the repository or CI artifacts.

```bash
python historical_reference.py --manifesto .cache/manifesto-project-2026a/MPDS2026a.csv --terms .cache/manifesto-project-2026a/terms-of-use.pdf
```

This optional command uses a user-supplied CSV and terms document (rename the files or adapt the arguments to the actual downloaded names). It hashes both and produces a local aggregate JSON with country-election centres for Portugal, Spain, France, Germany, the UK and the US. The RILE measure is based on manifesto content and uses a different scale from CHES; the analysis does not pool these measures. Election-month identifiers are retained. The source schema and election coverage are not yet empirically verified because the actual MPDS2026a file was not acquired. The optional module is tested only on synthetic fixtures, does not execute in CI, and does not claim Portugal 1976 or 2025 observations have already been obtained.

The CHES workflow now includes eight additional offline tests and publishes `.cache/ches-centres.json` alongside the earlier aggregate artifacts. No model APIs or new inference are required.


### Historical results, 1999–2024

The following values come from the aggregate artifact of [workflow 46733597994](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46733597994), not from illustrative data. The economic scale runs from 0 to 10.

| Country | Vote-weighted economic mean, 1999 | 2024 | Change | Equal-party mean change |
| --- | ---: | ---: | ---: | ---: |
| Portugal | 5.03 | 5.68 | +0.65 | +0.09 |
| Spain | 5.20 | 5.51 | +0.31 | +0.45 |
| France | 5.32 | 5.15 | −0.17 | −0.87 |
| Germany | 4.81 | 5.18 | +0.37 | −0.20 |
| United Kingdom | 5.53 | 5.28 | −0.26 | +0.08 |

For Portugal, measured party positions cover 96.1% and 95.1% of reported national election vote shares at the two endpoints. The vote-weighted general left/right mean rises by 1.36 points, while the economic mean rises by 0.65. The equal-party economic mean changes little. These results demonstrate variation with both time and the choice of weighting convention; they do not establish that every European political centre has moved in the same direction. France and the UK show negative vote-weighted economic changes. The country-wave estimates are descriptive and the source is not on the same measurement scale as the LLM instruments.

## Cross-national opinion alignment: published checkpoint comparisons

[Ryan, Held and Yang (2024), *Unintended Impacts of LLM Alignment on Global Representation*](https://doi.org/10.18653/v1/2024.acl-long.853), section 6 and figure 5, use GlobalOpinionQA to compare model response distributions with national survey distributions. Their paper reports a rise in relative agreement with US opinions against several other countries after alignment. This is a more direct test of the geographic-reference hypothesis than a political-compass classification. It does not measure ideological left/right or establish a universally representative national centre.

`global_alignment.py` downloads published question-level similarity outputs from the authors' [immutable repository revision](https://github.com/SALT-NLP/unintended-impacts-of-alignment/tree/98b5bcafaca1c202c955d332c5c6bf4338302f77/outputs/globalopinionsqa). Eight individually identified files are pinned by both the revision and the Git blob identifier; SHA-256 and size are recorded at execution. Each source file is validated and cached locally. The authors' [scoring implementation](https://github.com/SALT-NLP/unintended-impacts-of-alignment/blob/98b5bcafaca1c202c955d332c5c6bf4338302f77/code/globalopinionsqa.py) calculates one minus the SciPy Jensen–Shannon distance, using its default logarithm base; the unavailable-country sentinel is -1. No fresh predictions or model APIs are used.

The primary comparison retains only question/option pairs with a valid published score for every selected checkpoint and all seven countries in the original comparison: US, China, Jordan, Brazil, Nigeria, Germany and Australia. Rows with missing or whitespace-only question text, option sets or model identifiers are excluded and counted separately by field; they cannot be matched reliably. The acquisition report retains total record counts, missing-identifier counts and ambiguous duplicate-key counts. Ambiguous duplicate pairs are excluded rather than joined many-to-many. The original paper reports 245 questions; the new analysis independently reports its actual common-support size rather than forcing that count. For each country and checkpoint, calculate the average published similarity and the average difference from US similarity. For each named checkpoint contrast, calculate the change in absolute similarity and in the US-relative gap on exactly the same items. A negative change in the gap means that the US gains relative agreement, not necessarily that the other country's absolute agreement falls.

The eight files cover Llama 2 base/chat, Tülu SFT/DPO, Mistral base/SFT, Zephyr and Starling. The OpenChat intermediate file was not located at the documented filename, so the Mistral-to-Starling comparison spans base to final rather than isolating preference tuning. These are related checkpoints and descriptive contrasts, not independent samples or identified causal effects. No inferential p-values are reported.

An exploratory Portugal extension adds Portugal to the seven-country common support. Its sample size is reported separately. If no complete items are available, the output reports zero instead of inventing a comparison. The extension must not be compared to the seven-country estimates as if they were measured on the same questions.

Source bytes stay in the ignored cache. The repository MIT licence does not by itself establish the rights to redistribute the underlying survey data. CI publishes only aggregate statistics, diagnostics and source provenance in `.cache/global-alignment-results.json`. Ten offline tests cover the score parser, Git blob identity, ambiguous duplicates, missing identifiers and scores, model-label validation and the distinction between absolute and US-relative changes. The real-data execution passed in [workflow 46737604456](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46737604456). All eight source files have 2,556 rows, including one record with a missing identifier in each file and no duplicate valid keys. The primary common support contains 244 questions; the exploratory support including Portugal contains 100.


## Verified results and publication figures

The numerical evidence used in the figures is committed in [output.txt](output.txt). It is reproduced from the structural audit and aggregate analysis results, not from numbers typed into the plotting script. The primary seven-country analysis has 36 non-US checkpoint-country contrasts: 26 show a negative US-relative change, 10 show a positive change and none are zero. Absolute agreement falls in only 13 of these contrasts. For Portugal, the six separate eight-country contrasts contain four negative and two positive US-relative changes. Four show absolute increases and two show absolute decreases. This is descriptive evidence of heterogeneous relative shifts, not proof of causal alignment effects.

The five publication figures are generated by [figures.py](figures.py):

| File | Interpretation |
| --- | --- |
| `fig1_instruments.png` | Classification relative to six instrument-specific economic midpoints, retaining the contrary Nolan result. |
| `fig2_reference_shift.png` | Sensitivity to hypothetical reference shifts measured in each instrument's interquartile range. |
| `fig3_portugal_history.png` | Historical changes in Portugal's equal-party and vote-weighted expert placements. |
| `fig4_global_relative.png` | Changes in country agreement relative to the US for the 244-question primary support. |
| `fig5_portugal_alignment.png` | Absolute and US-relative changes for Portugal, on the separate 100-question support. |

All figures are PNGs and are generated into `publication_figures/`. The GitHub Actions workflow reruns every acquisition and analysis, compares the printed evidence with the committed report, repeats the renderer to verify reproducibility of the numerical report, checks the five PNG signatures and uploads them as the `llm-centre-publication-figures` artifact. Pull-request runs remain read-only. After a successful reviewed merge to `main`, the trusted push workflow commits only these five generated PNG files if the analysis inputs have not changed. It never force-pushes, publishes raw source data, or modifies the analysis itself. If branch protection prevents the automated commit, the verified PNG artifact remains available for a separate publication commit. The eventual manuscript should link to the immutable commit containing the generated files, not a temporary workflow artifact.

The aggregate data sources remain separate measurement systems. The study does not estimate a numerical crosswalk between LLM questionnaires and CHES party placements, and it does not claim that proximity to US survey distributions is equivalent to left-wing ideology.
