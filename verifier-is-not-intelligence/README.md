# A verifier is not an intelligence

Research companion to an independent Medium manuscript on RLVR, evaluation,
deployment and AI-risk claims. The editorial manuscript remains in the private
[research-articles-medium](https://github.com/DiogoRibeiro7/research-articles-medium)
repository. This is a methodological analysis, not a training run, benchmark,
employment forecast or estimate of existential risk.

## Data and provenance

All 441 rows are deterministic analytic scenarios. No external empirical
dataset is acquired; an article-data.json contract is not applicable.
[SOURCES.md](SOURCES.md) records the literature and its limitations.
[results/manifest.json](results/manifest.json) pins the original reviewed
research commit, public CI run, exact artifact digest and hashes of the six
committed tables and PNGs. The retained files are the original reviewed
artifact, not a redraw or an updated data vintage.

## Results and figures

| Example | Table | Medium figure |
|---|---|---|
| Verifier selection: a deliberately anti-informative verifier increases acceptance from 60% toward 100% while true quality falls from 55% toward 41.67%. Both examples begin at 55% unconditional quality. | [40 rows](results/verifier_selection.csv) | [Figure 1](figures/verifier_selection.png) |
| Serial reliability: under independence and all-steps-required assumptions, 99% per-step success gives about 36.6% over 100 steps. | [300 rows](results/serial_reliability.csv) | [Figure 2](figures/serial_reliability.png) |
| Review cost: 15 minutes generation, 20 review, 90 minutes rework with probability q; versus 60 minutes manual. Break-even q = 25/90, approximately 27.8%. | [101 rows](results/review_cost.csv) | [Figure 3](figures/review_cost.png) |

These are explicit existence and sensitivity examples, not estimates of actual
AI systems. Recovery, correlation and parallel paths can invalidate the serial
product. Time is not full economic cost or safety.

## Reproduce

From this directory, with Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python snapshot.py
```

The verification checks the committed asset hashes, validates image dimensions
and decodes the three PNGs, regenerates all numerical results in a temporary
directory, compares every row and checks both Medium and print rendering.
It neither downloads data nor overwrites committed evidence.

To regenerate into a separate directory:

```bash
python analysis.py --output-dir outputs/medium
BOOKFIG_MEDIA=print python analysis.py --output-dir outputs/print
```

The default command writes tables to results/ and Medium figures to figures/.
Use isolated outputs when verifying an existing snapshot. Print mode uses the
same equations, scales and data, with a 117 mm canvas, stacked panels where
needed and smaller text; the editorial book renderer converts the figure
save calls into vector PDF output. No book build is claimed here.

The original reviewed artifact can be restored explicitly with
`python snapshot.py --capture path/to/reviewed.zip`; its SHA-256 must match
the recorded digest. The original [one-time capture workflow](https://github.com/DiogoRibeiro7/Medium-Blog/blob/086644838b04183629c489c3f0a5e6bbc84c9438/.github/workflows/verifier-is-not-intelligence-capture.yml) was retired after [merged PR #848](https://github.com/DiogoRibeiro7/Medium-Blog/pull/848) preserved the reviewed files. The public verification workflow continues to check reproduction on pull requests and main. See [FIGURE_QA.md](FIGURE_QA.md).
