# Phase B evidence review

## Provenance and completion

The first full run of the frozen unconditional-generation benchmark completed successfully on 8 December 2026: [run 48048334318](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/48048334318), attempt 1, [artifact 16163600479](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/48048334318/artifacts/16163600479). All fourteen jobs succeeded. Nine unit tests passed and the repeated eight-family smoke run reproduced both deterministic evidence files byte for byte. All 960 family/tier releases and 2,760 candidate evaluations succeeded. The failure inventory is empty. The 60 independent groups produced 192 cell-level summaries and 240 primary paired contrasts.

The original 395,997-byte ZIP was downloaded and its SHA-256 independently matched the GitHub artifact digest. All nine manifest-listed files and the manifest itself were hashed independently. The run used synthetic PR merge checkout `4bd39dec43e7b22b59f556be419f2f79a038837b`; the original benchmark code and frozen design are also available at PR head `4e417d2027065ca526c9b860929c55953696f153`. Their Git blob identities match the merged benchmark implementation. [evidence-lock.json](evidence-lock.json) records the source blobs, run, archive digest and each file digest.

The separate local audit recomputed all 960 validation selection decisions and their candidate inventories, checked common split fingerprints, reproduced all 192 cell summaries including resource means, and recomputed all 240 paired differences, sample SDs and win/tie/loss counts. All agreed. This is independent verification of the numerical evidence from the original run; it is not an independent full-grid retraining or cross-runner numerical reproduction.

## Selected prespecified comparisons

All values below are means of the five independent seeds in the stated cell. Lower energy is better. The comparisons are descriptive; they are not pooled rankings or significance claims.

- Curved mixture, n=512, d=2, large setting: LGT global/structured energy 0.011044, compared with Gaussian 0.113293, means-only 0.016838, GMM 0.009188, KDE 0.005775 and VAE 0.040615. LGT beats the matched means-only transport in four of five seeds and the tested VAE in all five. GMM and KDE have lower mean discrepancy.
- Curved mixture, n=512, d=8, large setting: LGT global energy 0.017474 and structured energy 0.091850, compared with Gaussian 0.017366 and 0.133960. The global score does not reflect the substantial mean improvement in the first two coordinates. The matched means-only policy has structured energy 0.124264; LGT improves three seeds and ties two. GMM (0.007989), KDE (0.009194) and VAE (0.050404) all have lower mean structured energy than LGT. The GMM and KDE beat LGT on this metric in all five seeds.
- In the Gaussian law, large setting, 15 of 20 LGT fits select zero steps; in the Student law, 11 of 20 do. These counts describe the predeclared groups, not a population-wide probability or pooled rank. The source control remains a necessary baseline.
- In the 512-row eight-dimensional curved mixture, large setting, mean release-distance membership AUC is 0.513445 for LGT, 0.691124 for KDE and 0.687820 for the bootstrap control. The attack is a narrow disclosure diagnostic, not a privacy guarantee. The bootstrap copies training observations by construction.

## Resource interpretation

The first benchmark records single-threaded CPU resource measurements from GitHub-hosted workers. Each law/size/dimension cell ran its families and both settings on the same runner. Five distinct CPU models occur across the twelve cells. Wall-clock time, process CPU time and lifetime process RSS are preserved as measured, not re-estimated on another machine. Comparisons are meaningful only within the stated cell and hardware context; no cross-host speed ranking or strict time-budget equivalence follows. Fit/search time includes lazy estimator imports but excludes interpreter startup and common split preparation. VAE capacity and training budgets are deliberately limited, not an optimally tuned neural baseline. The oracle is not a fitted competitor.

The original plots cover n=512, d=8 separately for each law and contain no pooled rank. Reuse the exact PNGs from the artifact. The final manuscript must retain the negative findings, zero-step decisions, unequal actual computation, finite independent sample sizes and lack of real-data or formal privacy claims.

## Evidence transfer and offline verification

The one-time guarded staging job in [run 48051613334](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/48051613334) downloaded the exact pinned artifact, verified its archive hash and full contents, and committed all ten original files to the review branch at [991f8ccc](https://github.com/DiogoRibeiro7/Medium-Blog/commit/991f8ccc3df4b59fa9c9a328aee544965e5c102d). Independent comparison of all ten Git blob IDs against the locally downloaded ZIP confirmed byte-identical storage, including the two original PNG figures. No retraining or reinterpretation of the machine-dependent timings was involved.

The one-time write-enabled transfer job was retired before the evidence PR was opened. [Routine verification](../.github/workflows/lgt-comparative-evidence.yml) is read-only and requires neither a network download of the artifact nor training. The complete files are under [evidence/](evidence/).

With full repository history, run from the repository root:

```bash
python lgt-comparative-assessment/verify_evidence.py
```

The verifier also supports importing the original pinned ZIP with `--archive`; it refuses to replace any non-identical existing directory. Retain the immutable evidence and source history even if the historical Actions artifact expires. An independent full-grid retraining on a second environment remains open, as does the editorial manuscript review.
