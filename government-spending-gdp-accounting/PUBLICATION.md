# Publication evidence provenance

The immutable publication bundle comes from [successful CI run 46203609239](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46203609239), artifact 15286024580. ZIP SHA-256: `6432961fdf1bf13665d45699289ed2c5cd225cf5a6f8884d5887dd146aa0c8fa`. All 11 files were independently checked, the numerical results matched the preregistered checks, and all four PNG figures were visually reviewed. The one-time preservation workflow copied only the reviewed files to `publication/`, with exact SHA-256 verification against `publication.sha256`. [Publication PR #809](https://github.com/DiogoRibeiro7/Medium-Blog/pull/809) completed this preservation. There was no new acquisition, regeneration or replacement of the audited PNGs.

From the project directory, verify the committed publication bundle:

```bash
cd publication
sha256sum -c ../publication.sha256
cd ..
python check_results.py publication
```

Source: Eurostat, gov_10a_main and nama_10_gdp, customised EU27 extracts, retrieved 28 November 2026. Registry revision 09351da319637ac0c5dc40793d707919949fbaf7. The source contract identifies all raw inputs and their hashes. Eurostat is not responsible for derived calculations. The comparison is of spending versus S13 gross value added, not public/private ownership. Associations and denominator decompositions are descriptive, not causal.

Use the [merged publication commit](https://github.com/DiogoRibeiro7/Medium-Blog/tree/f9520574fd97382dd65074468e3d3fdbaa6a394c/government-spending-gdp-accounting/publication) in links to figures and tables. The one-time preservation workflow has been retired from the active tree; the regular reproduction workflow continues to verify the committed bundle.

## Exact-byte preservation in Git

The six published CSVs are explicitly exempted from the repository-wide Git LFS filter and text normalization in `.gitattributes`. The preservation workflow verified SHA-256 both on the working files and on the staged Git blobs before committing. All eleven restored Git blobs were independently compared with the original reviewed artifact. The original CSV line endings and all publication checksums are retained; no numerical results or figures were changed.
