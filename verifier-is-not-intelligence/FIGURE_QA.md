# Figure quality review

Original [research workflow run](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46148971711) passed. Its artifact 15264564035 contains three synthetic CSV tables and PNG charts.

- Verifier selection: the perfect verifier improves true quality; the deliberately anti-informative verifier increases acceptance from 60% toward 100% while true quality falls from 55% toward 41.67%. Both start from the same unconditional quality. The original legend obscures the lower curve. This revision places a single shared legend outside both axes and uses a zero-based probability scale. The title now describes the demonstrated counterexample rather than suggesting a universal necessity.
- Serial reliability: the independent all-steps-required calculation gives 0.99^100 ≈ 36.6% and 0.95^20 ≈ 35.8%. Recovery and dependence can change the result.
- Review cost: 35 + 90q minutes; break-even with 60 minutes is q = 25/90 ≈ 27.8%. The parameters are illustrative.

The analytical scenarios and CSV calculations are unchanged. The regenerated images must be reviewed before publication. This is a mathematical demonstration, not an empirical evaluation of current language models.

## Repository standards correction

The permanent Medium figures and CSVs are retained in figures/ and results/
from the exact reviewed artifact, with a checksum manifest. No data are
reacquired. The existing analysis now also supports the print layout convention
through BOOKFIG_MEDIA. See the folder README for offline verification.
