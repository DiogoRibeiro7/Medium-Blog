# Revision C.1: the diffusion sampler with a clipped clean-sample prediction

Written on 14 December 2026 **after** the Phase C evidence had been inspected. It is a post hoc revision, not part of the frozen Phase C design, and it is reported separately from it. Machine-readable version: [design.json](design.json).

## Reason

In Phase C the diffusion family produced extreme draws in several groups: in the curved mixture with *d* = 8 and *n* = 512 in the small setting, its mean error in the empirical upper-5% loss was above 200 standardised units. The cause is the sampler, not the data. The cosine schedule clips the last noise level at β = 0.999, so the first reverse step divides by √(1 − β) ≈ 0.032 and multiplies any error in the predicted noise by about 31.6. A local diagnostic replay of one group (not part of the evidence) found 16.5% of released coordinates beyond 6 standard deviations, with a maximum of 444. Ho, Jain and Abbeel's reference sampler avoids this by computing the reverse step from a clipped prediction of the clean sample. The Phase C implementation left that clip out.

## Change

Only the sampler changes. At each reverse step the clean sample is predicted as *x̂*₀ = (*x*ₜ − √(1 − ᾱₜ) *ε̂*)/√ᾱₜ, clipped to [−5, 5] in standardised units, the tail bound of the Phase C spline flow, and the next state is drawn from the Gaussian posterior *q*(*x*ₜ₋₁ | *x*ₜ, *x̂*₀) with the posterior variance. The last step returns the clipped *x̂*₀. Networks, schedule, optimiser, step budgets, candidates and random streams are those of the Phase C diffusion family, so the trained networks are the same and the sampler is the only difference.

## What it can and cannot show

The revision answers one question: how much of the diffusion family's Phase C result comes from the sampler defect. Because it was designed after seeing Phase C results, it is not a prospective test, and the clip bound of 5 truncates the heavy tails of the Student law by construction. Selection is again by validation energy only. The Phase C rows are not changed or replaced.

## Analysis

Primary: LGT − Diffusion-clip, paired by seed within each cell and setting, on energy and structured energy. Secondary: Diffusion-clip against the Phase C diffusion, flow, mixture, kernel density and VAE rows. Descriptive only, as in Phase C.
