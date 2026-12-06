# The low-wage trap: Portugal's incomplete convergence

Status: research design and descriptive pilot; not a publishable result or a causal estimate.

## Question and hypotheses

Can a low-cost labour strategy, useful during catch-up, subsequently reduce incentives for capital deepening, process innovation, firm upgrading and retention of skilled workers? Portugal is the principal case; Poland is the catch-up comparison and Japan is a mature-economy comparison. Japan is not evidence that the Portuguese mechanism caused Japanese stagnation. The US is an international reference, Germany, Spain and Czechia are prespecified European comparisons. Do not select countries based on the estimates.

The direction of causation is open. Test whether (H1) Portugal's relative income and productivity convergence slowed, (H2) low compensation and weak productivity growth coexist within industries rather than solely because of sector mix, (H3) relatively low labour costs predict weaker later investment, innovation or firm upgrading conditional on initial productivity, and (H4) skilled-worker outflows are associated with wage opportunities. H1–H2 are descriptive; H3–H4 need separate identification and data. Low productivity can itself depress wages. Inadequate financing, management, housing, demography, market structure and capital allocation can explain both. Evidence against the wage mechanism must be reported.

## Existing inputs, no upstream acquisition

Reuse these exact contracts, not new copies or live providers:

- [WDI GDP, population and sectoral snapshot](../data_sources/world-bank-wdi-gdp-resilience-2026-11-26.json), registry commit ce3cc0995411c124534408e2086772275ee2c7c8; observation release 2026-11-11.
- [Eurostat convergence and education](../data_sources/eurostat-eu-convergence-education.json), registry commit c5efef4299c409cfd9881317f4166e24ffa40084; GDP and productivity tables updated 2026-11-24T23:00:00+0100.
- [Eurostat services and relative prices](../data_sources/eurostat-services-relative-prices.json), registry commit 61f630990532bd6bcf6793621d6646d50be23d5c; national accounts/hours updated 2026-11-20T11:00:00+0100, HICP updated 2026-02-06T23:00:00+0100.

The registry catalogue and original pinned JSON responses were inspected. No private R2 catalogue/Neon availability is asserted. Use the existing shared raw resolver; it supports offline, private R2, and explicitly selected immutable public-registry transport, with checksum validation and a shared cache. Do not create a curated archive dependency with invented hashes. Register this additional consumer only after the pilot is verified.

## Pilot and measurement

Annual observations, 1995–2025 inclusive, only where observed. Do not silently fill missing values. Report provisional/break flags where present. WDI real GDP per resident (constant 2015 USD divided by population) is used for within-country growth, rebased to 1995. Current PPP GDP per resident is used only for same-year level comparisons, not temporal real growth. For Europe, use fixed EU27 (2020) relative GDP per resident, actual individual consumption and GDP per hour and per worker. Relative PPS index changes describe the gap to a moving benchmark, not real GDP growth. Use no currency-exchange-rate series to infer real living standards. Benchmark years 1995, 2000, 2007, 2013, 2019, 2024, 2025; keep full annual observations.

Sector pilot: total economy and NACE sections C, F, G, I, J, M, N. Compensation per employee-hour = D1 / employee hours. Real GVA per hour = chain-linked GVA / all-worker hours. Real compensation in 2015 consumption prices uses all-items HICP; it is not purchasing-power-adjusted cross-country pay. Compensation includes employer contributions, not take-home salary. Compensation / nominal GVA is an unadjusted employee share, not total labour income. Do not sum chain-linked sector levels, and do not confuse gross output with value added. Use this layer to compare within-industry trends and identify coverage gaps, not to infer the causal direction of wages and productivity.

## Next empirical layers (not yet implemented)

1. Inspect actual shared AMECO and existing education/emigration data; extend to capital per hour, real investment and employment and separate working-age population, employment, hours and productivity contributions. For Japan's pre-1995 history, identify an appropriate constant-PPP series and immutable vintage rather than backcasting the current PPP series.
2. Check registry and archived data for business R&D, patent quality, capital formation by asset, enterprise size distributions, firm entry/exit/growth, trade and value-added ownership, skilled emigration and fertility. Register only missing compatible inputs. Cross-country measures must use compatible denominators and coverage.
3. Decompose sector productivity changes using hours weights and compatible price bases (explicit non-additivity residual for chain-linked data), distinguish within-sector improvement from labour reallocation, and compare within-industry wage and productivity growth.
4. Prespecify wage shocks (minimum-wage exposure by pre-reform sector/region if supported by data), event-study with anticipation/pretrend tests, cohort-specific exposure and robust inference. Treat macro distributed-lag models as associations, with country/year fixed effects, lags, investment, demographics and sector mix; test reverse prediction and sensitivity to recessions, common shocks, sample selection and benchmark changes. No causal claim from Granger predictability, FE coefficients or a three-country comparison. Do not substitute public aggregates for unavailable matched employer–employee microdata.
5. Produce verified output.txt, results, figures for Medium and print, literature audit, and a 5,000+ word British English manuscript in the private editorial repository. Pin its companion version tag only after verified outputs are committed and merged.

## Literature to examine

- OECD, [Economic Survey of Portugal 2026](https://www.oecd.org/en/publications/oecd-economic-surveys-portugal-2026_025b3445-en.html); [productivity institutions report](https://www.oecd.org/en/publications/strengthening-pro-productivity-institutions-and-policymaking-in-portugal_82ebc713-en.html).
- IMF, [Portugal firm-level productivity gap, 2026](https://www.imf.org/en/publications/selected-issues-papers/issues/2026/07/17/portugals-productivity-gap-vis-vis-europe-and-the-united-states-a-firm-level-analysis-577835).
- Mergulhão and Azevedo Pereira (2021), [Productivity–wage nexus at the firm level in Portugal](https://doi.org/10.1787/749ac20c-en).
- Alexandre et al. (2022), [Minimum wage and financially distressed firms](https://ideas.repec.org/a/eee/labeco/v74y2022ics0927537121001238.html): firm exit and employment growth, not a proof of net welfare gains.
- Dustmann et al. (2022), [Reallocation effects of the minimum wage](https://doi.org/10.1093/qje/qjab028).
- Hälbig, Mertens and Müller (2023), [Minimum wages, productivity, and reallocation](https://www.iza.org/publications/dp/16160/minimum-wages-productivity-and-reallocation): distinguishes within-firm productivity gains from between-firm reallocation.
- [Induced Automation Innovation: Evidence from Firm-Level Patent Data](https://doi.org/10.1086/734778).
- Reis (2013), [The Portuguese Slump and Crash and the Euro Crisis](https://www.nber.org/papers/w19288): competing/complementary capital-misallocation mechanism.
- OECD, [Poland 2025](https://www.oecd.org/en/publications/oecd-economic-surveys-poland-2025_483d3bb9-en.html), [Japan 2026](https://www.oecd.org/en/publications/oecd-economic-surveys-japan-2026_54cc833d-en.html).

## Run

From the repository root, with the shared platform runtime installed and configured as in [the guide](../docs/shared-research-data.md):

```bash
python scripts/research_data.py portugal-low-wage-trap --backend offline
python portugal-low-wage-trap/baseline.py
python -m unittest discover -s portugal-low-wage-trap/tests -v
```

Use `--backend r2` to populate the shared cache if authorized, or `--backend registry` for explicitly selected public reproduction. CI runs the synthetic tests and produces the pilot CSVs as an artifact; no numerical output is represented as verified or committed before that run. Source: World Bank, World Development Indicators; Eurostat. Retain the original provider attribution and source contracts.
