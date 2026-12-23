# Pioneers, richer followers and who took the lead: competing risks on 81 market entries

Reproduction code for the article *Competing-Risks Survival Analysis of 81 Market Entries: Pioneers, Richer Followers and Who Took the Lead, 1948-2026*.

The author's conjecture is that the pattern behind Google's late arrival at the top of the AI rankings is an old one: a firm has the idea, and a firm with far more money later builds the better product on that idea and on the first firm's mistakes. This folder tests it on 21 product categories, 7 classic (instant cameras to CT scanners) and 14 tech (web browsers to team chat). Each of the 81 entries is coded with the year it entered, the year it took the lead (if it did), the year it left (if it did), whether its parent was richer than the leader it entered against, and whether it already owned a channel, a default position or a catalogue reaching the category's buyers. Kaplan-Meier measures how long pioneers kept the lead; Aalen-Johansen cumulative incidence follows each follower to one of two competing outcomes, taking the lead or leaving without it; money and complementary assets are then set against each other as rival explanations.

## Run

```
pip install -r requirements.txt
python fetch.py                  # downloads and checks the 22 pinned inputs into data/
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # a few seconds
python figures.py                # publication_figures/fig1 ... fig5
python print_figures.py          # figures/print/fig1 ... fig5, the book's print versions (PDF)
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/pioneer-follower-survival.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 and point to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `pioneers-and-followers-2026-12-08.json`: one table compiled by hand on 8 December 2026, stored in the registry as `datasets/pioneers-and-followers-2026-12-08`. 81 rows (21 pioneers, 60 followers), entries from 1948 to 2019, statuses confirmed up to 2026. Every row carries its sources (company histories, court findings, market-share reports, encyclopaedia entries) and a note on each money and assets code; 41 rows carry a contested year or code with the alternative written out.
- `fortune500-lists-cmusam.json`: 21 annual Fortune 500 lists from 1960 to 2019, read from [cmusam/fortune500](https://github.com/cmusam/fortune500) at commit `29ef4c3` (external record `fortune500-lists-cmusam`). They check the money code wherever both parents, or the richer one, appear on the list of the entry year.

## Scripts

- `panel.py`: reads the inputs; maps firm names to their Fortune 500 spellings across the years; recomputes the money code from the lists; derives each follower's outcome (led, left without leading, still racing), each pioneer's tenure and the displacer of each pioneer that lost the lead.
- `methods.py`: Kaplan-Meier with Greenwood standard errors and log-log intervals, the log-rank test, Aalen-Johansen cumulative incidence for two competing causes, Fisher's exact test, the Mantel-Haenszel odds ratio, and a bootstrap that resamples whole categories.
- `analysis.py`: prints `output.txt` in twelve sections and writes `results/results.json` for the figures.
- `figures.py`: draws the five figures in `publication_figures/`.
- `print_figures.py`: draws the five figures again for the book in `figures/print/`, from the same results: 117 mm wide, without titles, with UltraPlot in the house style of [medium-research-lab](https://github.com/DiogoRibeiro7/medium-research-lab) (pinned in `requirements.txt`). Panels that sit side by side on Medium are stacked where their labels need the width. The Medium PNGs are unchanged.
- `tests/test_methods.py`: unit tests on constructed data (Kaplan-Meier and the log-rank test against hand-worked cases, Aalen-Johansen with and without censoring, Fisher and Mantel-Haenszel against known values, the category bootstrap, outcomes and tenures on a toy panel).

## Choices that matter

- **Categories.** A category is a product bought by the same buyers for the same job, with a documented first seller and a documented leader over time. The 21 were chosen because their histories can be sourced, so they lean towards changes of leader: the share of pioneers that lost says nothing about pioneers in general, only about these markets.
- **Leader.** The leader is the firm with the largest share of the category's metric (units, revenue, users or queries, named per category). The lead changes in the first year a rival's share is reported above the leader's.
- **Money.** A follower is richer when its parent had more revenue than the leader's parent in the entry year. The Fortune 500 list of year Y covers fiscal year Y-1, so an entry in year Y is checked on the list of Y+1; lists before 1995 cover industrial firms only, and a US firm absent from a list is below the 500th firm. Codes are labelled by basis: both parents listed, one listed, a cited figure, or a judgement. 29 codes can be recomputed from the lists and all 29 agree; 17 are judgements, and the sensitivity section drops them.
- **Assets.** At entry the parent already owned a sales or service channel, a default or bundled position, or a catalogue that reached the category's buyers. Brand and cash alone do not count, so money and assets are coded separately and can disagree.
- **Competing risks.** A follower can take the lead, leave without it, or still be racing when last observed (censored). Leaving removes the chance of leading, so one minus Kaplan-Meier would overstate the share that led; Aalen-Johansen gives the share that led and the share that left by each horizon.
- **Whom they entered against.** A follower that entered while the pioneer led is scored against the pioneer; one that entered later is scored against whoever led then. Money compares the follower with that leader, not with the pioneer.
- **Dependence.** Followers in the same category share a leader and a market, so they are not independent. The intervals come from a bootstrap that draws whole categories (2,000 replicates), and the stratified estimates use Mantel-Haenszel weights.
- **Sensitivity.** The headline comparisons are rerun without judged money codes, with Fortune 500 codes only, on uncontested rows only, with every contested row switched to its alternative, and on the classic and tech categories separately.

Contact: dfr@esmad.ipp.pt
