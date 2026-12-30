# Wage floors, bargaining coverage and the labour share: United States and Europe

Research companion for an academic working paper (the manuscript is kept in the author's private editorial repository). The paper extends two programmes already in this repository and reuses their pinned inputs and code rather than duplicating them:

- [`pay-gap-decomposition`](../pay-gap-decomposition): the exact decomposition of the productivity-pay gap (tag `pay-gap-decomposition-v1`).
- [`europe-pay-ratchet`](../europe-pay-ratchet): European real compensation against productivity, with the union-density check.

Status: **research plan and accounting module only**. No result in this folder has been produced yet, and nothing below is a finding.

## Question

How is value added split between wages and profit, and how much of the split is set by institutions (the wage floor and collective-bargaining coverage) rather than by technology? And do changes in those institutions follow changes in who governs and in employer mobilisation?

The author's theses, combined into one programme:

1. The floor decides the split: the minimum wage and bargaining coverage set how much of what a worker produces reaches the worker.
2. Capture, institutions, wages: employer pressure on governments weakens unions and floors, and this opens the productivity-pay gap.
3. The reference decides: whether a minimum wage is abusive depends on the reference it is measured against; a state-level Kaitz index shows where the U.S. federal minimum binds.
4. Portugal under the 2011-2014 programme: the suspension of extension ordinances stopped wage updating without cutting the stock of covered workers.

## Accounting framework

The labour share of value added, with *θ_L* the output elasticity of labour, *μ* the price markup over marginal cost and *ν* the wage markdown (marginal revenue product of labour over the wage), is

```
s_L = θ_L / (μ · ν)
Δln s_L = Δln θ_L − Δln μ − Δln ν
```

The labour-share term of the pay-gap decomposition in `pay-gap-decomposition` is −Δln of the labour share, so it splits further into technology, product-market power and wage-setting power. `identity.py` implements this and `tests/` checks it on constructed data with known answers.

## Conjectures and designs

Each conjecture is stated as a conjecture until a block below has been run and verified.

| Block | Conjecture | Design | Data status |
| --- | --- | --- | --- |
| A. Decomposition | The labour-share term weighs more in the United States than in the large European economies, where the gap comes mostly from prices and dispersion, in episodes | Reuse `pay-gap-decomposition` outputs; split the labour-share term with sector markups and markdowns (block D) | Pinned (AMECO autumn 2026, OECD MIN2AVE, WDI, PWT 10.01) |
| B. Floors | Where the minimum is low relative to the local median, spillovers vanish and the lower tail of the wage distribution widens | State-year effective Kaitz index; percentile gaps on the Kaitz index with state and year effects, instrumented by the statutory minimum (Lee 1999; Autor, Manning and Smith 2016); bunching estimator around state increases (Cengiz, Dube, Lindner and Zipperer 2019) | To acquire: CPS outgoing rotation groups 1979-2025; state minimum-wage histories |
| C. Bargaining | Right-to-work laws and the suspension of extension ordinances lower coverage and wage growth relative to productivity | Staggered difference-in-differences (Callaway and Sant'Anna 2021) for the 2012-2017 U.S. right-to-work adoptions and the 2024 Michigan repeal; sector exposure to extensions in Portugal 2011-2014, with Greece 2012 as a second case | To acquire: state union coverage; statute dates; Portuguese extension and sector wage data |
| D. Markdowns | Sector markdowns are larger where floors and coverage are weaker | Production approach at sector level (materials as the flexible input; De Loecker and Warzynski 2012), EU KLEMS and the BEA-BLS integrated industry accounts; audit of published firm-level estimates | To acquire: KLEMS-type sector accounts |
| E. Political economy | Institutional changes follow changes of government control and employer mobilisation | Descriptive event timing only (no causal claim): statute dates against changes of state government control; reported union-avoidance spending | To acquire: statute and control dates; Department of Labor LM-20/LM-21 aggregates |

## Data rules

Nothing is stored here. Inputs are read from the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)) through contracts in [`../data_sources`](../data_sources), pinned by URL, size and SHA-256. Sources that are not yet in the registry are acquired there first, through its `acquire/...` branches and workflows, before any code here reads them.

## Layout

```
identity.py            labour share = θ_L / (μ ν) and its log-change split
tests/                 constructed-data tests with known answers
```

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```
