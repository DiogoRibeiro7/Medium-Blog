"""Real-data validation of Part 5 on hourly electricity load, as frozen in REAL_DATA_DESIGN.md.

The seven forecasters, the selection of locality, mixture size and flow checkpoints, and the scores
are those of ``experiment.py``. The simulated paths are replaced by hourly load of two country pairs.
Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` (one row per pair,
test month and forecaster) and the real-data figures, for Medium in ``figures/`` and for print in
``figures/print/``.
"""
from __future__ import annotations

import os

# One numerical environment on every x86-64 machine with AVX2, so that the tables reproduce exactly on Intel and AMD
# runners alike: NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread.
# It must be set before NumPy is imported.
os.environ.update({'NPY_DISABLE_CPU_FEATURES': 'AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR',
                   'OPENBLAS_CORETYPE': 'Haswell', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'MKL_CBWR': 'AVX2', 'ATEN_CPU_CAPABILITY': 'avx2'})

import csv
import datetime as dt
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'energy-charts-lgt-conditional-forecasting.json'
CACHE = HERE/'.cache'/'energy-charts'
PAIRS = (('France', 'Germany'), ('Spain', 'Italy'))
CODES = {'France': 'fr', 'Germany': 'de', 'Spain': 'es', 'Italy': 'it'}
YEARS = range(2016, 2020)
SPLITS = {'train': (dt.datetime(2016, 1, 1), dt.datetime(2019, 1, 1)), 'validation': (dt.datetime(2019, 1, 1), dt.datetime(2019, 4, 1)),
          'test': (dt.datetime(2019, 4, 1), dt.datetime(2020, 1, 1))}
MODELS = ('Unconditional Gaussian', 'VAR-residual', 'Conditional GMM', 'Local resampling', 'Local Gaussian', 'Mean-only',
          'Conditional LGT', 'Hour-matched resampling')


def fetch() -> dict[str, Path]:
    """Download each pinned file once and check its size and SHA-256 on every run."""
    out = {}
    for spec in json.loads(CONTRACT.read_text(encoding='utf-8'))['files']:
        path = CACHE/Path(spec['path']).name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            CACHE.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec['url'], timeout=180) as response:
                path.write_bytes(response.read())
        body = path.read_bytes()
        if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
        out[path.stem] = path
    return out


def hourly_load(paths: dict[str, Path], code: str) -> dict[int, float]:
    """Mean Load of each UTC hour (hours since the epoch), with the quarter-of-median data-error floor."""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for year in YEARS:
        raw = json.loads(paths[f'ec_power_{code}_{year}'].read_text(encoding='utf-8'))
        load = next(p for p in raw['production_types'] if p['name'] == 'Load')['data']
        for t, v in zip(raw['unix_seconds'], load):
            if v is not None:
                h = int(t)//3600
                sums[h] = sums.get(h, 0.)+float(v)
                counts[h] = counts.get(h, 0)+1
    hourly = {h: sums[h]/counts[h] for h in sums}
    floor = .25*float(np.median(list(hourly.values())))
    return {h: v for h, v in hourly.items() if v >= floor}


def hour(t: dt.datetime) -> int:
    return int(t.replace(tzinfo=dt.timezone.utc).timestamp())//3600


def segments(loads: list[dict[int, float]], split: str) -> list[tuple[int, Array]]:
    """Runs of consecutive complete hours inside one split, with their first hour."""
    a, b = (hour(t) for t in SPLITS[split])
    runs, current, first = [], [], None
    for h in range(a, b):
        if all(h in load for load in loads):
            if not current:
                first = h
            current.append([load[h] for load in loads])
        elif current:
            runs.append((first, np.asarray(current))); current = []
    if current:
        runs.append((first, np.asarray(current)))
    return runs  # type: ignore[return-value]


def origins(runs: list[tuple[int, Array]], mu: Array, sd: Array) -> tuple[Array, Array, Array]:
    """ex.origins on each run; also the epoch hour of each origin."""
    ctx, target, when = [], [], []
    for first, run in runs:
        if len(run) < ex.H+1:
            continue
        c, y = ex.origins(((run-mu)/sd)[None])
        ctx.append(c); target.append(y)
        when.append(first+np.arange(0, len(run)-ex.H, ex.H))
    return np.concatenate(ctx), np.concatenate(target), np.concatenate(when)


def var_fit(runs: list[tuple[int, Array]], mu: Array, sd: Array) -> tuple[Array, Array]:
    """ex.var_fit on transitions within runs of complete training hours (no transition crosses a gap)."""
    x = np.concatenate([((r-mu)/sd)[:-1] for _, r in runs])
    y = np.concatenate([((r-mu)/sd)[1:] for _, r in runs])
    design = np.column_stack((np.ones(len(x)), x))
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y-design@beta
    return beta, residual-residual.mean(axis=0)


def month(epoch_hour: int) -> str:
    return dt.datetime.fromtimestamp(int(epoch_hour)*3600, dt.timezone.utc).strftime('%Y-%m')


def run_pair(paths: dict[str, Path], p: int) -> tuple[list[dict[str, str | int | float]], dict[str, Array]]:
    names = PAIRS[p]
    loads = [hourly_load(paths, CODES[n]) for n in names]
    train_runs = segments(loads, 'train')
    pooled = np.concatenate([r for _, r in train_runs])
    mu, sd = pooled.mean(axis=0), pooled.std(axis=0)
    ctx, target, when = origins(train_runs, mu, sd)
    vx, vy, _ = origins(segments(loads, 'validation'), mu, sd)
    tx, ty, tw = origins(segments(loads, 'test'), mu, sd)
    base = 1_000_000*(p+1)
    k = ex.select_k(ctx, target, vx, vy, base+1000)
    gmm = ex.select_gmm(ctx, target, vx, vy, base+2000)
    km, kl = ex.choose_steps(ctx, target, vx, vy, k, base+3000)
    beta, residual = var_fit(train_runs, mu, sd)
    gm, gs = ex.moments(target, np.full(len(target), 1/len(target)), 1e-4)
    threshold = np.quantile((pooled-mu)/sd, .8, axis=0)
    hours_of_day = (when % 24)
    by_hour = {h: np.flatnonzero(hours_of_day == h) for h in np.unique(hours_of_day)}
    scores: dict[str, list[dict[str, float]]] = {m: [] for m in MODELS}
    ess = []
    example: dict[str, Array] = {}
    for i, (q, y) in enumerate(zip(tx, ty)):
        b = base+i
        gaussian, resample, mean, lgt, effective = ex.local_ensembles(ctx, target, q, k, b+30000)
        ess.append(effective)
        pool = by_hour.get(int(tw[i] % 24), np.arange(len(target)))
        samples = {'Unconditional Gaussian': np.random.default_rng(b+10000).multivariate_normal(gm, gs, ex.M),
                   'VAR-residual': ex.var_sample(q, beta, residual, np.random.default_rng(b+20000)),
                   'Conditional GMM': ex.conditional_gmm(gmm, q, np.random.default_rng(b+40000)),
                   'Local resampling': resample, 'Local Gaussian': gaussian, 'Mean-only': mean[km], 'Conditional LGT': lgt[kl],
                   'Hour-matched resampling': target[np.random.default_rng(b+50000).choice(pool, ex.M)]}
        for name, sample in samples.items():
            scores[name].append(ex.evaluate(sample, y, threshold))
        if i == 0:
            example = {'truth': y, 'context': q, **samples}
    rows: list[dict[str, str | int | float]] = []
    months = np.array([month(h) for h in tw])
    for m in sorted(set(months)):
        ids = np.flatnonzero(months == m)
        for name in MODELS:
            setting = {'Conditional GMM': str(gmm.n_components), 'Local resampling': str(k), 'Local Gaussian': str(k),
                       'Mean-only': f'k={k};steps={km}', 'Conditional LGT': f'k={k};steps={kl}'}.get(name, 'fixed')
            vals = {metric: float(np.mean([scores[name][i][metric] for i in ids])) for metric in ex.METRICS}
            vals['rmse'] = float(np.sqrt(vals['rmse']))
            rows.append(dict(pair='-'.join(names), month=m, model=name, selected=setting, origins=len(ids),
                             effective_n=float(np.mean(np.array(ess)[ids])), **vals))
    print(f'{"-".join(names)}: train/validation/test origins {len(ctx)}/{len(vx)}/{len(tx)}; k={k} GMM={gmm.n_components} '
          f'checkpoints={km}/{kl}', flush=True)
    example['mu'], example['sd'] = mu, sd
    return rows, example


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'Conditional LGT': '#257de0', 'Mean-only': '#f47230'}
SHORT = {'Unconditional Gaussian': 'Uncond.', 'VAR-residual': 'VAR', 'Conditional GMM': 'Cond. GMM', 'Local resampling': 'Local resamp.',
         'Local Gaussian': 'Local Gauss', 'Mean-only': 'Mean-only', 'Conditional LGT': 'Cond. LGT', 'Hour-matched resampling': 'Hour-matched*'}
CREDIT = ('Data: Energy-Charts (Fraunhofer ISE), hourly load (UTC), trained 2016-2018, tested April-December 2019.\n'
          'Code: Medium-Blog/lgt-conditional-forecasting/real_data.py. Figure: Diogo Ribeiro.')


def style(medium: bool) -> dict[str, object]:
    return {'font.family': 'DejaVu Sans', 'font.size': 9.5 if medium else 7, 'axes.edgecolor': '#b5b5b5',
            'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.linewidth': .8 if medium else .6, 'legend.frameon': False}


def two_media(name: str, draw: Callable[[bool], plt.Figure], title: str, subtitle: str, note: str = '') -> None:
    """Medium PNG with title, subtitle and credit; print PDF, 4.6 inches wide, without them."""
    for medium in (True, False):
        with plt.rc_context(style(medium)):
            fig = draw(medium)
            if medium:
                h = fig.get_figheight()
                fig.text(.01, 1+.42/h, title, ha='left', va='bottom', fontsize=12, fontweight='bold', color=INK)
                fig.text(.01, 1+.12/h, subtitle, ha='left', va='bottom', fontsize=9, color=MUTED)
                fig.text(.01, -.08/h, note + CREDIT, ha='left', va='top', fontsize=7, color=MUTED)
                fig.savefig(HERE/'figures'/f'{name}.png', dpi=200, bbox_inches='tight')
            else:
                (HERE/'figures'/'print').mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE/'figures'/'print'/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
            plt.close(fig)


def figures(rows: list[dict[str, str | int | float]], examples: dict[str, dict[str, Array]]) -> None:
    pairs = sorted({str(r['pair']) for r in rows})

    def scores(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6) if medium else (4.6, 3.9), layout='constrained')
        for i, pair in enumerate(pairs):
            for ax, (metric, label) in zip(axes[i], (('energy', 'Fair energy score'), ('crps', 'Fair CRPS'), ('coverage80', '80% interval coverage'))):
                for k, model in enumerate(MODELS):
                    a = np.array([float(r[metric]) for r in rows if r['pair'] == pair and r['model'] == model])
                    colour = HIGHLIGHT.get(model, MUTED)
                    ax.scatter(np.full(len(a), k), a, s=12 if medium else 5, color=colour, alpha=.75, linewidths=0)
                    ax.hlines(a.mean(), k-.28, k+.28, color=colour if model in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
                if metric == 'coverage80':
                    ax.axhline(.8, color=INK, linestyle='--', linewidth=.9)
                ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=45, ha='right')
                ax.grid(axis='y', color=GRID, linewidth=.6)
                if medium:
                    ax.set_title(f'{pair}: {label}', loc='left', fontsize=9.5)
                else:
                    # Print: the score over the top row, the pair as the first column's y label and the
                    # forecasters under the bottom row only, so that no title runs into its neighbour
                    if i == 0:
                        ax.set_title(label, loc='left', fontsize=6.5)
                        ax.tick_params(labelbottom=False)
                    if metric == 'energy':
                        ax.set_ylabel(pair)
        return fig
    two_media('real-scores', scores, 'Four-hour bivariate load forecasts from the current hour: scores by test month',
              'Dots: the nine test months. Bars: their mean. Energy score and CRPS: lower is better. Dashed: nominal 80% coverage.',
              note='*Hour-matched resampling uses the clock instead of the current load, as a reference.\n')

    def fan(medium: bool) -> plt.Figure:
        names = ('Local resampling', 'Local Gaussian', 'Conditional LGT', 'VAR-residual')
        fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.8) if medium else (4.6, 2.4), layout='constrained', sharey='row')
        ex0 = examples[pairs[0]]
        for j, name in enumerate(names):
            s = ex0[name].reshape(-1, ex.H, ex.C)*ex0['sd']/1000+ex0['mu']/1000
            truth = ex0['truth'].reshape(ex.H, ex.C)*ex0['sd']/1000+ex0['mu']/1000
            ctx = ex0['context']*ex0['sd']/1000+ex0['mu']/1000
            for c in range(ex.C):
                ax = axes[c, j]
                for path in s[:, :, c]:
                    ax.plot(range(ex.H+1), np.r_[ctx[c], path], color=HIGHLIGHT.get(name, MUTED), alpha=.15, linewidth=.6 if medium else .3)
                ax.plot(range(ex.H+1), np.r_[ctx[c], truth[:, c]], color=INK, linewidth=1.5 if medium else .9)
                ax.grid(color=GRID, linewidth=.5)
                if c == 0:
                    ax.set_title(SHORT[name], loc='left', fontsize=9.5 if medium else 6.5)
                if j == 0:
                    ax.set_ylabel(f'{pairs[0].split("-")[c]} (GW)')
                if c == 1:
                    ax.set_xlabel('Hours ahead')
        return fig
    two_media('real-first-origin', fan, f'First test origin, {pairs[0]}: 96 forecast paths and what happened',
              'Thin lines: ensemble members. Thick line: the observed load.')


def write(rows: list[dict[str, str | int | float]]) -> None:
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    paths = fetch()
    rows, examples = [], {}
    for p in range(len(PAIRS)):
        r, e = run_pair(paths, p)
        rows += r
        examples['-'.join(PAIRS[p])] = e
    write(rows)
    for pair in sorted({str(r['pair']) for r in rows}):
        print(f'\n{pair}: mean over the nine test months (hour-matched resampling uses the clock and is a reference)')
        print(f'{"model":24s} '+' '.join(f'{m:>11s}' for m in ex.METRICS))
        for name in MODELS:
            a = [r for r in rows if r['pair'] == pair and r['model'] == name]
            print(f'{name:24s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):11.4f}' for m in ex.METRICS))
        lgt = {r['month']: r for r in rows if r['pair'] == pair and r['model'] == 'Conditional LGT'}
        for other in ('Local Gaussian', 'Mean-only', 'Local resampling', 'Conditional GMM', 'VAR-residual'):
            o = {r['month']: r for r in rows if r['pair'] == pair and r['model'] == other}
            for metric in ('energy', 'crps', 'variogram'):
                w = sum(float(lgt[m][metric]) < float(o[m][metric])-1e-12 for m in lgt)
                t = sum(abs(float(lgt[m][metric])-float(o[m][metric])) <= 1e-12 for m in lgt)
                print(f'  Conditional LGT vs {other}, {metric}: lower/tied/higher in {w}/{t}/{len(lgt)-w-t} months')
    figures(rows, examples)


if __name__ == '__main__':
    main()
