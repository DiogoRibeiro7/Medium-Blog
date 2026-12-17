"""Real-data validation of Part 2 on daily French and German load paths, as frozen in REAL_DATA_DESIGN.md.

The generators, selection rules and metrics are those of ``experiment.py``; only the paths change.
Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` and the real-data
figures, for Medium in ``figures/`` and for print in ``figures/print/``.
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
from scipy.spatial.distance import cdist

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'energy-charts-lgt-time-series.json'
CACHE = HERE/'.cache'/'energy-charts'
COUNTRIES = ('fr', 'de')
YEARS = range(2016, 2020)
SEEDS = (11, 23, 37, 51, 79)
PROBS = (.4, .2, .2, .2)
N_FIT = 240
MODELS = ('Gaussian', 'VAR-residual', 'Block bootstrap', 'LGT-level', 'LGT-temporal', 'Reference')
METRICS = (*ex.METRICS, 'weekend_share_error')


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


def hourly_load(paths: dict[str, Path], country: str) -> dict[int, float]:
    """Mean Load of each UTC hour (keyed by hour since the epoch), with the data-error floor applied."""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for year in YEARS:
        raw = json.loads(paths[f'ec_power_{country}_{year}'].read_text(encoding='utf-8'))
        load = next(p for p in raw['production_types'] if p['name'] == 'Load')['data']
        for t, v in zip(raw['unix_seconds'], load):
            if v is None:
                continue
            h = int(t)//3600
            sums[h] = sums.get(h, 0.)+float(v)
            counts[h] = counts.get(h, 0)+1
    hourly = {h: sums[h]/counts[h] for h in sums}
    floor = .25*float(np.median(list(hourly.values())))
    return {h: v for h, v in hourly.items() if v >= floor}


def daily_paths(paths: dict[str, Path]) -> tuple[Array, list[dt.date]]:
    """One (24, 2) path per UTC day with no missing hour in either country, 2016 to 2019."""
    loads = [hourly_load(paths, c) for c in COUNTRIES]
    start, end = dt.date(2016, 1, 1), dt.date(2019, 12, 31)
    days, out = [], []
    day = start
    while day <= end:
        h0 = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp())//3600
        hours = range(h0, h0+24)
        if all(h in load for load in loads for h in hours):
            out.append([[load[h] for load in loads] for h in hours])
            days.append(day)
        day += dt.timedelta(days=1)
    return np.asarray(out, dtype=np.float64), days


def assign_weeks(days: list[dt.date], seed: int) -> np.ndarray:
    """Whole ISO weeks to training, validation, test and reference (0 to 3)."""
    weeks = sorted({d.isocalendar()[:2] for d in days})
    u = np.random.default_rng(np.random.SeedSequence([20261211, seed])).random(len(weeks))
    group = dict(zip(weeks, np.searchsorted(np.cumsum(PROBS), u, side='right')))
    return np.array([group[d.isocalendar()[:2]] for d in days])


def weekend_share(x: Array, train: Array, weekend: np.ndarray) -> float:
    """Fraction of paths whose nearest training day (standardised, Euclidean) is a Saturday or Sunday."""
    return float(np.mean(weekend[cdist(ex.flat(x), ex.flat(train)).argmin(axis=1)]))


def run() -> tuple[list[dict[str, str | int | float]], dict[str, Array], dict[str, int]]:
    paths, days = daily_paths(fetch())
    is_weekend = np.array([d.weekday() >= 5 for d in days])
    rows: list[dict[str, str | int | float]] = []
    plots: dict[str, Array] = {}
    counts: dict[str, int] = {'days': len(days)}
    for seed in SEEDS:
        group = assign_weeks(days, seed)
        train, validation, test, reference = (paths[group == g] for g in range(4))
        weekend = is_weekend[group == 0]
        counts[f'seed {seed}'] = len(train)
        mu, sd = train.mean(axis=(0, 1)), train.std(axis=(0, 1))
        train, validation, test, reference = ((x-mu)/sd for x in (train, validation, test, reference))
        tr, va = ex.flat(train), ex.flat(validation)
        mean = tr.mean(axis=0)
        cov = np.cov(tr, rowvar=False, bias=True)+1e-5*np.eye(ex.D)
        rng = np.random.default_rng(1000*seed)
        fitted, probe = (rng.multivariate_normal(mean, cov, N_FIT) for _ in range(2))
        noise = rng.multivariate_normal(mean, cov, len(test))
        models = {'Gaussian': noise.reshape(-1, ex.T, ex.C),
                  'VAR-residual': ex.var_generate(train, np.random.default_rng(1000*seed+1), len(test)),
                  'Reference': reference}
        block = min((4, 8, 12), key=lambda k: ex.energy(
            ex.flat(ex.block_generate(train, np.random.default_rng(1000*seed+2), len(validation), k)), va))
        models['Block bootstrap'] = ex.block_generate(train, np.random.default_rng(1000*seed+3), len(test), block)
        selected: dict[str, int] = {'Block bootstrap': block}
        for temporal, name in ((False, 'LGT-level'), (True, 'LGT-temporal')):
            sample, steps = ex.fit_lgt(ex.Representation(temporal), tr, va, fitted, probe, noise, 1000*seed+4)
            models[name] = sample.reshape(-1, ex.T, ex.C)
            selected[name] = steps
        target = weekend_share(test, train, weekend)
        for name in MODELS:
            scores = ex.evaluate(models[name], test, train, validation, 0.)
            scores['weekend_share_error'] = abs(weekend_share(models[name], train, weekend)-target)
            rows.append({'seed': seed, 'model': name, 'selected': selected.get(name, -1),
                         'n_train': len(train), 'n_test': len(test), **scores})
        if seed == SEEDS[0]:
            plots = {'Test': test*sd+mu, 'test_weekend': np.array([d.weekday() >= 5 for d, g in zip(days, group) if g == 2]),
                     **{k: v*sd+mu for k, v in models.items()}}
        print(f'seed {seed}: train/validation/test/reference days = {len(train)}/{len(validation)}/{len(test)}/{len(reference)}; '
              f'block={block}; LGT-level/temporal steps={selected["LGT-level"]}/{selected["LGT-temporal"]}', flush=True)
    return rows, plots, counts


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'LGT-temporal': '#257de0', 'LGT-level': '#f47230'}
SHORT = {'Gaussian': 'Gauss', 'VAR-residual': 'VAR', 'Block bootstrap': 'Block', 'LGT-level': 'LGT-level',
         'LGT-temporal': 'LGT-temporal', 'Reference': 'Held-out'}
CREDIT = ('Data: Energy-Charts (Fraunhofer ISE), hourly load of France and Germany, UTC days 2016-2019. Five week-blocked splits.\n'
          'Code: Medium-Blog/lgt-time-series/real_data.py. Figure: Diogo Ribeiro.')


def style(medium: bool) -> dict[str, object]:
    return {'font.family': 'DejaVu Sans', 'font.size': 9.5 if medium else 7, 'axes.edgecolor': '#b5b5b5',
            'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.linewidth': .8 if medium else .6, 'legend.frameon': False}


def two_media(name: str, draw: Callable[[bool], plt.Figure], title: str, subtitle: str) -> None:
    """Medium PNG with title, subtitle and credit; print PDF, 4.6 inches wide, without them."""
    for medium in (True, False):
        with plt.rc_context(style(medium)):
            fig = draw(medium)
            if medium:
                h = fig.get_figheight()
                fig.text(.01, 1+.42/h, title, ha='left', va='bottom', fontsize=12, fontweight='bold', color=INK)
                fig.text(.01, 1+.12/h, subtitle, ha='left', va='bottom', fontsize=9, color=MUTED)
                fig.text(.01, -.08/h, CREDIT, ha='left', va='top', fontsize=7, color=MUTED)
                fig.savefig(HERE/'figures'/f'{name}.png', dpi=200, bbox_inches='tight')
            else:
                (HERE/'figures'/'print').mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE/'figures'/'print'/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
            plt.close(fig)


def figures(rows: list[dict[str, str | int | float]], plots: dict[str, Array]) -> None:
    def benchmark(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4) if medium else (4.6, 3.8), layout='constrained')
        labels = {'energy': 'Energy distance to test days', 'acf': 'Autocorrelation RMSE', 'cross': 'Cross-correlation RMSE',
                  'spectrum': 'Log spectrum RMSE', 'coherence': 'Coherence RMSE', 'weekend_share_error': 'Weekend-share error'}
        for ax, metric in zip(axes.flat, labels):
            for k, model in enumerate(MODELS):
                a = np.array([float(r[metric]) for r in rows if r['model'] == model])
                colour = HIGHLIGHT.get(model, MUTED)
                ax.scatter(np.full(len(a), k), a, s=14 if medium else 6, color=colour, alpha=.75, linewidths=0)
                ax.hlines(a.mean(), k-.28, k+.28, color=colour if model in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
            ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=40, ha='right')
            ax.set_title(labels[metric], loc='left', fontsize=9.5 if medium else 6.5)
            ax.grid(axis='y', color=GRID, linewidth=.6)
            ax.set_axisbelow(True)
        return fig
    two_media('real-benchmark', benchmark, 'French and German daily load paths: discrepancy from held-out days, lower is better',
              'Dots: five week-blocked splits. Bars: their mean. Blue: temporal-kernel LGT; orange: level-kernel LGT.')

    def profiles(medium: bool) -> plt.Figure:
        names = ('Test', 'Gaussian', 'VAR-residual', 'Block bootstrap', 'LGT-level', 'LGT-temporal')
        fig, axes = plt.subplots(2, 6, figsize=(12, 4.8) if medium else (4.6, 2.5), layout='constrained', sharex=True, sharey='row')
        hours = np.arange(24)
        for j, name in enumerate(names):
            a = plots[name]/1000
            colour = HIGHLIGHT.get(name, INK if name == 'Test' else MUTED)
            for i, country in enumerate(('France', 'Germany')):
                ax = axes[i, j]
                for path in a[:60, :, i]:
                    ax.plot(hours, path, color=colour, alpha=.18, linewidth=.6 if medium else .3)
                ax.plot(hours, a[:, :, i].mean(axis=0), color=INK, linewidth=1.4 if medium else .8)
                ax.grid(color=GRID, linewidth=.5)
                if i == 0:
                    ax.set_title(SHORT.get(name, name), loc='left', fontsize=9.5 if medium else 6.5)
                if j == 0:
                    ax.set_ylabel(f'{country} load (GW)')
                if i == 1:
                    ax.set_xlabel('UTC hour')
                    # Print panels are 0.6 inches wide: two hour ticks instead of four
                    ax.set_xticks((0, 6, 12, 18) if medium else (0, 12))
        return fig
    two_media('real-daily-paths', profiles, 'First split: 60 uncurated days from the test set and from each generator',
              'Thin lines: individual days. Thick line: the mean over all released days.')


def write(rows: list[dict[str, str | int | float]]) -> None:
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    rows, plots, counts = run()
    write(rows)
    print(f'\n{counts["days"]} complete UTC days, 2016-2019; France and Germany; {ex.T} hours; whole ISO weeks split .4/.2/.2/.2')
    print('Mean test discrepancies over five splits (close is diagnostic)')
    print(f'{"model":16s} '+' '.join(f'{m[:9]:>9s}' for m in METRICS))
    for name in MODELS:
        print(f'{name:16s} '+' '.join(f'{np.mean([float(r[m]) for r in rows if r["model"] == name]):9.4f}' for m in METRICS))
    for name in ('Block bootstrap', 'LGT-level', 'LGT-temporal'):
        print(f'{name} selected: '+','.join(str(r['selected']) for r in rows if r['model'] == name))
    for a, b in (('LGT-temporal', 'LGT-level'), ('LGT-temporal', 'VAR-residual'), ('LGT-temporal', 'Block bootstrap'),
                 ('LGT-temporal', 'Gaussian'), ('LGT-level', 'Gaussian')):
        for metric in ('energy', 'acf', 'spectrum', 'dwell', 'weekend_share_error'):
            x = {r['seed']: float(r[metric]) for r in rows if r['model'] == a}
            y = {r['seed']: float(r[metric]) for r in rows if r['model'] == b}
            w = sum(x[s] < y[s]-1e-12 for s in SEEDS)
            t = sum(abs(x[s]-y[s]) <= 1e-12 for s in SEEDS)
            print(f'  {a} vs {b}, {metric}: lower/tied/higher in {w}/{t}/{5-w-t} splits')
    figures(rows, plots)


if __name__ == '__main__':
    main()
