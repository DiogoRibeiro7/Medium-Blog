"""Real-data validation of Part 10 on California housing block groups, as frozen in REAL_DATA_DESIGN.md.

The factorial grid, fields, controls, selection policies, metrics and factorial effects are those of
``experiment.py``. Only the data differ: real rows from a pinned file instead of the two simulated laws,
and a region-mass error against the test rows (kept in the ``mode_error`` column) instead of the
known-law mode mass. Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv``,
``real-selected.tsv``, ``real-effects.tsv`` and the real-data figures.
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
import hashlib
import json
import urllib.request
from itertools import product
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.spatial.distance import cdist, pdist

import experiment as ex
from flow import checkpoints, energy, moments

Array = ex.Array
Row = ex.Row
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'california-housing-lgt-regularisation.json'
CACHE = HERE/'.cache'/'california-housing'
PROCESS = 'California housing'
FEATURES = ('longitude', 'latitude', 'log median income', 'housing median age', 'log rooms per household',
            'log bedrooms per household', 'log population', 'log persons per household')


def fetch(contract: Path = CONTRACT, cache: Path = CACHE) -> Path:
    """Download the pinned file once and check its size and SHA-256 on every run."""
    spec = json.loads(contract.read_text(encoding='utf-8'))['files'][0]
    path = cache/Path(spec['path']).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(spec['url'], timeout=120) as response:
            path.write_bytes(response.read())
    body = path.read_bytes()
    if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
        raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
    return path


def pool(path: Path) -> Array:
    """Eight features per block group; rows with a missing value, or a non-positive value in a logged or
    divided column, are removed."""
    positive = ('total_rooms', 'total_bedrooms', 'population', 'households', 'median_income')
    out = []
    with path.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            used = ('longitude', 'latitude', 'housing_median_age', *positive)
            if any(r[c] == '' for c in used) or any(float(r[c]) <= 0 for c in positive):
                continue
            v = {c: float(r[c]) for c in used}
            out.append((v['longitude'], v['latitude'], np.log(v['median_income']), v['housing_median_age'],
                        np.log(v['total_rooms']/v['households']), np.log(v['total_bedrooms']/v['households']),
                        np.log(v['population']), np.log(v['population']/v['households'])))
    return np.array(out)


def region_error(release: Array, test: Array) -> float:
    """Absolute difference in the share of rows with positive standardised first coordinate."""
    return abs(float(np.mean(release[:, 0] > 0))-float(np.mean(test[:, 0] > 0)))


def run(data: Array) -> tuple[list[Row], list[Row]]:
    """The ``run`` loop of ``experiment.py`` with real rows; every other step unchanged."""
    rows: list[Row] = []
    selected: list[Row] = []
    for d, n, seed in product(ex.DIMS, ex.SIZES, ex.SEEDS):
        order = np.random.default_rng(np.random.SeedSequence([20261214, 10, d, n, seed])).permutation(len(data))
        sizes = (n, ex.N_VAL, ex.N_TEST, ex.N_RELEASE, ex.N_PROBE)
        cuts = np.cumsum((0, *sizes))
        train, val, test, oracle, oracle_probe = (data[order[a:b], :d] for a, b in zip(cuts[:-1], cuts[1:]))
        base = np.random.SeedSequence([20261208, 0, d, n, seed])
        rng, landmarks, kde_rng, boot_rng = [np.random.default_rng(s) for s in base.spawn(4)]
        mu, sd = train.mean(axis=0), train.std(axis=0)
        train, val, test, oracle, oracle_probe = ((a-mu)/sd for a in (train, val, test, oracle, oracle_probe))
        m, s = moments(train, 1e-5)
        fitted, probe, release = (rng.multivariate_normal(m, s, size) for size in (ex.N_FIT, ex.N_PROBE, ex.N_RELEASE))
        perms = np.stack([landmarks.permutation(n) for _ in range(ex.BUDGETS[-1])])
        scale = float(np.median(pdist(train)))
        close_threshold = float(np.quantile(cdist(val, train).min(axis=1), .05))
        group: list[Row] = []

        def record(family: str, rank: int, ridge: float, width: float, attempts: int, p: Array, y: Array,
                   accepted: int = 0, backtracks: int = 0, max_velocity: float = 0.) -> None:
            metrics = ex.evaluate(y, train, test, mu, sd, 'Gaussian', close_threshold)
            metrics['mode_error'] = region_error(y, test)
            group.append(dict(process=PROCESS, dimension=d, n_train=n, seed=seed, family=family, rank=rank, ridge=ridge,
                              width=width, attempts=attempts, accepted=accepted, backtracks=backtracks,
                              max_velocity=max_velocity, validation_energy=energy(p, val), **metrics))
        record('Gaussian', 0, 0., 0., 0, probe, release)
        kseed = int(kde_rng.integers(2**32-1))
        h = min((.10, .20, .40, .80), key=lambda h: energy(ex.kde_sample(train, np.random.default_rng(kseed), ex.N_PROBE, h), val))
        record('KDE', 0, 0., h, 0, ex.kde_sample(train, np.random.default_rng(kseed), ex.N_PROBE, h),
               ex.kde_sample(train, kde_rng, ex.N_RELEASE, h))
        record('Bootstrap', 0, 0., 0., 0, train[boot_rng.integers(n, size=ex.N_PROBE)], train[boot_rng.integers(n, size=ex.N_RELEASE)])
        record('Oracle', 0, 0., 0., 0, oracle_probe, oracle)
        for family in ex.FAMILIES:
            for rank, ridge, width in product(ex.RANKS, ex.RIDGES if family == 'LGT' else (ex.RIDGES[0],), ex.WIDTHS):
                for budget, cp in checkpoints(train, fitted, probe, release, perms, rank, scale*width, ridge,
                                              family == 'Mean-only', ex.BUDGETS).items():
                    record(family, rank, ridge, width, budget, cp.probe, cp.release, cp.accepted, cp.backtracks, cp.max_velocity)
        for family in ex.FAMILIES:
            for policy in ('early', 'terminal'):
                chosen = ex.choose(group, family, policy == 'terminal')
                selected.append(dict(policy=policy, requested_family=family, **chosen))
        rows.extend(group)
        print(f'{PROCESS} d={d} n={n} seed={seed}: {len(group)} rows', flush=True)
    return rows, selected


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, ORANGE = '#257de0', '#f47230'
CREDIT = ('Data: California housing, 1990 census block groups (Pace and Barry 1997), handson-ml2 copy.\n'
          'Code: Medium-Blog/lgt-regularisation/real_data.py. Figure: Diogo Ribeiro.')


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


POLICIES = (('Gaussian', None), ('KDE', None), ('Bootstrap', None), ('Mean-only', 'early'), ('LGT', 'early'),
            ('LGT', 'terminal'), ('Oracle', None))
LABELS = {('Gaussian', None): 'Gaussian', ('KDE', None): 'KDE', ('Bootstrap', None): 'Bootstrap',
          ('Mean-only', 'early'): 'Mean-only, selected', ('LGT', 'early'): 'LGT, selected',
          ('LGT', 'terminal'): 'LGT, 16 attempts', ('Oracle', None): 'Held-out rows'}


def values(rows: list[Row], selected: list[Row], d: int, n: int, family: str, policy: str | None, key: str) -> list[float]:
    if policy is None:
        return [float(r[key]) for r in rows if r['dimension'] == d and r['n_train'] == n and r['family'] == family]
    return [float(r[key]) for r in selected if r['dimension'] == d and r['n_train'] == n
            and r['requested_family'] == family and r['policy'] == policy]


def figures(rows: list[Row], selected: list[Row]) -> None:
    (HERE/'figures').mkdir(exist_ok=True)
    cells = list(product(ex.DIMS, ex.SIZES))

    def policies_print() -> plt.Figure:
        """Print layout: policies on the vertical axis, so that their names are set horizontally once,
        on the left; values on the horizontal axis, shared along each row as the Medium figure shares them."""
        fig, axes = plt.subplots(2, 4, figsize=(4.6, 3.0), layout='constrained', sharey=True)
        for c, (d, n) in enumerate(cells):
            for r, (key, label) in enumerate((('test_energy', 'Test energy'), ('mia_auc', 'Membership AUC'))):
                ax = axes[r, c]
                if c:
                    ax.sharex(axes[r, 0])
                for i, pol in enumerate(POLICIES):
                    v = values(rows, selected, d, n, *pol, key)
                    color = BLUE if pol[0] == 'LGT' else ORANGE if pol[0] == 'Mean-only' else MUTED
                    ax.scatter(v, [i]*len(v), s=4, color=color, alpha=.8, linewidths=0)
                    ax.vlines(np.mean(v), i-.3, i+.3, color=color if color != MUTED else INK, linewidth=1.1)
                if key == 'mia_auc':
                    ax.axvline(.5, color=INK, linestyle='--', linewidth=.8)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
                ax.grid(axis='x', color=GRID, linewidth=.6)
                ax.tick_params(axis='y', length=0)
                ax.set_xlabel(label)
                if r == 0:
                    ax.set_title(f'$d$ = {d}, $n$ = {n}', loc='left', fontsize=6.5)
        axes[0, 0].set_yticks(range(len(POLICIES)), [LABELS[p] for p in POLICIES])
        axes[0, 0].set_ylim(len(POLICIES) - .5, -.5)
        return fig

    def policies(medium: bool) -> plt.Figure:
        if not medium:
            return policies_print()
        fig, axes = plt.subplots(2, 4, figsize=(12 if medium else 4.6, 6 if medium else 3.2), layout='constrained', sharey='row')
        for c, (d, n) in enumerate(cells):
            for r, (key, label) in enumerate((('test_energy', 'Test energy'), ('mia_auc', 'Membership AUC'))):
                ax = axes[r, c]
                for i, pol in enumerate(POLICIES):
                    v = values(rows, selected, d, n, *pol, key)
                    color = BLUE if pol[0] == 'LGT' else ORANGE if pol[0] == 'Mean-only' else MUTED
                    ax.scatter([i]*len(v), v, s=14 if medium else 4, color=color, alpha=.8, linewidths=0)
                    ax.hlines(np.mean(v), i-.3, i+.3, color=BLUE if pol[0] == 'LGT' else ORANGE if pol[0] == 'Mean-only' else INK,
                              linewidth=2 if medium else 1.1)
                if key == 'mia_auc':
                    ax.axhline(.5, color=INK, linestyle='--', linewidth=.8)
                ax.set_xticks(range(len(POLICIES)), [LABELS[p] for p in POLICIES] if r == 1 else [], rotation=40, ha='right')
                ax.grid(axis='y', color=GRID, linewidth=.6)
                if r == 0:
                    ax.set_title(f'd = {d}, n = {n}', loc='left', fontsize=10 if medium else 6.5)
                if c == 0:
                    ax.set_ylabel(label)
        return fig
    two_media('real-policies', policies, 'California housing: fidelity and membership AUC of the selected policies',
              'Dots: five random draws of rows per cell. Bars: their mean. Lower test energy is better; 0.5 AUC means the attack fails.')

    def fit_vs_test(medium: bool) -> plt.Figure:
        # Print: one x label and one legend for the row, above the panels, instead of four labels that run
        # into each other and a legend over the points
        fig, axes = plt.subplots(1, 4, figsize=(12 if medium else 4.6, 3.4 if medium else 2.0), layout='constrained')
        for ax, (d, n) in zip(axes, cells):
            grid = [r for r in rows if r['dimension'] == d and r['n_train'] == n and r['family'] in ex.FAMILIES]
            for family, color in (('Mean-only', ORANGE), ('LGT', BLUE)):
                g = [r for r in grid if r['family'] == family]
                ax.scatter([float(r['train_energy']) for r in g], [float(r['test_energy']) for r in g], s=8 if medium else 2,
                           color=color, alpha=.5, linewidths=0, label=family)
            o = [r for r in rows if r['dimension'] == d and r['n_train'] == n and r['family'] == 'Oracle']
            ax.scatter([float(r['train_energy']) for r in o], [float(r['test_energy']) for r in o], s=22 if medium else 6,
                       color=INK, marker='x', label='Held-out rows')
            ax.set_title(f'd = {d}, n = {n}' if medium else f'$d$ = {d}, $n$ = {n}', loc='left', fontsize=10 if medium else 6.5)
            ax.grid(color=GRID, linewidth=.6)
            if medium:
                ax.set_xlabel('Energy to training rows')
            else:
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        axes[0].set_ylabel('Energy to test rows')
        if medium:
            axes[0].legend(loc='upper left', fontsize=8)
        else:
            fig.supxlabel('Energy to training rows', fontsize=7)
            fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3, fontsize=6.5,
                       markerscale=2, handletextpad=.3, columnspacing=1.2)
        return fig
    two_media('real-fit-vs-test', fit_vs_test, 'Training fit against independent fidelity, every grid checkpoint',
              'Each point is one checkpoint of the factorial grid in one random draw of rows.')


def write(path: Path, rows: list[Row]) -> None:
    """Tab-separated version of ``experiment.write`` (same number format)."""
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.10g}' if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    data = pool(fetch())
    print(f'{PROCESS}: {len(data)} block groups after removing incomplete rows; features {", ".join(FEATURES)}')
    rows, selected = run(data)
    write(HERE/'real-results.tsv', rows)
    write(HERE/'real-selected.tsv', selected)
    ex.PROCESSES = (PROCESS,)
    write(HERE/'real-effects.tsv', ex.factorial_effects(rows))
    ex.summarize(rows, selected)
    figures(rows, selected)


if __name__ == '__main__':
    main()
