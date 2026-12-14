"""Real-data validation of Part 11 on California housing block groups, as frozen in REAL_DATA_DESIGN.md.

The path policies, widths, budgets, controls, selection rules, step logs and discrimination diagnostics are
those of ``experiment.py``. Only the data differ: real rows from a pinned file instead of the two simulated
laws, discrimination blocks cut from further real rows, and a region-mass error against the test rows (kept
in the ``mode_error`` column) instead of the known-law mode mass. Run ``python real_data.py > real-output.txt``;
it writes ``real-results.tsv``, ``real-selected.tsv``, ``real-steps.tsv``, ``real-initial.tsv`` and the figures.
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
import numpy as np
from scipy.spatial.distance import cdist, pdist

import experiment as ex
from flow import Lift, energy, moments

Array = ex.Array
Row = ex.Row
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'california-housing-lgt-representation-geometry.json'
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


def run(data: Array) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """The ``run`` loop of ``experiment.py`` with real rows and real discrimination blocks."""
    rows: list[Row] = []
    selected: list[Row] = []
    logs: list[Row] = []
    initial: list[Row] = []
    block = ex.BLOCKS*ex.BLOCK_N
    for d, seed in product(ex.DIMS, ex.SEEDS):
        order = np.random.default_rng(np.random.SeedSequence([20261214, 11, d, seed])).permutation(len(data))
        sizes = (ex.N, ex.N_VAL, ex.N_TEST, ex.RELEASE, block, block, block, block, ex.N_PROBE)
        cuts = np.cumsum((0, *sizes))
        train, val, test, oracle, ref, null, alt, independent, oracle_probe = (
            data[order[a:b], :d].copy() for a, b in zip(cuts[:-1], cuts[1:]))
        alt[:, 1] = independent[:, 1]
        ss = np.random.SeedSequence([20261208, 1101, 0, d, seed])
        rng, land_rng, _, kde_rng = (np.random.default_rng(s) for s in ss.spawn(4))
        mu, sd = train.mean(axis=0), train.std(axis=0)

        def scale_blocks(v: Array) -> Array:
            return ((v-mu)/sd).reshape(ex.BLOCKS, ex.BLOCK_N, d)
        blocks = (scale_blocks(ref), scale_blocks(null), scale_blocks(alt))
        train, val, test, oracle, oracle_probe = ((x-mu)/sd for x in (train, val, test, oracle, oracle_probe))
        scale = float(np.median(pdist(train)))
        m, s = moments(train, 1e-5)
        fit, probe, release = (rng.multivariate_normal(m, s, n) for n in (ex.N_FIT, ex.N_PROBE, ex.RELEASE))
        landmarks = [train[land_rng.choice(ex.N, ex.RANK, replace=False)] for _ in range(ex.BUDGETS[-1])]
        close_threshold = float(np.quantile(cdist(val, train).min(axis=1), .05))
        ids = dict(process=PROCESS, dimension=d, seed=seed)
        disc = {(i, w): ex.discrimination(Lift.build(train, l, scale*w, ex.RIDGE), blocks)
                for i, l in enumerate(landmarks, 1) for w in ex.WIDTHS}
        group: list[Row] = []

        def record(method: str, setting: str, attempts: int, z: Array, y: Array, history: list[Row]) -> None:
            avg = lambda k: float(np.mean([float(r[k]) for r in history])) if history else 0.
            desired = sum(float(r['desired']) for r in history)
            metrics = ex.evaluate(y, train, test, mu, sd, 'Gaussian', close_threshold)
            metrics['mode_error'] = region_error(y, test)
            group.append(dict(**ids, method=method, setting=setting, attempts=attempts,
                              accepted=sum(int(r['accepted']) for r in history),
                              candidate_evaluations=sum(int(r['candidates']) for r in history),
                              mean_width=avg('width'), mean_ratio=avg('ratio'),
                              pooled_ratio=sum(float(r['projected']) for r in history)/desired if desired > 1e-14 else 0.,
                              mean_desired=avg('desired'), mean_projected=avg('projected'), mean_disc_auc=avg('disc_auc'),
                              validation_energy=energy(z, val), **metrics))
        record('Gaussian', 'fixed', 0, probe, release, [])
        model, gp = ex.fit_gmm(train, val, seed)
        record('GMM', str(model.n_components), 0, gp, ex.gmm_sample(model, np.random.default_rng(seed+2), ex.RELEASE), [])
        kseed = int(kde_rng.integers(2**32-1))
        h = min((.10, .20, .40, .80), key=lambda h: energy(ex.kde_sample(train, np.random.default_rng(kseed), ex.N_PROBE, h), val))
        record('KDE', f'{h:g}', 0, ex.kde_sample(train, np.random.default_rng(kseed), ex.N_PROBE, h),
               ex.kde_sample(train, kde_rng, ex.RELEASE, h), [])
        record('Oracle', 'held-out rows', 0, oracle_probe, oracle, [])
        for w in ex.WIDTHS:
            c = ex.build_candidate(train, landmarks[0], fit, scale, w, False)
            da, d0, d1 = disc[1, w]
            initial.append(dict(**ids, width=w, desired=c.geom.desired, projected=c.geom.projected, ratio=c.geom.ratio,
                                objective=c.lift.objective(fit, False), disc_auc=da, disc_null=d0, disc_alt=d1))
        for policy in ex.PATHS:
            x, z, y = fit.copy(), probe.copy(), release.copy()
            history: list[Row] = []
            mean_only = policy == 'Annealed mean-only'
            for i, l in enumerate(landmarks, 1):
                widths = ex.WIDTHS if policy in ex.ADAPTIVE else (ex.requested_width(policy, i),)
                candidates = [ex.build_candidate(train, l, x, scale, w, mean_only) for w in widths]
                chosen = ex.select_candidate(candidates, policy) if policy in ex.ADAPTIVE else candidates[0]
                step, before, after, backtracks = ex.accept_step(chosen, x, mean_only)
                if step is not None:
                    x, z, y = step.apply(x), step.apply(z), step.apply(y)
                da, d0, d1 = disc[i, chosen.width]
                row = dict(**ids, method=policy, attempt=i, width=chosen.width, candidates=len(candidates),
                           desired=chosen.geom.desired, projected=chosen.geom.projected, ratio=chosen.geom.ratio,
                           objective_before=before, objective_after=after, accepted=int(step is not None),
                           tau=step.tau if step is not None else 0., backtracks=backtracks,
                           disc_auc=da, disc_null=d0, disc_alt=d1)
                history.append(row)
                logs.append(row)
                if i in ex.BUDGETS:
                    record(policy, 'path', i, z, y, history)
        for policy in (*ex.PATHS, 'Fixed best'):
            selected.append(dict(requested=policy, **ex.choose(group, policy)))
        rows.extend(group)
        print(f'{PROCESS} d={d} seed={seed}: {len(group)} rows, {len(ex.PATHS)*ex.BUDGETS[-1]} attempted steps', flush=True)
    return rows, selected, logs, initial


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, ORANGE = '#257de0', '#f47230'
CREDIT = ('Data: California housing, 1990 census block groups (Pace and Barry 1997), handson-ml2 copy.\n'
          'Code: Medium-Blog/lgt-representation-geometry/real_data.py. Figure: Diogo Ribeiro.')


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


SHOWN = ('Gaussian', 'GMM', 'KDE', 'Annealed mean-only', 'Annealed LGT', 'Fixed best', 'Ratio', 'Guarded ratio', 'Projected power', 'Oracle')
SHORT = {'Annealed mean-only': 'Annealed mean-only', 'Annealed LGT': 'Annealed LGT', 'Oracle': 'Held-out rows'}


def figures(rows: list[Row], selected: list[Row], initial: list[Row]) -> None:
    (HERE/'figures').mkdir(exist_ok=True)

    def get(d: int, name: str, key: str) -> list[float]:
        if name in ex.CONTROLS:
            return [float(r[key]) for r in rows if r['dimension'] == d and r['method'] == name]
        return [float(r[key]) for r in selected if r['dimension'] == d and r['requested'] == name]

    def selected_fidelity(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(12 if medium else 4.6, 3.8 if medium else 2.1), layout='constrained')
        for ax, d in zip(axes, ex.DIMS):
            key = 'test_energy' if d == 2 else 'structured_energy'
            for i, name in enumerate(SHOWN):
                v = get(d, name, key)
                color = BLUE if name in ('Annealed LGT', 'Fixed best', *ex.ADAPTIVE) else ORANGE if name == 'Annealed mean-only' else MUTED
                ax.scatter([i]*len(v), v, s=14 if medium else 4, color=color, alpha=.8, linewidths=0)
                ax.hlines(np.mean(v), i-.3, i+.3, color=color if color != MUTED else INK, linewidth=2 if medium else 1.1)
            ax.set_xticks(range(len(SHOWN)), [SHORT.get(n, n) for n in SHOWN], rotation=40, ha='right')
            ax.set_title(f'd = {d}: ' + ('test energy' if d == 2 else 'energy on longitude and latitude'), loc='left',
                         fontsize=10 if medium else 6.5)
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-selected', selected_fidelity, 'California housing: validation-selected kernel policies against classical controls',
              'Dots: five random draws of rows. Bars: their mean. Lower is better. Blue: LGT paths; orange: the means-only ablation.')

    def widths(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(11 if medium else 4.6, 3.6 if medium else 2), layout='constrained')
        for ax, d in zip(axes, ex.DIMS):
            w = np.array(ex.WIDTHS)
            ratio = [np.mean([float(r['ratio']) for r in initial if r['dimension'] == d and r['width'] == x]) for x in w]
            auc = [np.mean([float(r['disc_auc']) for r in initial if r['dimension'] == d and r['width'] == x]) for x in w]
            ax.plot(w, ratio, color=BLUE, marker='o', label='lifting ratio')
            ax.plot(w, auc, color=INK, marker='s', label='discrimination AUC')
            ax.axhline(.5, color=MUTED, linestyle='--', linewidth=.8)
            ax.set_xscale('log')
            ax.set_xticks(w, [f'{x:g}' for x in w])
            ax.set_ylim(0, 1.02)
            ax.set_xlabel('Width (multiple of median distance)')
            ax.set_title(f'd = {d}: first-step candidates', loc='left', fontsize=10 if medium else 6.5)
            ax.grid(color=GRID, linewidth=.6)
        axes[0].legend(loc='lower left', fontsize=8 if medium else 5)
        return fig
    two_media('real-widths', widths, 'Alignment and discrimination of the candidate kernel widths on real rows',
              'Means over five draws. Lifting ratio: share of the prescribed displacement realised. AUC: removing the longitude-latitude link.')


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
    rows, selected, logs, initial = run(data)
    for name, records in (('real-results.tsv', rows), ('real-selected.tsv', selected), ('real-steps.tsv', logs),
                          ('real-initial.tsv', initial)):
        write(HERE/name, records)
    ex.PROCESSES = (PROCESS,)
    ex.summary(rows, selected, logs, initial)
    figures(rows, selected, initial)


if __name__ == '__main__':
    main()
