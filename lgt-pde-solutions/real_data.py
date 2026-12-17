"""Real-data validation of Part 8 with materials from FORCE 2020 resistivity logs, as frozen in REAL_DATA_DESIGN.md.

Each 64-sample window of deep resistivity becomes one material: the least-squares coefficients of its
log-conductivity on the four-term basis of the benchmark. Everything after the materials is the ``run``
loop of ``experiment.py``. Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv``,
``real-materials.tsv`` (one row per window) and the real-data figures.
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
from collections import defaultdict
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from flow import apply_flow, fit_flow, moments

Array = ex.Array
Row = ex.Row
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'force-2020-lgt-pde-solutions.json'
CACHE = HERE/'.cache'/'force-2020'
PROCESS = 'Real material'
WINDOW, STEP, TOLERANCE = ex.CELLS, .152, .01


def fetch() -> list[Path]:
    """Download each pinned file once and check its size and SHA-256 on every run."""
    out = []
    for spec in json.loads(CONTRACT.read_text(encoding='utf-8'))['files']:
        path = CACHE/Path(spec['path']).name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            CACHE.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec['url'], timeout=300) as response:
                path.write_bytes(response.read())
        body = path.read_bytes()
        if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
        out.append(path)
    return out


def windows(paths: list[Path]) -> tuple[list[tuple[str, float]], Array]:
    """Greedy non-overlapping 64-sample windows of positive deep resistivity at regular depth steps."""
    logs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for path in paths:
        with path.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f, delimiter=';'):
                rdep = float(r['RDEP']) if r['RDEP'] else float('nan')
                logs[r['WELL']].append((float(r['DEPTH_MD']), rdep))
    ids, profiles = [], []
    for well in sorted(logs):
        rows = sorted(logs[well])
        depth = np.array([d for d, _ in rows])
        rdep = np.array([v for _, v in rows])
        valid = np.isfinite(rdep) & (rdep > 0)
        i = 0
        while i+WINDOW <= len(rows):
            if valid[i:i+WINDOW].all() and np.all(np.abs(np.diff(depth[i:i+WINDOW])-STEP) < TOLERANCE):
                ids.append((well, float(depth[i])))
                profiles.append(np.log(1/rdep[i:i+WINDOW]))
                i += WINDOW
            else:
                i += 1
    return ids, np.array(profiles)


def project(profiles: Array) -> tuple[Array, Array]:
    """Least-squares coefficients of log-conductivity on BASIS, and each window's explained share."""
    theta, *_ = np.linalg.lstsq(ex.BASIS, profiles.T, rcond=None)
    fit = (ex.BASIS@theta).T
    centred = profiles-profiles.mean(axis=1, keepdims=True)
    total = (centred**2).sum(axis=1)
    resid = ((profiles-fit)**2).sum(axis=1)
    return theta.T, 1-resid/np.maximum(total, 1e-300)


def run(materials: Array) -> tuple[list[Row], dict[str, dict[str, tuple[Array, Array]]]]:
    """The ``run`` loop of ``experiment.py`` with real materials; every other step unchanged."""
    rows: list[Row] = []
    examples = {}
    for seed in ex.SEEDS:
        base = seed*100000+20000000
        order = np.random.default_rng(np.random.SeedSequence([20261214, 8, seed])).permutation(len(materials))
        cuts = np.cumsum((0, ex.N, ex.N, ex.RELEASE, ex.RELEASE))
        tr, va, te, oracle = (materials[order[a:b]] for a, b in zip(cuts[:-1], cuts[1:]))
        rng = np.random.default_rng(base)
        u, v, t, o = map(ex.solve, (tr, va, te, oracle))
        pod = ex.POD.fit(u)
        c, vc = pod.encode(u), pod.encode(v)
        ts, cs = ex.Scale.fit(tr), ex.Scale.fit(c)
        train = np.column_stack((ts.transform(tr), cs.transform(c)))
        val = np.column_stack((ts.transform(va), cs.transform(vc)))
        scale = float(np.sqrt(np.mean((u[:, 1:-1]-u[:, 1:-1].mean(axis=0))**2)))
        m, s = moments(train, 1e-5)
        fitted, probe, noise = (rng.multivariate_normal(m, s, n) for n in (ex.N, ex.N, ex.RELEASE))
        fields_m, km = fit_flow(train, val, fitted, probe, base+100, True)
        fields_l, kl = fit_flow(train, val, fitted, probe, base+100, False)
        gmm = ex.fit_gmm(train, val, base+200)
        g = ex.mixture_sample(gmm, np.random.default_rng(base+201), ex.RELEASE)
        l = apply_flow(noise, fields_l, kl)

        def decode(z: Array) -> tuple[Array, Array]:
            return ts.inverse(z[:, :4]), pod.decode(cs.inverse(z[:, 4:]))
        gtheta, gu = decode(g)
        ltheta, lu = decode(l)
        gp, length = ex.fit_gp(ts.transform(tr), c, ts.transform(va), vc, cs)
        samples = {'Gaussian-POD': decode(noise), 'GMM-POD': (gtheta, gu),
                   'Mean-only-POD': decode(apply_flow(noise, fields_m, km)), 'LGT-POD': (ltheta, lu),
                   'GMM-GP': (gtheta, pod.decode(cs.inverse(gp.predict(g[:, :4])))),
                   'GMM-solve': (gtheta, ex.solve(gtheta)), 'LGT-Galerkin': (ltheta, pod.galerkin(ltheta)),
                   'LGT-solve': (ltheta, ex.solve(ltheta)), 'Oracle-POD': (oracle, pod.decode(pod.encode(o))),
                   'Oracle-solve': (oracle, o)}
        choices = {'GMM-POD': str(gmm.n_components), 'GMM-GP': f'components={gmm.n_components};length={length:g}',
                   'GMM-solve': str(gmm.n_components), 'Mean-only-POD': str(km), 'LGT-POD': str(kl),
                   'LGT-Galerkin': str(kl), 'LGT-solve': str(kl)}
        for name in ex.MODELS:
            theta, field = samples[name]
            rows.append(dict(process=PROCESS, seed=seed, model=name, selected=choices.get(name, 'fixed'),
                             **ex.evaluate(theta, field, te, t, ts, scale)))
        if seed == ex.SEEDS[0]:
            examples[PROCESS] = {'Test': (te, t), **samples}
        print(f'{PROCESS} seed {seed}: GMM={gmm.n_components}; GP={length:g}; mean/LGT={km}/{kl}', flush=True)
    return rows, examples


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
BLUE, ORANGE = '#257de0', '#f47230'
CREDIT = ('Data: FORCE 2020 well logs, 20 test wells, deep resistivity (Bormann et al. 2020, NLOD 2.0).\n'
          'Code: Medium-Blog/lgt-pde-solutions/real_data.py. Figure: Diogo Ribeiro.')
LABELS = {'Gaussian-POD': 'Gaussian', 'GMM-POD': 'GMM', 'Mean-only-POD': 'Mean-only', 'LGT-POD': 'LGT', 'GMM-GP': 'GMM-GP',
          'GMM-solve': 'GMM-solve', 'LGT-Galerkin': 'LGT-Galerkin', 'LGT-solve': 'LGT-solve', 'Oracle-POD': 'Held-out POD',
          'Oracle-solve': 'Held-out'}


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


def figures(rows: list[Row], examples: dict[str, dict[str, tuple[Array, Array]]], profiles: Array, theta: Array) -> None:
    (HERE/'figures').mkdir(exist_ok=True)

    def materials(medium: bool) -> plt.Figure:
        # Print: one legend above the panels instead of two inside them, the y label on the first window
        # only and a shorter title over the coefficients, so that nothing covers the curves at 4.6 inches
        fig, axes = plt.subplots(1, 3, figsize=(12 if medium else 4.6, 3.6 if medium else 2.1), layout='constrained')
        fit = theta@ex.BASIS.T
        for i, (ax, k) in enumerate(zip(axes[:2], (0, len(profiles)//2))):
            ax.plot(ex.MID, profiles[k], color=MUTED, linewidth=1, label='measured ln σ')
            ax.plot(ex.MID, fit[k], color=BLUE, linewidth=2 if medium else 1.4, label='four-term projection')
            ax.set_xlabel('Position in window')
            if medium or i == 0:
                ax.set_ylabel('ln conductivity (S/m)')
            ax.grid(color=GRID, linewidth=.6)
            ax.set_title(f'Window {k+1}', loc='left', fontsize=10 if medium else 6.5)
        if medium:
            axes[0].legend(fontsize=8, loc='best')
        test, _ = examples[PROCESS]['Test']
        lgt, _ = examples[PROCESS]['LGT-POD']
        gmm, _ = examples[PROCESS]['GMM-POD']
        ax = axes[2]
        ax.scatter(test[:, 0], test[:, 1], s=4 if medium else 1, color=INK, alpha=.4, linewidths=0, label='test windows')
        ax.scatter(lgt[:, 0], lgt[:, 1], s=4 if medium else 1, color=BLUE, alpha=.4, linewidths=0, label='LGT')
        ax.set_xlabel('θ₁ (level)')
        ax.set_ylabel('θ₂ (sin 2πx)')
        ax.grid(color=GRID, linewidth=.6)
        ax.set_title('Material coefficients, first split' if medium else 'Coefficients, first split',
                     loc='left', fontsize=10 if medium else 6.5)
        if medium:
            ax.legend(fontsize=8, loc='best', markerscale=3)
        else:
            handles = axes[0].get_legend_handles_labels()[0] + ax.get_legend_handles_labels()[0]
            labels = ['measured ln σ', 'four-term projection', 'test windows', 'LGT']
            fig.legend(handles, labels, loc='outside upper center', ncol=4, fontsize=6.5, markerscale=4,
                       handlelength=1.6, columnspacing=1.2)
        return fig
    two_media('real-materials', materials, 'Real materials: resistivity windows projected on the four-term law',
              'Left: two measured log-conductivity windows and their projections. Right: first two coefficients, test windows and LGT.')

    def scores(medium: bool) -> plt.Figure:
        keys = (('joint_energy', 'Joint energy', False), ('relative_l2', 'Paired relative L2', True), ('residual', 'Relative residual', True))
        fig, axes = plt.subplots(1, 3, figsize=(12 if medium else 4.6, 3.8 if medium else 2), layout='constrained')
        for ax, (key, title, log) in zip(axes, keys):
            for j, name in enumerate(ex.MODELS):
                a = np.array([float(r[key]) for r in rows if r['model'] == name])
                if log:
                    a = np.maximum(a, 1e-14)
                color = BLUE if name.startswith('LGT') else ORANGE if name.startswith('Mean') else MUTED
                ax.scatter([j]*len(a), a, s=14 if medium else 4, color=color, alpha=.8, linewidths=0)
                ax.hlines(a.mean(), j-.3, j+.3, color=color if color != MUTED else INK, linewidth=2 if medium else 1.1)
            if log:
                ax.set_yscale('log')
            ax.set_xticks(range(len(ex.MODELS)), [LABELS[m] for m in ex.MODELS], rotation=45, ha='right')
            ax.set_title(title, loc='left', fontsize=10 if medium else 6.5)
            ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-scores', scores, 'Generated materials and solutions from real resistivity: fidelity and physics',
              'Dots: five random splits of the windows. Bars: their mean. Lower is better. Solver-based rows have zero paired error.')


def main() -> None:
    ids, profiles = windows(fetch())
    theta, share = project(profiles)
    wells = sorted({w for w, _ in ids})
    total = ((profiles-profiles.mean(axis=1, keepdims=True))**2).sum()
    pooled = 1-((profiles-(theta@ex.BASIS.T))**2).sum()/total
    print(f'{len(profiles)} windows of {WINDOW} samples from {len(wells)} wells; projection explains {pooled:.3f} of the '
          f'within-window variance of ln conductivity (median window {np.median(share):.3f})')
    print('theta means ' + ', '.join(f'{v:.3f}' for v in theta.mean(axis=0)) + '; sds ' + ', '.join(f'{v:.3f}' for v in theta.std(axis=0)))
    with (HERE/'real-materials.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(('well', 'top_depth_md', 'theta1', 'theta2', 'theta3', 'theta4', 'explained_share'))
        for (well, top), th, sh in zip(ids, theta, share):
            writer.writerow((well, f'{top:.3f}', *(f'{v:.10g}' for v in th), f'{sh:.10g}'))
    rows, examples = run(theta)
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.10g}' if isinstance(v, float) else v for k, v in row.items()})
    print(f'\n{PROCESS}: five-split means')
    print(f'{"model":17s} '+' '.join(f'{m:>14s}' for m in ex.METRICS))
    for name in ex.MODELS:
        a = [r for r in rows if r['model'] == name]
        print(f'{name:17s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):14.6g}' for m in ex.METRICS))
    for a, b in (('LGT-POD', 'Mean-only-POD'), ('LGT-POD', 'GMM-POD'), ('LGT-POD', 'Gaussian-POD')):
        for key in ('joint_energy', 'relative_l2', 'residual'):
            x = {r['seed']: float(r[key]) for r in rows if r['model'] == a}
            y = {r['seed']: float(r[key]) for r in rows if r['model'] == b}
            d = [x[s]-y[s] for s in ex.SEEDS]
            print(f'  {a} vs {b}, {key}: lower/tied/higher in {sum(v < -1e-12 for v in d)}/{sum(abs(v) <= 1e-12 for v in d)}/'
                  f'{sum(v > 1e-12 for v in d)} splits')
    figures(rows, examples, profiles, theta)


if __name__ == '__main__':
    main()
