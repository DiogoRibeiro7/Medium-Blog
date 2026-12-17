"""Real-data validation of Part 1 on Old Faithful and the Fiji earthquakes, as frozen in REAL_DATA_DESIGN.md.

The transport fields, objective and energy are those of ``experiment.py``. ``fit_real`` is its ``fit``
with the two corrections stated in the design: the ridge is always 1e-4 and the zero-step checkpoint is
a candidate. Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` and the
real-data figures, for Medium in ``figures/`` and for print in ``figures/print/``.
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
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACTS = (HERE.parent/'data_sources'/'rdatasets-faithful-lgt-foundations.json',
             HERE.parent/'data_sources'/'rdatasets-quakes-lgt-foundations.json')
CACHE = HERE/'.cache'/'rdatasets'
DATASETS = {'Old Faithful': ('faithful', ('eruptions', 'waiting'), ('Eruption (min)', 'Waiting (min)')),
            'Fiji quakes': ('quakes', ('long', 'lat'), ('Longitude', 'Latitude'))}
SEEDS = (11, 23, 37, 51, 79)
DRAWS = 600
MODELS = ('Gaussian', 'Mean-only', 'LGT', 'GMM', 'KDE', 'Resample', 'Held-out')


def fetch() -> dict[str, Path]:
    """Download each pinned file once and check its size and SHA-256 on every run."""
    out = {}
    for contract in CONTRACTS:
        for spec in json.loads(contract.read_text(encoding='utf-8'))['files']:
            path = CACHE/Path(spec['path']).name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
                CACHE.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(spec['url'], timeout=120) as response:
                    path.write_bytes(response.read())
            body = path.read_bytes()
            if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
                raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
            out[path.stem] = path
    return out


def load(paths: dict[str, Path], name: str) -> Array:
    stem, cols, _ = DATASETS[name]
    with paths[stem].open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r[c]) for c in cols] for r in rows])


def split(x: Array, index: int, seed: int) -> tuple[Array, Array, Array, Array]:
    """Training 40%, validation 20%, test 20%, held-out reference the rest."""
    order = np.random.default_rng(np.random.SeedSequence([20261214, index, seed])).permutation(len(x))
    n = len(x)
    a, b = int(.4*n), int(.2*n)
    cut = np.cumsum([a, b, b])
    return x[order[:cut[0]]], x[order[cut[0]:cut[1]]], x[order[cut[1]:cut[2]]], x[order[cut[2]:]]


def fit_real(train: Array, validation: Array, source: Array, probe: Array, test_noise: Array, seed: int, *,
             mean_only: bool = False) -> tuple[Array, int, float]:
    """``experiment.fit`` with ridge 1e-4 always and the zero-step checkpoint as a screened candidate."""
    rng = np.random.default_rng(seed)
    x, z = source.copy(), probe.copy()
    steps: list[ex.Step] = []
    reference = ex.nearest(validation, train)
    threshold = np.quantile(reference, .05)

    def eligible(points: Array) -> bool:
        nn = ex.nearest(points, train)
        return bool(np.median(nn) >= .95*np.median(reference) and np.mean(nn < threshold) <= .10)
    best = (ex.energy(z, validation), 0) if eligible(z) else (float('inf'), -1)
    ridge = 1e-4
    for sigma in np.geomspace(2.0, .35, 6):
        for _ in range(6):
            landmarks = train[rng.choice(len(train), 48, replace=False)]
            step = ex.field(x, train, landmarks, float(sigma), ridge, mean_only=mean_only)
            before = ex.objective(x, train, landmarks, float(sigma), ridge, mean_only=mean_only)
            tau = 1.0
            for _ in range(12):
                s = ex.Step(step.landmarks, step.sigma, step.a, step.c, tau)
                candidate = s.apply(x)
                if ex.objective(candidate, train, landmarks, float(sigma), ridge, mean_only=mean_only) <= before+1e-12:
                    break
                tau *= .5
            else:
                continue
            x, z = candidate, s.apply(z)
            steps.append(s)
            if eligible(z):
                score = ex.energy(z, validation)
                if score < best[0]:
                    best = (score, len(steps))
    if best[1] < 0:
        raise RuntimeError('No eligible checkpoint')
    fresh = test_noise.copy()
    for step in steps[:best[1]]:
        fresh = step.apply(fresh)
    return fresh, best[1], best[0]


def mixture_sample(model: GaussianMixture, rng: np.random.Generator, n: int) -> Array:
    ids = rng.choice(model.n_components, size=n, p=model.weights_)
    out = np.empty((n, model.means_.shape[1]))
    for i, (mu, cov) in enumerate(zip(model.means_, model.covariances_)):
        mask = ids == i
        out[mask] = rng.multivariate_normal(mu, cov, int(mask.sum()))
    return out


def fit_gmm(train: Array, val: Array, seed: int) -> tuple[GaussianMixture, Array]:
    """1, 2, 4 or 8 full-covariance components, chosen by validation energy of 600 draws."""
    candidates = []
    for k in (1, 2, 4, 8):
        m = GaussianMixture(n_components=k, covariance_type='full', reg_covar=1e-5, n_init=3, max_iter=400,
                            random_state=seed).fit(train)
        if not m.converged_:
            raise RuntimeError(f'GMM {k} failed to converge')
        candidates.append((ex.energy(mixture_sample(m, np.random.default_rng(seed+1), DRAWS), val), k, m))
    _, _, best = min(candidates, key=lambda c: (c[0], c[1]))
    return best, mixture_sample(best, np.random.default_rng(seed+2), DRAWS)


def kde_sample(train: Array, rng: np.random.Generator, n: int, h: float) -> Array:
    return train[rng.integers(len(train), size=n)]+h*rng.normal(size=(n, train.shape[1]))


def run() -> tuple[list[dict[str, str | int | float]], dict[str, dict[str, Array]]]:
    paths = fetch()
    rows: list[dict[str, str | int | float]] = []
    examples: dict[str, dict[str, Array]] = {}
    for index, name in enumerate(DATASETS):
        data = load(paths, name)
        print(f'{name}: {len(data)} rows', flush=True)
        for seed in SEEDS:
            train_raw, val_raw, test_raw, ref_raw = split(data, index, seed)
            mu, sd = train_raw.mean(axis=0), train_raw.std(axis=0)
            train, val, test, ref = ((v-mu)/sd for v in (train_raw, val_raw, test_raw, ref_raw))
            rng = np.random.default_rng(np.random.SeedSequence([20261214, index, seed, 1]))
            m, cov = train.mean(axis=0), np.cov(train, rowvar=False, bias=True)
            source, probe, noise = (rng.multivariate_normal(m, cov, DRAWS) for _ in range(3))
            mean_only, km, _ = fit_real(train, val, source, probe, noise, seed+100, mean_only=True)
            lgt, kl, _ = fit_real(train, val, source, probe, noise, seed+100)
            gmm, gmm_draws = fit_gmm(train, val, seed+200)
            kseed = seed+300
            h = min((.10, .20, .40, .80), key=lambda h: ex.energy(kde_sample(train, np.random.default_rng(kseed), DRAWS, h), val))
            kde = kde_sample(train, np.random.default_rng(kseed+1), DRAWS, h)
            resample = train[np.random.default_rng(seed+400).integers(len(train), size=DRAWS)]
            threshold = np.quantile(ex.nearest(val, train), .05)
            samples = {'Gaussian': (noise, 'fixed'), 'Mean-only': (mean_only, str(km)), 'LGT': (lgt, str(kl)),
                       'GMM': (gmm_draws, str(gmm.n_components)), 'KDE': (kde, f'{h:g}'),
                       'Resample': (resample, 'fixed'), 'Held-out': (ref, 'reference')}
            for model in MODELS:
                x, chosen = samples[model]
                rows.append(dict(dataset=name, seed=seed, model=model, selected=chosen, n_train=len(train),
                                 energy=ex.energy(x, test), close=float(np.mean(ex.nearest(x, train) < threshold))))
            if seed == SEEDS[0]:
                examples[name] = {'Test': test_raw, **{k: v*sd+mu for k, (v, _) in samples.items()}}
            print(f'  seed {seed}: train {len(train)}; mean-only/LGT steps {km}/{kl}; GMM {gmm.n_components}; KDE {h:g}', flush=True)
    return rows, examples


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
CREDIT = ('Data: R datasets faithful (Azzalini and Bowman 1990) and quakes (Harvard PRIM-H), Rdatasets copies.\n'
          'Code: Medium-Blog/lgt-foundations/real_data.py. Figure: Diogo Ribeiro.')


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


PRINT_XTICKS = {'Old Faithful': [2, 4], 'Fiji quakes': [170, 185]}


def figures(rows: list[dict[str, str | int | float]], examples: dict[str, dict[str, Array]]) -> None:
    (HERE/'figures').mkdir(exist_ok=True)
    shown = ('Test', 'Gaussian', 'Mean-only', 'LGT', 'GMM', 'KDE')

    def scatter(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, len(shown), figsize=(11.5 if medium else 4.6, 4.6 if medium else 2.3),
                                 layout='constrained')
        for r, name in enumerate(DATASETS):
            labels = DATASETS[name][2]
            test = examples[name]['Test']
            lo, hi = test.min(axis=0), test.max(axis=0)
            pad = .15*(hi-lo)
            for c, model in enumerate(shown):
                ax = axes[r, c]
                pts = examples[name][model]
                ax.scatter(pts[:, 0], pts[:, 1], s=3 if medium else 1, alpha=.45, linewidths=0,
                           color=HIGHLIGHT.get(model, INK if model == 'Test' else MUTED))
                ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0]); ax.set_ylim(lo[1]-pad[1], hi[1]+pad[1])
                ax.grid(color=GRID, linewidth=.5)
                if r == 0:
                    ax.set_title(model if model != 'Test' else 'Test rows', loc='left', fontsize=9.5 if medium else 6.5)
                if c == 0:
                    ax.set_ylabel(f'{name}\n{labels[1]}')
                else:
                    ax.tick_params(labelleft=False)
                ax.set_xlabel(labels[0] if medium else '')
                if not medium:
                    # Two ticks per print panel: three longitudes do not fit in 0.7 inches at 7 pt
                    ax.set_xticks(PRINT_XTICKS[name])
        return fig
    two_media('real-scatter', scatter, 'Two real two-dimensional targets and five generators, first split',
              'Old Faithful: 54 test rows; Fiji quakes: 200 test rows. Each generator shows 600 released draws.')

    def energies(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(11 if medium else 4.6, 3.6 if medium else 1.9), layout='constrained')
        for ax, name in zip(axes, DATASETS):
            for i, model in enumerate(MODELS):
                v = [float(r['energy']) for r in rows if r['dataset'] == name and r['model'] == model]
                color = HIGHLIGHT.get(model, MUTED)
                ax.scatter([i]*len(v), v, s=16 if medium else 5, color=color, alpha=.8, linewidths=0)
                ax.hlines(np.mean(v), i-.28, i+.28, color=HIGHLIGHT.get(model, INK), linewidth=2.2 if medium else 1.2)
            ax.set_xticks(range(len(MODELS)), MODELS, rotation=35, ha='right')
            ax.set_title(f'{name}: energy distance to the test rows', loc='left', fontsize=10 if medium else 6.5)
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-energy', energies, 'Energy distance to held-out test rows across five random splits, lower is better',
              'Dots: splits. Bars: their mean. Blue: LGT; orange: its means-only ablation. Held-out: rows no generator saw.')


def write(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in r.items()})


def compare(rows: list[dict[str, str | int | float]], name: str, a: str, b: str) -> str:
    x = {r['seed']: float(r['energy']) for r in rows if r['dataset'] == name and r['model'] == a}
    y = {r['seed']: float(r['energy']) for r in rows if r['dataset'] == name and r['model'] == b}
    d = [x[s]-y[s] for s in SEEDS]
    return f'{sum(v < -1e-12 for v in d)}/{sum(abs(v) <= 1e-12 for v in d)}/{sum(v > 1e-12 for v in d)}'


def main() -> None:
    rows, examples = run()
    write(HERE/'real-results.tsv', rows)
    for name in DATASETS:
        print(f'\n{name}: means over five splits (energy, close share)')
        for model in MODELS:
            v = [r for r in rows if r['dataset'] == name and r['model'] == model]
            print(f'  {model:10s} energy {np.mean([float(r["energy"]) for r in v]):.4f}  '
                  f'close {np.mean([float(r["close"]) for r in v]):.3f}  selected {",".join(str(r["selected"]) for r in v)}')
        for other in ('Mean-only', 'Gaussian', 'GMM', 'KDE'):
            print(f'  LGT vs {other}, energy: lower/tied/higher in {compare(rows, name, "LGT", other)} splits')
    figures(rows, examples)


if __name__ == '__main__':
    main()
