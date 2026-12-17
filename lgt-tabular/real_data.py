"""Real-data validation of Part 4 on the Wine Quality tables, as frozen in REAL_DATA_DESIGN.md.

The generators, selection rules and metrics are those of ``experiment.py``. Only the VAE is
rebuilt with input width 12, and the constraint and joint-tail columns are those of the wine
data. Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` and the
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
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from torch import nn

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'pmlb-wine-quality-lgt-tabular.json'
CACHE = HERE/'.cache'/'pmlb'
TABLES = ('Red', 'White')
FILES = {'Red': 'wine_quality_red', 'White': 'wine_quality_white'}
SIZES = {'Red': (400, 320, 320, 319), 'White': (600, 600, 600, 600)}
SEEDS = (11, 23, 37, 51, 79)
MODELS = ('Gaussian', 'Copula', 'GMM', 'KDE', 'Mean-only', 'LGT', 'VAE', 'Bootstrap', 'Reference')
METRICS = ('energy', 'marginal_w1', 'corr_rmse', 'joint_tail_error', 'invalid', 'tstr_rmse', 'close', 'exact', 'mia_auc')
# Not part of the design's metric list: which constraint the invalid rows break, reported to explain 'invalid'.
PARTS = ('invalid_nonpositive', 'invalid_free_total')
COLUMNS = ('fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide',
           'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol', 'target')
ALCOHOL, TARGET, CITRIC, FREE, TOTAL = 10, 11, 2, 5, 6


def fetch() -> dict[str, Path]:
    """Download each pinned file once and check its size and SHA-256 on every run."""
    contract = json.loads(CONTRACT.read_text(encoding='utf-8'))
    out = {}
    for spec in contract['files']:
        path = CACHE/Path(spec['path']).name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            CACHE.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec['url'], timeout=120) as response:
                path.write_bytes(response.read())
        body = path.read_bytes()
        if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
        out[path.name.split('.')[0]] = path
    return out


def load(path: Path) -> tuple[Array, int]:
    """Read a PMLB table in the column order of the design; drop exact duplicate rows."""
    lines = gzip.decompress(path.read_bytes()).decode('utf-8').splitlines()
    header, body = lines[0].split('\t'), [line.split('\t') for line in lines[1:] if line]
    if tuple(header) != COLUMNS:
        raise ValueError(f'Unexpected columns in {path.name}')
    seen: set[tuple[str, ...]] = set()
    keep = []
    for row in body:  # first occurrence of each exact row, in file order
        if tuple(row) not in seen:
            seen.add(tuple(row))
            keep.append([float(v) for v in row])
    return np.asarray(keep, dtype=np.float64), len(body)-len(keep)


def split(data: Array, table: str, seed: int) -> tuple[Array, Array, Array, Array]:
    """Training, validation, test and reference rows for one table and split seed."""
    sizes = SIZES[table]
    rng = np.random.default_rng(np.random.SeedSequence([20261211, seed, TABLES.index(table)]))
    perm = rng.permutation(len(data))
    cuts = np.cumsum((0, *sizes))
    if cuts[-1] > len(data):
        raise ValueError('Table too small for the design')
    return tuple(data[perm[a:b]] for a, b in zip(cuts[:-1], cuts[1:]))  # type: ignore[return-value]


class VAE(nn.Module):
    """The beta-VAE of experiment.py with input and output width d instead of 6."""
    def __init__(self, d: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 8))
        self.decoder = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2*d))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, lv = self.encoder(x).chunk(2, dim=-1)
        return mu, lv.clamp(-6, 3)

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, lv = self.decoder(z).chunk(2, dim=-1)
        return mu, lv.clamp(-6, 3)

    def loss(self, x: torch.Tensor, beta: float) -> torch.Tensor:
        m, l = self.encode(x)
        z = m+torch.exp(l/2)*torch.randn_like(m)
        mu, lv = self.decode(z)
        nll = .5*((x-mu).square()*torch.exp(-lv)+lv).sum(dim=1)
        kl = .5*(m.square()+l.exp()-1-l).sum(dim=1)
        return (nll+beta*kl).mean()

    @torch.no_grad()
    def generate(self, z: torch.Tensor, eps: torch.Tensor) -> Array:
        mu, lv = self.decode(z)
        return (mu+torch.exp(lv/2)*eps).cpu().numpy()


def fit_vae(train: Array, val: Array, seed: int) -> tuple[Array, str]:
    """fit_vae of experiment.py for d columns: beta .1 or 1, epoch 30, 60 or 120 by validation energy."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_t = torch.from_numpy(train)
    rng = np.random.default_rng(seed+400)
    z, eps = torch.from_numpy(rng.normal(size=(len(val), 4))), torch.from_numpy(rng.normal(size=val.shape))
    zf, ef = torch.from_numpy(rng.normal(size=(len(val), 4))), torch.from_numpy(rng.normal(size=val.shape))
    best = (float('inf'), '', np.empty_like(val))
    for beta in (.1, 1.):
        torch.manual_seed(seed)
        net = VAE(train.shape[1]).double()
        opt = torch.optim.Adam(net.parameters(), lr=.003)
        for epoch in range(1, 121):
            for ids in torch.randperm(len(train_t)).split(128):
                opt.zero_grad()
                loss = net.loss(train_t[ids], beta)
                loss.backward()
                opt.step()
            if epoch in (30, 60, 120):
                score = ex.energy(net.generate(z, eps), val)
                if score < best[0]:
                    best = (score, f'beta={beta};epoch={epoch}', net.generate(zf, ef))
    return best[2], best[1]


def violations(x: Array, mu: Array, sd: Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows with a measurement out of its physical range, with free SO2 above total SO2, and with quality outside 0 to 10."""
    raw = x*sd+mu
    others = [j for j in range(TARGET) if j != CITRIC]
    nonpositive = (raw[:, CITRIC] < 0) | np.any(raw[:, others] <= 0, axis=1)
    return nonpositive, raw[:, FREE] > raw[:, TOTAL], (raw[:, TARGET] < 0) | (raw[:, TARGET] > 10)


def invalid_rate(x: Array, mu: Array, sd: Array) -> float:
    """Rows that break a physical constraint in original units; no repair."""
    a, b, c = violations(x, mu, sd)
    return float(np.mean(a | b | c))


def evaluate(x: Array, train: Array, val: Array, test: Array, mu: Array, sd: Array) -> dict[str, float]:
    """The metrics of experiment.py with the wine columns for the joint tail and validity."""
    d = train.shape[1]
    off = np.triu_indices(d, 1)
    q = np.quantile(train[:, [ALCOHOL, TARGET]], .9, axis=0)

    def tail(a: Array) -> float:
        return float(np.mean((a[:, ALCOHOL] > q[0]) & (a[:, TARGET] > q[1])))
    nn_ = ex.nearest(x, train)
    return dict(
        energy=ex.energy(x, test),
        marginal_w1=float(np.mean([wasserstein_distance(x[:, j], test[:, j]) for j in range(d)])),
        corr_rmse=float(np.sqrt(np.mean((np.corrcoef(x, rowvar=False)[off]-np.corrcoef(test, rowvar=False)[off])**2))),
        joint_tail_error=abs(tail(x)-tail(test)), invalid=invalid_rate(x, mu, sd),
        tstr_rmse=ex.regression_rmse(x, test), close=float(np.mean(nn_ < np.quantile(ex.nearest(val, train), .05))),
        exact=float(np.mean(nn_ <= 1e-10)), mia_auc=ex.membership_auc(x, train, test),
        invalid_nonpositive=float(np.mean(violations(x, mu, sd)[0])), invalid_free_total=float(np.mean(violations(x, mu, sd)[1])))


def run() -> tuple[list[dict[str, str | int | float]], dict[str, dict[str, Array]], dict[str, int]]:
    paths = fetch()
    rows: list[dict[str, str | int | float]] = []
    plots: dict[str, dict[str, Array]] = {}
    duplicates: dict[str, int] = {}
    for t, table in enumerate(TABLES):
        data, duplicates[table] = load(paths[FILES[table]])
        for seed in SEEDS:
            base = 10_000_000*(t+1)+1000*seed
            train, val, test, ref = split(data, table, seed)
            mu, sd = train.mean(axis=0), train.std(axis=0)
            if np.any(sd <= 0):
                raise ValueError('Constant training column')
            train, val, test, ref = ((a-mu)/sd for a in (train, val, test, ref))
            m, s = ex.moments(train, 1e-5)
            rng = np.random.default_rng(base)
            fitted, probe = (rng.multivariate_normal(m, s, len(train)) for _ in range(2))
            noise = rng.multivariate_normal(m, s, len(test))
            generated: dict[str, tuple[Array, str]] = {
                'Gaussian': (noise, 'fixed'),
                'Copula': (ex.copula_sample(train, np.random.default_rng(base+1), len(test)), 'fixed'),
                'Bootstrap': (train[np.random.default_rng(base+2).integers(len(train), size=len(test))], 'fixed'),
                'Reference': (ref, 'held-out rows'),
                'GMM': ex.fit_gmm(train, val, base+3),
                'KDE': ex.fit_kde(train, val, base+4),
                'Mean-only': ex.fit_flow(train, val, fitted, probe, noise, base+5, True),
                'LGT': ex.fit_flow(train, val, fitted, probe, noise, base+5, False),
                'VAE': fit_vae(train, val, base+6),
            }
            trtr = ex.regression_rmse(train, test)
            for name in MODELS:
                sample, selected = generated[name]
                rows.append(dict(table=table, seed=seed, model=name, selected=selected, trtr_rmse=trtr,
                                 **evaluate(sample, train, val, test, mu, sd)))
            if seed == SEEDS[0]:
                plots[table] = {'Test': test*sd+mu, **{k: v*sd+mu for k, (v, _) in generated.items()}}
            print(f'{table} seed {seed}: GMM={generated["GMM"][1]} KDE={generated["KDE"][1]} '
                  f'mean/LGT={generated["Mean-only"][1]}/{generated["LGT"][1]} VAE={generated["VAE"][1]}', flush=True)
    return rows, plots, duplicates


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
CREDIT = ('Data: Wine Quality, Cortez et al. (2009), UCI, PMLB copy. Five repeated splits per table.\n'
          'Code: Medium-Blog/lgt-tabular/real_data.py. Figure: Diogo Ribeiro.')
SHORT = {'Gaussian': 'Gauss', 'Copula': 'Copula', 'GMM': 'GMM', 'KDE': 'KDE', 'Mean-only': 'Mean-only', 'LGT': 'LGT',
         'VAE': 'VAE', 'Bootstrap': 'Copy', 'Reference': 'Held-out'}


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
                # Outside the constrained-layout box, so they never overlap the panels.
                fig.text(.01, 1+.42/h, title, ha='left', va='bottom', fontsize=12, fontweight='bold', color=INK)
                fig.text(.01, 1+.12/h, subtitle, ha='left', va='bottom', fontsize=9, color=MUTED)
                fig.text(.01, -.08/h, CREDIT, ha='left', va='top', fontsize=7, color=MUTED)
                fig.savefig(HERE/'figures'/f'{name}.png', dpi=200, bbox_inches='tight')
            else:
                (HERE/'figures'/'print').mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE/'figures'/'print'/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
            plt.close(fig)


def strip(ax: plt.Axes, rows: list[dict[str, str | int | float]], table: str, metric: str, medium: bool) -> None:
    """Seeds as dots, five-seed mean as a bar; comparators in ink, the two flows highlighted."""
    for k, model in enumerate(MODELS):
        a = np.array([float(r[metric]) for r in rows if r['table'] == table and r['model'] == model])
        colour = HIGHLIGHT.get(model, MUTED)
        ax.scatter(np.full(len(a), k), a, s=14 if medium else 6, color=colour, alpha=.75, linewidths=0)
        ax.hlines(np.nanmean(a), k-.28, k+.28, color=colour if model in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
    ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=40, ha='right')
    ax.grid(axis='y', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)


def label_panel(ax: plt.Axes, row: int, first: bool, table: str, label: str, medium: bool) -> None:
    """Medium: "Red: Energy distance to test" over every panel. Print: the metric over the top row only,
    the table as the y label of the first column and model names under the bottom row only, so that
    no title runs into its neighbour at 4.6 inches."""
    if medium:
        ax.set_title(f'{table}: {label}', loc='left', fontsize=9.5)
        return
    if row == 0:
        ax.set_title(label, loc='left', fontsize=6.5)
        ax.tick_params(labelbottom=False)
    if first:
        ax.set_ylabel(f'{table} wines')


def figures(rows: list[dict[str, str | int | float]], plots: dict[str, dict[str, Array]]) -> None:
    def fidelity(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.6) if medium else (4.6, 3.9), layout='constrained')
        for i, table in enumerate(TABLES):
            for ax, metric, label in zip(axes[i], ('energy', 'corr_rmse', 'tstr_rmse'),
                                         ('Energy distance to test', 'Correlation RMSE', 'Train-synthetic, test-real RMSE')
                                         if medium else ('Energy distance to test', 'Correlation RMSE', 'Regression RMSE')):
                strip(ax, rows, table, metric, medium)
                if metric == 'tstr_rmse':
                    ref = np.mean([float(r['trtr_rmse']) for r in rows if r['table'] == table and r['model'] == 'Gaussian'])
                    ax.axhline(ref, color=INK, linestyle='--', linewidth=.9)
                    if medium:
                        ax.annotate('real training rows', (-.4, ref), ha='left', va='bottom', fontsize=7, color=INK)
                label_panel(ax, i, metric == 'energy', table, label, medium)
        return fig
    two_media('real-fidelity-utility', fidelity, 'Wine Quality: fidelity and downstream use, lower is better',
              'Dots: five repeated splits. Bars: their mean. Blue: LGT; orange: its means-only ablation.')

    def validity(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.6) if medium else (4.6, 3.9), layout='constrained')
        for i, table in enumerate(TABLES):
            for ax, metric, label, ref in zip(axes[i], ('invalid', 'close', 'mia_auc'),
                                              ('Rows breaking a constraint', 'Close to a training row', 'Distance attack AUC')
                                              if medium else ('Invalid rows', 'Close to a training row', 'Distance attack AUC'),
                                              (None, .05, .5)):
                strip(ax, rows, table, metric, medium)
                if ref is not None:
                    ax.axhline(ref, color=INK, linestyle='--', linewidth=.9)
                label_panel(ax, i, metric == 'invalid', table, label, medium)
        return fig
    two_media('real-validity-privacy', validity, 'Wine Quality: validity and closeness to training rows',
              'Dashed lines: the rate of an independent sample (close copies 5%, attack AUC 0.5).')

    def joint(medium: bool) -> plt.Figure:
        names = ('Test', 'Gaussian', 'Copula', 'GMM', 'KDE', 'Mean-only', 'LGT', 'VAE')
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.6) if medium else (4.6, 2.7), layout='constrained', sharex=True, sharey=True)
        for ax, name in zip(axes.flat, names):
            a = plots['White'][name]
            ax.scatter(a[:, TOTAL], a[:, FREE], s=5 if medium else 1.5, alpha=.45, linewidths=0,
                       color=HIGHLIGHT.get(name, INK if name == 'Test' else MUTED))
            lim = np.array([0, 300])
            ax.plot(lim, lim, color=INK, linewidth=.8, linestyle='--')
            ax.axhline(0, color=INK, linewidth=.6)
            ax.set(xlim=(-40, 300), ylim=(-40, 130))
            ax.set_title(SHORT.get(name, name), loc='left', fontsize=9.5 if medium else 6.5)
            ax.grid(color=GRID, linewidth=.5)
        for ax in axes[1]:
            ax.set_xlabel('Total SO2 (mg/l)')
        for ax in axes[:, 0]:
            ax.set_ylabel('Free SO2 (mg/l)')
        return fig
    two_media('real-sulphur-constraint', joint, 'White wine, first split: free against total sulphur dioxide',
              'Free SO2 is part of total SO2, so real rows lie below the dashed line and above zero.')


def write(rows: list[dict[str, str | int | float]]) -> None:
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    rows, plots, duplicates = run()
    write(rows)
    print('\nWine Quality (PMLB copy): exact duplicate rows removed before splitting: '
          + ', '.join(f'{t} {n}' for t, n in duplicates.items()))
    for table in TABLES:
        print(f'\n{table}: train/validation/test/reference = {"/".join(map(str, SIZES[table]))}; '
              f'mean held-out metrics over five splits')
        print(f'{"model":10s} '+' '.join(f'{m:>11s}' for m in METRICS))
        for model in MODELS:
            vals = [r for r in rows if r['table'] == table and r['model'] == model]
            print(f'{model:10s} '+' '.join(f'{np.mean([float(r[m]) for r in vals]):11.4f}' for m in METRICS))
            if model in ('GMM', 'KDE', 'Mean-only', 'LGT', 'VAE'):
                print('  selected: '+', '.join(str(r['selected']) for r in vals))
        print(f'TRTR RMSE: {np.mean([float(r["trtr_rmse"]) for r in rows if r["table"] == table and r["model"] == "Gaussian"]):.4f}')
        print('Invalid rows by constraint (share of released rows): measurement at or below zero / free SO2 above total SO2')
        for model in MODELS:
            vals = [r for r in rows if r['table'] == table and r['model'] == model]
            print(f'  {model:10s} '+' / '.join(f'{np.mean([float(r[m]) for r in vals]):.4f}' for m in PARTS))
        for comparator in ('Mean-only', 'GMM', 'KDE', 'Copula', 'VAE'):
            for metric in ('energy', 'invalid', 'tstr_rmse'):
                lgt = {r['seed']: float(r[metric]) for r in rows if r['table'] == table and r['model'] == 'LGT'}
                other = {r['seed']: float(r[metric]) for r in rows if r['table'] == table and r['model'] == comparator}
                w = sum(lgt[s] < other[s]-1e-12 for s in SEEDS)
                t = sum(abs(lgt[s]-other[s]) <= 1e-12 for s in SEEDS)
                print(f'  LGT vs {comparator:9s} {metric:9s}: lower/tied/higher in {w}/{t}/{5-w-t} splits')
    figures(rows, plots)


if __name__ == '__main__':
    main()
