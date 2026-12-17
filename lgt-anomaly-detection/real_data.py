"""Real-data validation of Part 9 on the SKAB pump runs, as frozen in REAL_DATA_DESIGN.md.

The eleven detectors, the threshold rule and the operating metrics are those of ``experiment.py``.
The simulated blocks are replaced by 16-reading blocks of flow (context) and the two vibration
channels (responses), cross-fitted over runs. Run ``python real_data.py > real-output.txt``; it
writes ``real-results.tsv`` and the real-data figures, for Medium in ``figures/`` and for print in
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
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'skab-lgt-anomaly-detection.json'
CACHE = HERE/'.cache'/'skab'
CHANNELS = ('Volume Flow RateRMS', 'Accelerometer1RMS', 'Accelerometer2RMS')
WARMUP, PSEUDO = 400, 8
SEEDS = (11, 23, 37, 51, 79)
FAMILIES = ('valve1', 'valve2', 'other')
FOLDS = 3


def fetch() -> dict[str, Path]:
    """Download each pinned SKAB file once and check its size and SHA-256 on every run."""
    out = {}
    for spec in json.loads(CONTRACT.read_text(encoding='utf-8'))['files']:
        path = CACHE/spec['path']
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec['url'], timeout=120) as response:
                path.write_bytes(response.read())
        body = path.read_bytes()
        if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
        out[spec['path'][:-4]] = path
    return out


@dataclass(frozen=True)
class Run:
    """Normal and anomalous blocks of one run (or anomaly-free pseudo-run), after its own standardisation."""
    name: str
    family: str
    normal: Array
    anomalous: Array


def read(path: Path) -> tuple[Array, Array]:
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    x = np.array([[float(r[c]) for c in CHANNELS] for r in rows])
    label = np.array([float(r.get('anomaly', 0.)) for r in rows])
    return x, label


def blocks(name: str, family: str, x: Array, label: Array) -> Run:
    """Standardise on the first 400 readings, then cut non-overlapping 16-reading blocks from reading 400."""
    ref = x[:WARMUP]
    z = (x-ref.mean(axis=0))/np.maximum(ref.std(axis=0), 1e-8)
    n = (len(z)-WARMUP)//ex.LENGTH
    starts = WARMUP+ex.LENGTH*np.arange(n)
    b = np.stack([z[s:s+ex.LENGTH] for s in starts])
    lab = np.stack([label[s:s+ex.LENGTH] for s in starts])
    return Run(name, family, b[lab.max(axis=1) == 0], b[lab.min(axis=1) == 1])


def load() -> tuple[list[Run], list[str]]:
    runs, excluded = [], []
    for name, path in sorted(fetch().items()):
        x, label = read(path)
        if name.startswith('anomaly-free'):
            size = len(x)//PSEUDO
            for k in range(PSEUDO):
                part = slice(k*size, (k+1)*size)
                runs.append(blocks(f'anomaly-free/{k}', 'free', x[part], label[part]))
        elif label[:WARMUP].any():
            excluded.append(name)
        else:
            runs.append(blocks(name, name.split('/')[0], x, label))
    return runs, excluded


def run() -> tuple[list[ex.Row], dict[str, object]]:
    runs, excluded = load()
    rows: list[ex.Row] = []
    calibration_sizes, fit_sizes = [], []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(runs))
        fold_of = {runs[i].name: k % FOLDS for k, i in enumerate(order)}
        normal_scores: list[Array] = []
        alt_scores: dict[str, list[Array]] = {f: [] for f in FAMILIES}
        per_fold: dict[str, list[dict[str, float | int]]] = {f: [] for f in FAMILIES}
        limits_by_fold = []
        for f in range(FOLDS):
            def pool(fold: int, kind: str) -> Array:
                parts = [getattr(r, kind) for r in runs if fold_of[r.name] == fold and len(getattr(r, kind))]
                return np.concatenate(parts) if parts else np.empty((0, ex.LENGTH, 3))
            fit, cal = pool((f+1) % FOLDS, 'normal'), pool((f+2) % FOLDS, 'normal')
            fit_sizes.append(len(fit)); calibration_sizes.append(len(cal))
            model = ex.Detector.fit(fit, seed)
            limits = ex.threshold(model.scores(cal))
            limits_by_fold.append(limits)
            normal = model.scores(pool(f, 'normal'))
            normal_scores.append(normal > limits)
            for fam in FAMILIES:
                parts = [r.anomalous for r in runs if fold_of[r.name] == f and r.family == fam and len(r.anomalous)]
                if not parts:
                    continue
                alt = model.scores(np.concatenate(parts))
                alt_scores[fam].append(alt > limits)
                per_fold[fam].append({m: ex.operating_metrics(normal[:, j], alt[:, j], float(limits[j])) for j, m in enumerate(ex.METHODS)})  # type: ignore[misc]
        normal_alarm = np.concatenate(normal_scores)
        for fam in FAMILIES:
            alt_alarm = np.concatenate(alt_scores[fam])
            for j, m in enumerate(ex.METHODS):
                fp, tp = int(normal_alarm[:, j].sum()), int(alt_alarm[:, j].sum())
                n0, n1 = len(normal_alarm), len(alt_alarm)
                fpr, tpr = fp/n0, tp/n1
                lo, hi = ex.wilson(tp, n1)
                flo, fhi = ex.wilson(fp, n0)
                alarm = ex.PREVALENCE*tpr+(1-ex.PREVALENCE)*fpr
                folds = [d[m] for d in per_fold[fam]]  # type: ignore[index]
                rows.append(dict(seed=seed, family=fam, method=m, n_normal=n0, n_anomalous=n1, fp=fp, tp=tp,
                                 fpr=fpr, fpr_lo=flo, fpr_hi=fhi, tpr=tpr, tpr_lo=lo, tpr_hi=hi,
                                 roc_auc=float(np.mean([float(v['roc_auc']) for v in folds])),
                                 ap05=float(np.mean([float(v['ap05']) for v in folds])),
                                 precision05=float(ex.PREVALENCE*tpr/alarm) if alarm else float('nan'),
                                 cost05=float((1-ex.PREVALENCE)*fpr+10*ex.PREVALENCE*(1-tpr)), folds=len(folds)))
        print(f'seed {seed}: fit blocks {fit_sizes[-3:]}, calibration blocks {calibration_sizes[-3:]}', flush=True)
    info = dict(excluded=excluded, runs=len(runs), normal=sum(len(r.normal) for r in runs),
                anomalous={f: sum(len(r.anomalous) for r in runs if r.family == f) for f in FAMILIES})
    return rows, info


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'Lifted BW': '#257de0', 'Nystrom MMD': '#f47230'}
LABELS = ['Lifted BW', 'Nystrom MMD', 'Gauss contrast', 'MD max', 'MD mean', 'IF max', 'IF mean', 'LOF max', 'LOF mean', 'SVM max', 'SVM mean']
CREDIT = ('Data: Skoltech Anomaly Benchmark (SKAB) v0.9, Katser and Kozitsin (2020); flow and two vibration channels, 16-reading blocks.\n'
          'Code: Medium-Blog/lgt-anomaly-detection/real_data.py. Figure: Diogo Ribeiro.')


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


def figures(rows: list[ex.Row]) -> None:
    def panel(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6) if medium else (4.6, 3.9), layout='constrained', sharey='row')
        for i, (metric, label) in enumerate((('tpr', 'Recall at the calibrated threshold'), ('ap05', 'Average precision, 5% prevalence'))):
            for ax, fam in zip(axes[i], FAMILIES):
                for k, m in enumerate(ex.METHODS):
                    a = np.array([float(r[metric]) for r in rows if r['family'] == fam and r['method'] == m])
                    colour = HIGHLIGHT.get(m, MUTED)
                    ax.scatter(np.full(len(a), k), a, s=14 if medium else 6, color=colour, alpha=.75, linewidths=0)
                    ax.hlines(a.mean(), k-.28, k+.28, color=colour if m in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
                ax.axhline(.05, color=INK, linestyle='--', linewidth=.8)
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha='right')
                if medium:
                    ax.set_title(f'{fam}: {label}', loc='left', fontsize=9.5)
                else:
                    # Print: the fault family over the top row, the metric as the first column's y label and
                    # the detectors under the bottom row only, so that no title runs into its neighbour
                    if i == 0:
                        ax.set_title(fam, loc='left', fontsize=6.5)
                        ax.tick_params(labelbottom=False)
                    if fam == FAMILIES[0]:
                        ax.set_ylabel('Recall' if metric == 'tpr' else 'Average precision')
                ax.set_ylim(0, 1.03)
                ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-recall-precision', panel, 'SKAB pump faults: 16-reading blocks, thresholds at a 5% block false-positive rate',
              'Dots: five reshuffles of the three-fold cross-fit. Bars: their mean. Dashed line: 0.05, a detector that cannot tell blocks apart.')

    def fpr(medium: bool) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8, 3.6) if medium else (4.6, 2.1), layout='constrained')
        for k, m in enumerate(ex.METHODS):
            a = np.array([float(r['fpr']) for r in rows if r['family'] == 'valve1' and r['method'] == m])
            colour = HIGHLIGHT.get(m, MUTED)
            ax.scatter(np.full(len(a), k), a, s=16 if medium else 7, color=colour, alpha=.75, linewidths=0)
            ax.hlines(a.mean(), k-.28, k+.28, color=colour if m in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
        ax.axhline(ex.ALPHA, color=INK, linestyle='--', linewidth=.9)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=50, ha='right')
        ax.set_ylabel('Held-out normal-block alarm rate')
        ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-false-positives', fpr, 'SKAB: false-positive rate on held-out normal blocks',
              'Thresholds come from normal blocks of other runs. Dashed line: the 5% target.')


def write(rows: list[ex.Row]) -> None:
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.9g}' if isinstance(v, float) else v for k, v in r.items()})


def main() -> None:
    rows, info = run()
    write(rows)
    print(f'\nSKAB v0.9; context {CHANNELS[0]}, responses {", ".join(CHANNELS[1:])}; blocks of {ex.LENGTH} from reading {WARMUP}')
    print(f'{info["runs"]} runs (incl. {PSEUDO} anomaly-free pseudo-runs); excluded: {", ".join(info["excluded"])}; '
          f'{info["normal"]} normal blocks; anomalous blocks {info["anomalous"]}')
    print('\nMeans over five reshuffles: FPR, then recall / AP at 5% prevalence / ROC AUC per fault family')
    print(f'{"method":23s} {"FPR":>6s} '+' '.join(f'{f:>20s}' for f in FAMILIES))
    for m in ex.METHODS:
        a = [r for r in rows if r['method'] == m]
        fp = np.mean([float(r['fpr']) for r in a if r['family'] == 'valve1'])
        cells = [tuple(np.mean([float(r[k]) for r in a if r['family'] == f]) for k in ('tpr', 'ap05', 'roc_auc')) for f in FAMILIES]
        print(f'{m:23s} {fp:6.3f} '+' '.join(f'{t:.3f}/{ap:.3f}/{auc:.3f}'.rjust(20) for t, ap, auc in cells))
    for fam in FAMILIES:
        for metric in ('tpr', 'ap05'):
            bw = {r['seed']: float(r[metric]) for r in rows if r['family'] == fam and r['method'] == 'Lifted BW'}
            mmd = {r['seed']: float(r[metric]) for r in rows if r['family'] == fam and r['method'] == 'Nystrom MMD'}
            w = sum(bw[s] > mmd[s]+1e-12 for s in SEEDS)
            t = sum(abs(bw[s]-mmd[s]) <= 1e-12 for s in SEEDS)
            print(f'  {fam}: Lifted BW vs Nystrom MMD on {metric}: higher/tied/lower in {w}/{t}/{5-w-t} reshuffles')
    figures(rows)


if __name__ == '__main__':
    main()
