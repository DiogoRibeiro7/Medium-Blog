"""Real-data validation of Part 3 on the SKAB pump runs, as frozen in REAL_DATA_DESIGN.md.

The six detectors, scan schedule and threshold rule are those of ``experiment.py``. The
simulated streams are replaced by 216-reading windows of the two SKAB vibration channels.
Run ``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` and the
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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist, pdist

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'skab-lgt-change-point.json'
CACHE = HERE/'.cache'/'skab'
CHANNELS = ('Accelerometer1RMS', 'Accelerometer2RMS')
LENGTH = ex.REF+ex.H
DESIGN_END, CAL_STEP = 2160, 24
FAMILIES = ('valve1', 'valve2', 'other')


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
    """One SKAB file: the two channels in file order, its recording day and its first change point."""
    name: str
    x: Array
    day: str
    change: int | None


def read(name: str, path: Path) -> Run:
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    x = np.array([[float(r[c]) for c in CHANNELS] for r in rows])
    change = None
    if 'changepoint' in rows[0]:
        flags = np.array([float(r['changepoint']) for r in rows])
        change = int(np.flatnonzero(flags > 0)[0])
    return Run(name, x, rows[0]['datetime'][:10], change)


def standardise(windows: Array) -> Array:
    """Each window, channel by channel, by the mean and SD of its own 96 reference readings."""
    ref = windows[:, :ex.REF]
    return (windows-ref.mean(axis=1, keepdims=True))/np.maximum(ref.std(axis=1, keepdims=True), 1e-8)


def windows(x: Array, starts: list[int]) -> Array:
    return standardise(np.stack([x[s:s+LENGTH] for s in starts]))


def design(free: Array) -> ex.Design:
    """Bandwidth and 20 Nystrom landmarks from ten anomaly-free windows, as Design.from_null does for simulated nulls."""
    rng = np.random.default_rng(np.random.SeedSequence(20261211))
    pool = ex.lag_pairs(windows(free, list(range(0, DESIGN_END, LENGTH)))).reshape(-1, 4)
    sigma = float(np.median(pdist(pool[rng.choice(len(pool), 512, replace=False)])))
    landmarks = pool[rng.choice(len(pool), ex.RANK, replace=False)]
    gram = ex.rbf(cdist(landmarks, landmarks, 'sqeuclidean'), sigma)
    return ex.Design(landmarks, sigma, ex.root(gram+1e-8*np.eye(ex.RANK), inverse=True))


def score(streams: Array, d: ex.Design) -> Array:
    return np.concatenate([ex.scores(streams[i:i+ex.BATCH], d) for i in range(0, len(streams), ex.BATCH)])


def summary(t: np.ndarray, kind: str, group: str, limits: Array) -> list[dict[str, str | int | float]]:
    rows = ex.summarise(t, 0., 'null' if kind == 'null' else 'change', limits)  # type: ignore[arg-type]
    for r in rows:
        del r['rho']
        r['scenario'] = kind
        r['group'] = group
    return rows


def run() -> tuple[list[dict[str, str | int | float]], dict[str, object]]:
    files = fetch()
    runs = {name: read(name, path) for name, path in files.items()}
    free = runs.pop('anomaly-free/anomaly-free').x
    d = design(free)
    cal_starts = list(range(DESIGN_END, len(free)-LENGTH+1, CAL_STEP))
    limits = ex.thresholds(score(windows(free, cal_starts), d))
    null_streams, null_days, change_streams, change_families, excluded = [], [], [], [], []
    for r in sorted(runs.values(), key=lambda r: r.name):
        assert r.change is not None
        for s in range(0, r.change-144-LENGTH+1, LENGTH):
            null_streams.append(r.x[s:s+LENGTH]); null_days.append(r.day)
        if r.change >= 144:
            change_streams.append(r.x[r.change-144:r.change+72]); change_families.append(r.name.split('/')[0])
        else:
            excluded.append(r.name)
    t_null = ex.alarms(score(standardise(np.stack(null_streams)), d), limits)
    t_change = ex.alarms(score(standardise(np.stack(change_streams)), d), limits)
    days, fams = np.array(null_days), np.array(change_families)
    rows = summary(t_null, 'null', 'all', limits)
    for day in sorted(set(null_days)):
        rows += summary(t_null[days == day], 'null', day, limits)
    rows += summary(t_change, 'change', 'all', limits)
    for fam in FAMILIES:
        rows += summary(t_change[fams == fam], 'change', fam, limits)
    info = dict(sigma=d.sigma, n_cal=len(cal_starts), n_null=len(null_streams), n_change=len(change_streams),
                excluded=excluded, t_null=t_null, t_change=t_change, days=days, families=fams,
                null_example=standardise(np.stack(null_streams[:1]))[0], change_example=standardise(np.stack(change_streams[:1]))[0])
    return rows, info


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'Lifted BW': '#257de0', 'Nystrom MMD': '#f47230'}
CREDIT = ('Data: Skoltech Anomaly Benchmark (SKAB) v0.9, Katser and Kozitsin (2020), vibration channels Accelerometer1RMS and 2RMS.\n'
          'Code: Medium-Blog/lgt-change-point/real_data.py. Figure: Diogo Ribeiro.')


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


def figures(rows: list[dict[str, str | int | float]], info: dict[str, object]) -> None:
    def rates(medium: bool) -> plt.Figure:
        groups = (('null', 'all', 'False alarm, held-out runs'), ('change', 'all', 'Detection after the change'),
                  ('change', 'all', 'Early alarm, before the change'))
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9) if medium else (4.6, 2.2), layout='constrained', sharey=True)
        for ax, (kind, group, label) in zip(axes, groups):
            data = [r for r in rows if r['scenario'] == kind and r['group'] == group]
            for j, r in enumerate(data):
                colour = HIGHLIGHT.get(str(r['method']), INK)
                if label.startswith('Early'):
                    k, n = int(r['early']), int(r['n'])
                else:
                    k, n = int(r['alarms']), int(r['eligible'])
                lo, hi = ex.wilson(k, n) if n else (np.nan, np.nan)
                p = k/n if n else np.nan
                ax.errorbar(j, p, yerr=[[p-lo], [hi-p]], fmt='o', color=colour, capsize=2, markersize=5 if medium else 3,
                            elinewidth=1 if medium else .6)
            if kind == 'null':
                ax.axhline(ex.ALPHA, color=INK, linestyle='--', linewidth=.9)
            # Print: upright names, which keep the figure within 4.6 inches
            ax.set_xticks(range(len(ex.METHODS)), ex.METHODS, rotation=40 if medium else 90, ha='right' if medium else 'center')
            ax.set_title(label, loc='left', fontsize=9.5 if medium else 6.5)
            ax.set_ylim(0, 1.02)
            ax.grid(axis='y', color=GRID, linewidth=.6)
        # The print caption names the interval: the long label does not fit 2.2 inches
        axes[0].set_ylabel('Proportion of streams (95% Wilson interval)' if medium else 'Proportion of streams')
        return fig
    two_media('real-rates', rates, 'SKAB pump runs: thresholds calibrated on the anomaly-free run',
              'Dashed line: the 5% false-alarm target. Detection is conditional on no early alarm.')

    def examples(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4) if medium else (4.6, 1.8), layout='constrained', sharey=True)
        for ax, key, label in zip(axes, ('null_example', 'change_example'), ('Held-out null window', 'Change window (change after reading 144)')):
            x = info[key]
            t = np.arange(LENGTH)
            ax.plot(t, x[:, 0], color=INK, linewidth=.8 if medium else .5, label=CHANNELS[0])
            ax.plot(t, x[:, 1], color='#257de0', linewidth=.8 if medium else .5, label=CHANNELS[1])
            ax.axvline(ex.REF, color=MUTED, linewidth=.8)
            if key == 'change_example':
                ax.axvline(ex.REF+ex.CP, color=INK, linestyle='--', linewidth=.9)
            ax.set_title(label, loc='left', fontsize=9.5 if medium else 6.5)
            ax.set_xlabel('Reading in window (reference ends at 96)')
            ax.grid(color=GRID, linewidth=.5)
        axes[0].set_ylabel('Standardised by reference')
        axes[0].legend(loc='upper left', fontsize=8 if medium else 5.5)
        return fig
    two_media('real-windows', examples, 'First held-out null window and first change window, standardised by their references',
              'Each window is scaled by the mean and SD of its own 96 reference readings, as every detector sees it.')


def write(rows: list[dict[str, str | int | float]]) -> None:
    with (HERE/'real-results.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['scenario', 'group', *[k for k in rows[0] if k not in ('scenario', 'group')]], delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    rows, info = run()
    write(rows)
    print(f'SKAB v0.9, channels {", ".join(CHANNELS)}; streams of {ex.REF} reference and {ex.H} monitoring readings')
    print(f'Design bandwidth {info["sigma"]:.4f}; {info["n_cal"]} overlapping calibration windows from the anomaly-free run')
    print(f'{info["n_null"]} held-out null windows; {info["n_change"]} change streams; excluded: {", ".join(info["excluded"])}')
    print('\nHeld-out false-alarm probability [95% Wilson], by recording day')
    for r in rows:
        if r['scenario'] == 'null':
            print(f"{r['group']:11s} {r['method']:12s} {r['alarms']:3d}/{r['eligible']:3d} = {r['rate']:.3f} "
                  f"[{r['lo']:.3f},{r['hi']:.3f}] threshold={r['threshold']:.5g}")
    print('\nChange streams: detection | no early alarm, early alarms, restricted delay, conditional median delay')
    for r in rows:
        if r['scenario'] == 'change':
            print(f"{r['group']:7s} {r['method']:12s} detected {r['alarms']:2d}/{r['eligible']:2d} = {r['rate']:.3f} "
                  f"[{r['lo']:.3f},{r['hi']:.3f}]  early {r['early']:2d}/{r['n']:2d}  delay {r['restricted']:5.1f}  "
                  f"median {r['conditional_median']:5.1f}")
    figures(rows, info)


if __name__ == '__main__':
    main()
