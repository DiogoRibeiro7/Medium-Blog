"""Print versions of the three original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them), and markers and line styles that survive greyscale. The Medium
figures in figures/ are drawn by experiment.figures() and are not changed here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1}
SHORT = {'Gaussian': 'Gauss', 'VAR-residual': 'VAR', 'Block bootstrap': 'Block', 'LGT-level': 'LGT-L',
         'LGT-temporal': 'LGT-T', 'Oracle': 'Oracle'}
HIGHLIGHT = {'LGT-temporal': '#257de0', 'LGT-level': '#f47230'}
LINE = {'Test': (INK, '-', None, 1.6), 'VAR-residual': ('#7a7a7a', '--', 's', .9),
        'Block bootstrap': ('#a8a8a8', ':', '^', .9), 'LGT-level': ('#f47230', '-', 'o', .9),
        'LGT-temporal': ('#257de0', '-.', 'D', .9)}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], plots: dict[str, dict[str, np.ndarray]], out: Path, *, models: tuple[str, ...],
                  lags: tuple[int, ...], cross_lags: tuple[int, ...], steps: int,
                  temporal_summary: Callable[[np.ndarray], dict[str, np.ndarray]]) -> None:
    processes = ('VAR', 'Switching')
    with plt.rc_context(STYLE):
        names = ('Test', 'VAR-residual', 'LGT-level', 'LGT-temporal')
        fig, axes = plt.subplots(2, 4, figsize=(4.6, 2.7), sharex=True, sharey=True, layout='constrained')
        for i, process in enumerate(processes):
            for j, name in enumerate(names):
                ax = axes[i, j]
                path = plots[process][name][0]
                ax.plot(path[:, 0], color=INK, linewidth=.8, label='Channel 1')
                ax.plot(path[:, 1], color=MUTED, linewidth=.8, linestyle='--', label='Channel 2')
                if i == 0:
                    ax.set_title('Held-out' if name == 'Test' else name, loc='left')
                ax.set_ylim(-4, 4)
                ax.grid(color=GRID, linewidth=.5)
                if j == 0:
                    ax.set_ylabel(f'{process}\nstandardised value')
                if i == 1:
                    ax.set_xlabel('Time step')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=2)
        save(fig, out, 'example-paths')

        fig, axes = plt.subplots(2, 3, figsize=(4.6, 3.3), sharex=True, layout='constrained')
        for i, process in enumerate(processes):
            for j, metric in enumerate(('energy', 'acf', 'spectrum')):
                ax = axes[i, j]
                for k, model in enumerate(models):
                    v = np.array([float(r[metric]) for r in rows if r['process'] == process and r['model'] == model])
                    colour = HIGHLIGHT.get(model, MUTED)
                    ax.scatter(np.full(len(v), k), v, s=6, color=colour, alpha=.75, linewidths=0)
                    ax.hlines(v.mean(), k-.3, k+.3, color=INK, linewidth=1.1)
                ax.set_title(f'{process}: {metric}', loc='left')
                ax.grid(axis='y', color=GRID, linewidth=.5)
                ax.set_axisbelow(True)
                if j == 0:
                    ax.set_ylabel('Discrepancy')
        for ax in axes[-1]:
            ax.set_xticks(range(len(models)), [SHORT[m] for m in models], rotation=45, ha='right')
        save(fig, out, 'benchmark')

        fig, axes = plt.subplots(2, 3, figsize=(4.6, 3.4), layout='constrained')
        for i, process in enumerate(processes):
            for name in ('Test', 'VAR-residual', 'Block bootstrap', 'LGT-level', 'LGT-temporal'):
                s = temporal_summary(plots[process][name])
                colour, line, marker, width = LINE[name]
                kw = dict(color=colour, linestyle=line, linewidth=width, label='Held-out' if name == 'Test' else name)
                axes[i, 0].plot(lags, s['acf'][:, 0], marker=marker, markersize=2.5, **kw)
                axes[i, 1].plot(cross_lags, s['cross'], marker=marker, markersize=2.5, **kw)
                axes[i, 2].plot(np.arange(1, steps//2+1)/steps, s['coherence'], **kw)
            axes[i, 1].set_xticks((-4, -2, 0, 2, 4))
            for ax, title, xlabel in zip(axes[i], ('Channel 1 ACF', 'Cross-correlation', 'Coherence'),
                                         ('Lag', 'Lag of channel 2', 'Cycles per step')):
                ax.set_title(f'{process}: {title}', loc='left')
                ax.grid(color=GRID, linewidth=.5)
                if i == 1:
                    ax.set_xlabel(xlabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=5, handlelength=2.2, columnspacing=.9)
        save(fig, out, 'temporal-diagnostics')
