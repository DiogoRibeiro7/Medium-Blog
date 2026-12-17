"""Print versions of the three original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them). Generators are told apart by position or by panel, so the colours
are not needed in greyscale. The Medium figures in figures/ are not changed here.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1}
LABELS = ['Gauss', 'Copula', 'GMM', 'KDE', 'Mean', 'LGT', 'VAE', 'Copy', 'Oracle']
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
TITLES = {'energy': 'energy', 'corr_rmse': 'correlation RMSE', 'tstr_rmse': 'train-synthetic RMSE'}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def dots(ax: plt.Axes, rows: list[dict], process: str, metric: str, models: tuple[str, ...]) -> None:
    for k, model in enumerate(models):
        a = np.array([float(r[metric]) for r in rows if r['process'] == process and r['model'] == model])
        ax.scatter(np.full(len(a), k), a, s=5, color=HIGHLIGHT.get(model, MUTED), alpha=.75, linewidths=0)
        ax.hlines(a.mean(), k-.3, k+.3, color=INK, linewidth=1.1)
    ax.grid(axis='y', color=GRID, linewidth=.5)
    ax.set_axisbelow(True)


def print_figures(rows: list[dict], plots: dict[str, dict[str, np.ndarray]], out: Path, *, models: tuple[str, ...]) -> None:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(4.6, 3.5), sharex=True, layout='constrained')
        for i, process in enumerate(('Gaussian', 'Nonlinear')):
            for ax, metric in zip(axes[i], ('energy', 'corr_rmse', 'tstr_rmse')):
                dots(ax, rows, process, metric, models)
                if metric == 'tstr_rmse':
                    ref = np.mean([float(r['trtr_rmse']) for r in rows if r['process'] == process and r['model'] == 'Gaussian'])
                    ax.axhline(ref, color=INK, linestyle='--', linewidth=.6)
                if i == 0:
                    ax.set_title(TITLES[metric], loc='left')
                if metric == 'energy':
                    ax.set_ylabel(process)
        for ax in axes[-1]:
            ax.set_xticks(range(len(LABELS)), LABELS, rotation=55, ha='right')
        save(fig, out, 'fidelity-utility')

        fig, axes = plt.subplots(2, 5, figsize=(4.6, 2.2), sharex=True, sharey=True, layout='constrained')
        for ax, name in zip(axes.flat, ('Test', *models)):
            a = plots['Nonlinear'][name]
            colour = HIGHLIGHT.get(name, INK if name == 'Test' else MUTED)
            ax.scatter(a[:, 0], a[:, 1], s=1.2, color=colour, alpha=.5, linewidths=0, rasterized=True)
            ax.set_title('Held-out' if name == 'Test' else name, loc='left', fontsize=6.5)
            ax.grid(color=GRID, linewidth=.5)
        for ax in axes[-1]:
            ax.set_xlabel('Column 1')
        for ax in axes[:, 0]:
            ax.set_ylabel('Column 2')
        save(fig, out, 'nonlinear-joint')

        fig, axes = plt.subplots(1, 3, figsize=(4.6, 1.9), layout='constrained')
        for ax, metric, title in zip(axes, ('invalid', 'close', 'mia_auc'),
                                     ('Invalid structural constraints', 'Close to training rows', 'Distance attack AUC')):
            dots(ax, rows, 'Nonlinear', metric, models)
            if metric == 'mia_auc':
                ax.axhline(.5, color=INK, linestyle='--', linewidth=.6)
            if metric == 'close':
                ax.axhline(.05, color=INK, linestyle='--', linewidth=.6)
            ax.set_title(title, loc='left', fontsize=6.5)
            ax.set_xticks(range(len(LABELS)), LABELS, rotation=55, ha='right')
        save(fig, out, 'constraints-privacy')
