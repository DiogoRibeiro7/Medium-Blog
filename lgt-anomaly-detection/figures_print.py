"""Print versions of the three original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them). Detectors are told apart by position, so the colours are not needed
in greyscale. The 2 x 4 Medium grids become 4 x 2 here, one row per alternative, so that each
panel keeps a readable width. The Medium figures in figures/ are not changed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1}
HIGHLIGHT = {'Lifted BW': '#257de0', 'Nystrom MMD': '#f47230'}
LABELS = ['Lifted BW', 'Nyström MMD', 'Gaussian', 'MD max', 'MD mean', 'IF max', 'IF mean', 'LOF max', 'LOF mean',
          'SVM max', 'SVM mean']


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def dots(ax: plt.Axes, rows: list[dict[str, str | int | float]], metric: str, methods: tuple[str, ...],
         process: str, scenario: str) -> None:
    for k, m in enumerate(methods):
        a = np.array([float(r[metric]) for r in rows if r['process'] == process and r['scenario'] == scenario
                      and r['method'] == m])
        colour = HIGHLIGHT.get(m, MUTED)
        ax.scatter(np.full(len(a), k), a, s=5, color=colour, alpha=.7, linewidths=0)
        ax.hlines(a.mean(), k-.3, k+.3, color=colour if m in HIGHLIGHT else INK, linewidth=1.1)
    ax.axhline(.05, color=INK, linestyle='--', linewidth=.6)
    ax.grid(axis='y', color=GRID, linewidth=.5)
    ax.set_axisbelow(True)


def print_figures(rows: list[dict[str, str | int | float]], out: Path, *, methods: tuple[str, ...],
                  processes: tuple[str, ...], alternatives: tuple[str, ...]) -> None:
    """Calibrated recall and average precision by alternative, then false positives on normal blocks."""
    with plt.rc_context(STYLE):
        for metric, name, label in (('tpr', 'calibrated-recall', 'Recall'), ('ap05', 'precision-recall', 'Average precision')):
            fig, axes = plt.subplots(len(alternatives), len(processes), figsize=(4.6, 5.2), sharex=True, sharey=True,
                                     layout='constrained')
            for i, s in enumerate(alternatives):
                for j, p in enumerate(processes):
                    ax = axes[i, j]
                    dots(ax, rows, metric, methods, p, s)
                    ax.set_ylim(0, 1.04)
                    ax.set_title(f'{p}: {s}', loc='left')
                    if j == 0:
                        ax.set_ylabel(label)
            for ax in axes[-1]:
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha='right')
            save(fig, out, name)

        fig, axes = plt.subplots(1, len(processes), figsize=(4.6, 2.3), sharey=True, layout='constrained')
        for ax, p in zip(axes, processes):
            dots(ax, rows, 'fpr', methods, p, 'spike')
            ax.set_title(p, loc='left')
            ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha='right')
        axes[0].set_ylabel('Normal-block false-positive rate')
        save(fig, out, 'false-positives')
