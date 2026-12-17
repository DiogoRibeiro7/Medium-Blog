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
LABELS = ['Gauss', 'GMM', 'KDE', 'Mean', 'LGT', 'Resamp', 'Oracle']
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
TITLES = {'energy': 'energy', 'interval_error': 'interval error', 'mode_error': 'mode error',
          'predictive_energy': 'predictive energy', 'predictive_event_error': 'predictive event error',
          'mass_error': 'mass error'}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], examples: dict[str, dict[str, np.ndarray]], out: Path, *,
                  models: tuple[str, ...], cases: tuple[str, ...]) -> None:
    with plt.rc_context(STYLE):
        for fields, name in ((('energy', 'interval_error', 'mode_error'), 'posterior-fidelity'),
                             (('predictive_energy', 'predictive_event_error', 'mass_error'), 'predictive-credible')):
            fig, axes = plt.subplots(len(cases), 3, figsize=(4.6, 4.6), sharex=True, layout='constrained')
            for i, case in enumerate(cases):
                for ax, k in zip(axes[i], fields):
                    for j, model in enumerate(models):
                        a = np.array([float(r[k]) for r in rows if r['case'] == case and r['model'] == model])
                        ax.scatter(np.full(len(a), j), a, s=5, color=HIGHLIGHT.get(model, MUTED), alpha=.75, linewidths=0)
                        ax.hlines(a.mean(), j-.3, j+.3, color=INK, linewidth=1.1)
                    if i == 0:
                        ax.set_title(TITLES[k], loc='left')
                    if k == fields[0]:
                        ax.set_ylabel(case)
                    ax.grid(axis='y', color=GRID, linewidth=.5)
                    ax.set_axisbelow(True)
            for ax in axes[-1]:
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=50, ha='right')
            save(fig, out, name)

        names = ('Test', 'Gaussian', 'GMM', 'Mean-only', 'LGT')
        fig, axes = plt.subplots(2, 5, figsize=(4.6, 2.3), sharex=True, sharey=True, layout='constrained')
        for i, case in enumerate(cases[1:]):
            for j, (ax, model) in enumerate(zip(axes[i], names)):
                a = examples[case][model][:600]
                colour = HIGHLIGHT.get(model, INK if model == 'Test' else MUTED)
                ax.scatter(a[:, 0], a[:, 1], s=1.2, color=colour, alpha=.45, linewidths=0, rasterized=True)
                if i == 0:
                    ax.set_title('Held-out' if model == 'Test' else model, loc='left', fontsize=6.5)
                if j == 0:
                    ax.set_ylabel(f'{case}\n$\\theta_2$')
                if i == 1:
                    ax.set_xlabel('$\\theta_1$')
                ax.grid(color=GRID, linewidth=.5)
        save(fig, out, 'posterior-geometry')
