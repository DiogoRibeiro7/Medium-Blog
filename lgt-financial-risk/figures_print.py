"""Print versions of the three original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them), and markers and line styles that survive greyscale. The Medium
figures in figures/ are drawn by experiment.figures() and are not changed here.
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
LABELS = ['Gauss', 'Hist', 'G-cop', 't-cop', 'Mean', 'LGT-E', 'LGT-T', 'Oracle']
HIGHLIGHT = {'LGT-energy': '#257de0', 'LGT-tail': '#0f4c8a', 'Mean-only': '#f47230'}
TITLES = {'energy': 'energy', 'var99_rel': 'VaR99 relative error', 'es99_rel': 'ES99 relative error',
          'exceed95': '95% VaR exceedances', 'exceed99': '99% VaR exceedances', 'joint95_error': 'joint exceedance error'}
CURVE = {'Test': (INK, '-', 1.6), 'Gaussian': ('#a8a8a8', ':', 1), 'Historical': ('#7a7a7a', '--', 1),
         'Student copula': ('#4a4a4a', (0, (5, 1, 1, 1)), 1), 'LGT-energy': ('#257de0', '-', 1),
         'LGT-tail': ('#0f4c8a', '-.', 1), 'Oracle': ('#f47230', (0, (1, 1)), 1.1)}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], examples: dict[str, dict[str, np.ndarray]], out: Path, *,
                  models: tuple[str, ...]) -> None:
    processes = ('Student', 'Stress mixture')
    with plt.rc_context(STYLE):
        for fields, name in ((('energy', 'var99_rel', 'es99_rel'), 'fidelity-tail-risk'),
                             (('exceed95', 'exceed99', 'joint95_error'), 'tail-calibration')):
            fig, axes = plt.subplots(2, 3, figsize=(4.6, 3.5), sharex=True, layout='constrained')
            for i, p in enumerate(processes):
                for ax, k in zip(axes[i], fields):
                    for j, model in enumerate(models):
                        a = np.array([float(r[k]) for r in rows if r['process'] == p and r['model'] == model])
                        ax.scatter(np.full(len(a), j), a, s=5, color=HIGHLIGHT.get(model, MUTED), alpha=.75, linewidths=0)
                        ax.hlines(a.mean(), j-.3, j+.3, color=INK, linewidth=1.1)
                    if k.endswith('_rel'):
                        ax.axhline(0, color=INK, linestyle='--', linewidth=.6)
                    if k.startswith('exceed'):
                        ax.axhline(1-int(k[-2:])/100, color=INK, linestyle='--', linewidth=.6)
                    if i == 0:
                        ax.set_title(TITLES[k], loc='left', fontsize=6.5)
                    if k == fields[0]:
                        ax.set_ylabel(p)
                    ax.grid(axis='y', color=GRID, linewidth=.5)
                    ax.set_axisbelow(True)
            for ax in axes[-1]:
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=50, ha='right')
            save(fig, out, name)

        fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.5), sharey=True, layout='constrained')
        for ax, p in zip(axes, processes):
            for model, (colour, line, width) in CURVE.items():
                x = np.sort(examples[p][model])
                prob = np.arange(len(x), 0, -1)/len(x)
                mask = (x > 0) & (prob >= .001) & (prob <= .20)
                ax.semilogy(x[mask], prob[mask], color=colour, linestyle=line, linewidth=width,
                            label='Held-out' if model == 'Test' else model)
            ax.set_title(p, loc='left')
            ax.set_xlabel('Portfolio loss (arbitrary units)')
            ax.grid(color=GRID, linewidth=.5)
        axes[0].set_ylabel('Empirical survival probability')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=4, handlelength=2.4, columnspacing=1)
        save(fig, out, 'loss-survival')
