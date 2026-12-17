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
LABELS = ['Gauss', 'GMM', 'Mean', 'LGT', 'GP', 'GMM-solve', 'Galerkin', 'LGT-solve', 'Oracle-POD', 'Oracle']
HIGHLIGHT = {'LGT-POD': '#257de0', 'LGT-Galerkin': '#257de0', 'LGT-solve': '#257de0', 'Mean-only-POD': '#f47230'}
TITLES = {'joint_energy': 'joint energy', 'field_energy': 'field energy', 'qoi_w1': 'QoI Wasserstein',
          'relative_l2': 'relative L2 error', 'residual': 'relative residual', 'flux_balance': 'flux balance'}
SHORT = {'Gaussian material': 'Gaussian', 'Mixture material': 'Mixture'}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], examples: dict, out: Path, *, models: tuple[str, ...], processes: tuple[str, ...],
                  grid: np.ndarray, solve: Callable[[np.ndarray], np.ndarray]) -> None:
    with plt.rc_context(STYLE):
        for fields, name in ((('joint_energy', 'field_energy', 'qoi_w1'), 'distribution-fidelity'),
                             (('relative_l2', 'residual', 'flux_balance'), 'physics-consistency')):
            physics = name == 'physics-consistency'
            fig, axes = plt.subplots(2, 3, figsize=(4.6, 3.6), sharex=True, layout='constrained')
            for i, p in enumerate(processes):
                for ax, k in zip(axes[i], fields):
                    for j, model in enumerate(models):
                        a = np.array([float(r[k]) for r in rows if r['process'] == p and r['model'] == model])
                        if physics:
                            a = np.maximum(a, 1e-14)
                        ax.scatter(np.full(len(a), j), a, s=5, color=HIGHLIGHT.get(model, MUTED), alpha=.75, linewidths=0)
                        ax.hlines(a.mean(), j-.3, j+.3, color=INK, linewidth=1.1)
                    if physics:
                        ax.set_yscale('log')
                    if i == 0:
                        ax.set_title(TITLES[k], loc='left')
                    if k == fields[0]:
                        ax.set_ylabel(f'{SHORT[p]} material')
                    ax.grid(axis='y', color=GRID, linewidth=.5)
                    ax.set_axisbelow(True)
            for ax in axes[-1]:
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=75, ha='right')
            save(fig, out, name)

        fig, axes = plt.subplots(2, 3, figsize=(4.6, 2.9), sharex=True, layout='constrained')
        for i, p in enumerate(processes):
            e = examples[p]
            for j, (ax, model) in enumerate(zip(axes[i], ('GMM-POD', 'LGT-POD', 'LGT-Galerkin'))):
                theta, u = e[model]
                exact = solve(theta[:1])
                ax.plot(grid, exact[0], color=INK, linewidth=1.5, label='Paired full solve')
                ax.plot(grid, u[0], color='#257de0', linestyle='--', linewidth=1, label='Generated solution')
                if i == 0:
                    ax.set_title(model, loc='left')
                if j == 0:
                    ax.set_ylabel(f'{SHORT[p]} material\n$u(x)$')
                if i == 1:
                    ax.set_xlabel('$x$')
                ax.grid(color=GRID, linewidth=.5)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=2)
        save(fig, out, 'paired-solutions')
