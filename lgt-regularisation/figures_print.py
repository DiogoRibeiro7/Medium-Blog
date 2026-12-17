"""Print versions of the four original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them), and markers and line styles that survive greyscale. The selection
grid becomes one row per cell and the four effect heatmaps are stacked, so that each panel
keeps a readable width. The Medium figures in figures/ are not changed.
"""
from __future__ import annotations

from itertools import product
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
RIDGE_COLOUR = ('#257de0', '#f47230')
RIDGE_MARKER = ('o', 's')
CONTRASTS = ('ridge', 'rank', 'width', 'ridge*rank', 'ridge*width', 'rank*width', 'ridge*rank*width')
CONTRAST_LABEL = ('ridge', 'rank', 'width', 'ridge×rank', 'ridge×width', 'rank×width', 'ridge×rank×width')
SELECTION_LABELS = ['Gauss', 'KDE', 'Copy', 'Oracle', 'Mean E', 'Mean T', 'LGT E', 'LGT T']


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], selected: list[dict], effects: list[dict], out: Path, *, dims: tuple[int, ...],
                  sizes: tuple[int, ...], ridges: tuple[float, ...], budgets: tuple[int, ...],
                  processes: tuple[str, ...], families: tuple[str, ...], controls: tuple[str, ...]) -> None:
    with plt.rc_context(STYLE):
        # Training and matched held-out energy along the attempted steps.
        fig, axes = plt.subplots(len(dims), len(sizes), figsize=(4.6, 3.5), sharex=True, layout='constrained')
        for (i, d), (j, n) in product(enumerate(dims), enumerate(sizes)):
            ax = axes[i, j]
            a = [r for r in rows if r['process'] == 'Mixture' and r['dimension'] == d and r['n_train'] == n
                 and r['family'] == 'LGT']
            for c, ridge in enumerate(ridges):
                for metric, line, kind in (('train_energy', '--', 'training'), ('matched_test_energy', '-', 'held-out')):
                    y = [np.mean([float(r[metric]) for r in a if r['ridge'] == ridge and r['attempts'] == k]) for k in budgets]
                    ax.plot(budgets, y, line, marker=RIDGE_MARKER[c], markersize=3, color=RIDGE_COLOUR[c],
                            label=f'ridge {ridge:g}, {kind}')
            ax.set_title(f'Mixture: $d$ = {d}, $n$ = {n}', loc='left')
            ax.set_xticks(budgets)
            ax.grid(color=GRID, linewidth=.5)
            if j == 0:
                ax.set_ylabel('Matched-size energy')
            if i == len(dims)-1:
                ax.set_xlabel('Attempted steps')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=2, handlelength=2.4, columnspacing=1.2)
        save(fig, out, 'generalisation-paths')

        # Held-out energy against the distance attack, terminal grid points.
        fig, axes = plt.subplots(len(dims), len(sizes), figsize=(4.6, 3.4), layout='constrained')
        for (i, d), (j, n) in product(enumerate(dims), enumerate(sizes)):
            ax = axes[i, j]
            a = [r for r in rows if r['process'] == 'Mixture' and r['dimension'] == d and r['n_train'] == n
                 and r['family'] == 'LGT' and r['attempts'] == 16]
            for c, ridge in enumerate(ridges):
                b = [r for r in a if r['ridge'] == ridge]
                ax.scatter([float(r['test_energy']) for r in b], [float(r['mia_auc']) for r in b], s=7, alpha=.7,
                           marker=RIDGE_MARKER[c], color=RIDGE_COLOUR[c], linewidths=0, label=f'ridge {ridge:g}')
            ax.axhline(.5, color=INK, linestyle='--', linewidth=.6)
            ax.set_title(f'$d$ = {d}, $n$ = {n}', loc='left')
            ax.grid(color=GRID, linewidth=.5)
            if j == 0:
                ax.set_ylabel('Distance attack AUC')
            if i == len(dims)-1:
                ax.set_xlabel('Held-out energy')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=len(ridges))
        save(fig, out, 'fidelity-disclosure')

        # Fixed controls and validation-selected policies, one row per cell.
        cells = list(product(dims, sizes))
        fig, axes = plt.subplots(len(cells), len(processes), figsize=(4.6, 5.0), sharex=True, layout='constrained')
        for (i, (d, n)), (j, p) in product(enumerate(cells), enumerate(processes)):
            ax = axes[i, j]
            groups = [(f, 'fixed') for f in controls]+[(f, pol) for f in families for pol in ('early', 'terminal')]
            for k, (fam, pol) in enumerate(groups):
                a = ([r for r in rows if r['process'] == p and r['dimension'] == d and r['n_train'] == n and r['family'] == fam]
                     if pol == 'fixed' else
                     [r for r in selected if r['process'] == p and r['dimension'] == d and r['n_train'] == n
                      and r['requested_family'] == fam and r['policy'] == pol])
                v = [float(r['test_energy']) for r in a]
                colour = '#257de0' if fam == 'LGT' else '#f47230' if fam == 'Mean-only' else MUTED
                ax.scatter(np.full(len(v), k), v, s=5, color=colour, alpha=.7, linewidths=0)
                ax.hlines(np.mean(v), k-.3, k+.3, color=INK, linewidth=1.1)
            ax.set_title(f'{p}: $d$ = {d}, $n$ = {n}', loc='left')
            ax.grid(axis='y', color=GRID, linewidth=.5)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel('Held-out energy')
        for ax in axes[-1]:
            ax.set_xticks(range(len(SELECTION_LABELS)), SELECTION_LABELS, rotation=60, ha='right')
        save(fig, out, 'validation-selection')

        # Within-seed factorial contrasts at sixteen attempted steps, one heatmap per metric and process.
        panels = [(metric, p) for metric in ('test_energy', 'mia_auc') for p in processes]
        fig, axes = plt.subplots(len(panels), 1, figsize=(4.6, 5.6), layout='constrained')
        for ax, (metric, p) in zip(axes, panels):
            a = np.array([[np.mean([float(r[metric]) for r in effects if r['process'] == p and r['dimension'] == d
                                    and r['n_train'] == n and r['attempts'] == 16 and r['contrast'] == c])
                           for c in CONTRASTS] for d, n in cells])
            limit = max(float(np.max(abs(a))), 1e-12)
            im = ax.imshow(a, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
            ax.set_title(f'{p}: {"test-energy" if metric == "test_energy" else "attack AUC"} contrast', loc='left')
            ax.set_yticks(range(len(cells)), [f'$d$ = {d}, $n$ = {n}' for d, n in cells])
            ax.set_xticks(range(len(CONTRASTS)), CONTRAST_LABEL if ax is axes[-1] else [''] * len(CONTRASTS))
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for yi in range(len(cells)):
                for xi in range(len(CONTRASTS)):
                    ax.text(xi, yi, f'{a[yi, xi]:+.3f}', ha='center', va='center', fontsize=6,
                            color='white' if abs(a[yi, xi]) > .65*limit else INK)
            fig.colorbar(im, ax=ax, shrink=.9, aspect=8, pad=.01).ax.tick_params(labelsize=5.5)
        axes[-1].tick_params(axis='x', rotation=30)
        save(fig, out, 'factorial-effects')
