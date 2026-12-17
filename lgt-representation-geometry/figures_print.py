"""Print versions of the four original figures, drawn from the same results as the Medium PNGs.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them), and markers and line styles that survive greyscale. The Medium
figures in figures/ are drawn by experiment.figures() and are not changed here.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1}
LABELS = ('Annealed', 'Mean-only', 'Ratio', 'Guarded', 'Power')
POLICY_STYLE = (('#257de0', '-', 'o'), ('#f47230', '--', 's'), (INK, '-.', '^'), ('#7a7a7a', ':', 'v'),
                ('#a8a8a8', '-', 'D'))


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def title(p: str, d: int) -> str:
    return f'{p}, $d$ = {d}'


def print_figures(rows: list[dict], selected: list[dict], logs: list[dict], initial: list[dict], out: Path, *,
                  processes: tuple[str, ...], dims: tuple[int, ...], widths: tuple[float, ...],
                  adaptive: tuple[str, ...], controls: tuple[str, ...]) -> None:
    policies = ('Annealed LGT', 'Annealed mean-only', *adaptive)
    cells = list(product(processes, dims))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.6), sharex=True, layout='constrained')
        for ax, (p, d) in zip(axes.flat, cells):
            a = [r for r in initial if r['process'] == p and r['dimension'] == d]
            mean = lambda key: [np.mean([float(r[key]) for r in a if r['width'] == w]) for w in widths]
            ax.plot(widths, mean('ratio'), '-o', color='#257de0', markersize=2.5, label='Weighted ratio')
            ax.plot(widths, mean('disc_auc'), ':^', color=INK, markersize=2.5, label='Discrimination AUC')
            ax2 = ax.twinx()
            ax2.plot(widths, mean('desired'), '--s', color='#f47230', markersize=2.5, label='Desired power (right)')
            ax2.set_yscale('log')
            ax2.yaxis.set_minor_formatter(NullFormatter())
            ax2.spines['right'].set_visible(True)
            ax2.tick_params(labelsize=6)
            ax.set_xscale('log')
            ax.set_xticks(widths, [f'{w:g}' for w in widths])
            ax.minorticks_off()
            ax.set_ylim(0, 1.02)
            ax.set_title(title(p, d), loc='left')
            ax.grid(color=GRID, linewidth=.5)
            if ax in axes[:, 0]:
                ax.set_ylabel('Ratio or AUC')
            else:
                ax2.set_ylabel('Desired power')
            if ax in axes[-1]:
                ax.set_xlabel('Bandwidth / median distance')
            if ax is axes[0, 0]:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1+h2, l1+l2, loc='outside upper center', ncol=3)
        save(fig, out, 'alignment-scale')

        fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.4), sharex=True, sharey=True, layout='constrained')
        for ax, (p, d) in zip(axes.flat, cells):
            a = [r for r in logs if r['process'] == p and r['dimension'] == d]
            for (colour, line, marker), m, label in zip(POLICY_STYLE, policies, LABELS):
                y = [np.mean([float(r['width']) for r in a if r['method'] == m and r['attempt'] == i]) for i in range(1, 13)]
                ax.plot(range(1, 13), y, color=colour, linestyle=line, marker=marker, markersize=2.2, label=label)
            ax.set_title(title(p, d), loc='left')
            ax.set_ylim(0, 4.2)
            ax.grid(color=GRID, linewidth=.5)
            if ax in axes[:, 0]:
                ax.set_ylabel('Mean width multiplier')
            if ax in axes[-1]:
                ax.set_xlabel('Attempt')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=5, handlelength=2.2)
        save(fig, out, 'adaptive-widths')

        fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.5), layout='constrained')
        for ax, (p, d) in zip(axes.flat, cells):
            a = [r for r in rows if r['process'] == p and r['dimension'] == d and r['attempts'] == 12]
            for (colour, _, marker), m, label in zip(POLICY_STYLE, policies, LABELS):
                b = [r for r in a if r['method'] == m]
                ax.scatter([float(r['mean_ratio']) for r in b], [float(r['structured_energy']) for r in b], s=8,
                           marker=marker, color=colour, alpha=.85, linewidths=0, label=label)
            ax.set_title(title(p, d), loc='left')
            ax.grid(color=GRID, linewidth=.5)
            if ax in axes[:, 0]:
                ax.set_ylabel('Structured energy')
            if ax in axes[-1]:
                ax.set_xlabel('Mean lifting ratio')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=5)
        save(fig, out, 'alignment-fidelity')

        fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.6), sharex=True, layout='constrained')
        names = ['Gauss', 'GMM', 'KDE', 'Oracle', 'Fixed best', 'Anneal', 'Mean', 'Ratio', 'Guard', 'Power']
        for ax, (p, d) in zip(axes.flat, cells):
            a = [r for r in rows if r['process'] == p and r['dimension'] == d and r['method'] in controls]
            b = [r for r in selected if r['process'] == p and r['dimension'] == d]
            items = [(m, [r for r in a if r['method'] == m]) for m in controls] + \
                    [(m, [r for r in b if r['requested'] == m]) for m in ('Fixed best', *policies)]
            for j, (m, v) in enumerate(items):
                z = np.array([float(r['test_energy']) for r in v])
                colour = '#257de0' if m == 'Annealed LGT' else '#f47230' if m == 'Annealed mean-only' else MUTED
                ax.scatter(np.full(len(z), j), z, s=5, color=colour, alpha=.75, linewidths=0)
                ax.hlines(z.mean(), j-.3, j+.3, color=INK, linewidth=1.1)
            ax.set_title(title(p, d), loc='left')
            ax.grid(axis='y', color=GRID, linewidth=.5)
            ax.set_axisbelow(True)
            if ax in axes[:, 0]:
                ax.set_ylabel('Held-out energy')
        for ax in axes[-1]:
            ax.set_xticks(range(len(names)), names, rotation=50, ha='right')
        save(fig, out, 'validation-fidelity')
