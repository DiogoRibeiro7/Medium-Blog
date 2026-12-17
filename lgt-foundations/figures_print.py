"""Print versions of the four original figures of Part 1.

For the book: 4.6 inches wide (the text width), 7 pt type, no figure title or credit (the
caption carries them), and line styles that survive greyscale. The two diagrams are redrawn
for print by diagrams() (called from figures_geometry.py), and the two data figures by
transport() and energies() (called from experiment.py) from the same draws and scores as
the Medium PNGs. The Medium figures in figures/ are not changed here.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent/'figures'/'print'
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1,
         'mathtext.fontset': 'dejavusans'}
COLOUR = {'Gaussian': MUTED, 'Mean-only': '#f47230', 'LGT': '#257de0'}


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight', pad_inches=.04, metadata={'CreationDate': None})
    plt.close(fig)


def diagrams() -> None:
    """Forward matching and the fitting loop."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 2.75), layout='constrained')
        x = np.linspace(-2.1, 2.5, 400)
        ax.plot(x, -.22*x*x, color=INK, linewidth=1.4)
        ax.plot([-1.9, 2.25], [0, 0], ':', color=MUTED, linewidth=1)
        ax.scatter([0], [0], color=INK, s=10, zorder=4)
        ax.annotate('', xy=(1.75, 1.50), xytext=(0, 0), arrowprops={'arrowstyle': '->', 'lw': 1.6, 'color': '#257de0'})
        ax.annotate('', xy=(1.75, 0), xytext=(0, 0), arrowprops={'arrowstyle': '->', 'lw': 1.6, 'color': INK})
        ax.annotate('', xy=(1.75, 1.50), xytext=(1.75, 0),
                    arrowprops={'arrowstyle': '->', 'lw': 1.2, 'color': '#f47230', 'linestyle': '--'})
        ax.text(-.12, -.24, r'$\varphi(x)$', ha='right')
        ax.text(.6, 1.12, 'Prescribed feature velocity', color='#1c63b5', ha='center', rotation=31)
        ax.text(1.05, .1, 'Realised tangent\ncomponent', ha='center', fontsize=6.5)
        ax.text(1.86, .67, 'Lost normal\ncomponent', color='#b5520f', ha='left')
        ax.text(-1.0, -1.08, 'Embedded manifold', color=INK, ha='center')
        ax.text(-1.85, .09, 'Tangent space', color=MUTED)
        ax.text(-2.05, -1.6, r'$\eta$ = squared length of the tangent component / squared length of the feature velocity',
                fontsize=6.5)
        ax.set(xlim=(-2.2, 3.1), ylim=(-1.78, 1.9), aspect='equal')
        ax.axis('off')
        save(fig, 'forward-matching')

        fig, ax = plt.subplots(figsize=(4.6, 1.75), layout='constrained')
        items = [(.8, 2.4, '1. Lift', 'Kernel means and\ncovariances'), (3.4, 2.4, '2. Transport', 'Closed-form\nBures map'),
                 (6.0, 2.4, '3. Pull back', 'Project onto the\ntangent space'), (8.6, 2.4, '4. Move', 'Update particle\npositions')]
        for x0, y0, head, desc in items:
            ax.add_patch(FancyBboxPatch((x0-1.05, y0-.72), 2.1, 1.44, boxstyle='round,pad=.06', facecolor='#f2f2f2',
                                        edgecolor=MUTED, linewidth=.7))
            ax.text(x0, y0+.3, head, ha='center', weight='bold')
            ax.text(x0, y0-.22, desc, ha='center', va='center', fontsize=6.5)
        for left, right in zip(items, items[1:]):
            ax.annotate('', xy=(right[0]-1.12, 2.4), xytext=(left[0]+1.12, 2.4),
                        arrowprops={'arrowstyle': '->', 'lw': .9, 'color': INK})
        ax.plot([8.6, 8.6, .8], [1.6, 1.1, 1.1], color=INK, linewidth=.9)
        ax.annotate('', xy=(.8, 1.6), xytext=(.8, 1.1), arrowprops={'arrowstyle': '->', 'lw': .9, 'color': INK,
                                                                     'shrinkA': 0, 'shrinkB': 0})
        ax.text(4.7, .62, 'Recompute the Gaussian lift after each step. Stop using held-out data.', ha='center')
        ax.set(xlim=(-.4, 9.8), ylim=(.35, 3.3))
        ax.axis('off')
        save(fig, 'lgt-workflow')


def transport(test: np.ndarray, gaussian: np.ndarray, mean_only: np.ndarray, lgt: np.ndarray) -> None:
    """Held-out target and the three generated samples of the first seed, on identical axes."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.3), sharex=True, sharey=True, layout='constrained')
        panels = (('Held-out target', test, INK), ('Gaussian source', gaussian, MUTED),
                  ('Mean-only flow', mean_only, '#f47230'), ('Lifted Gaussian transport', lgt, '#257de0'))
        for ax, (title, points, colour) in zip(axes.ravel(), panels):
            ax.scatter(points[:, 0], points[:, 1], s=1.6, color=colour, alpha=.55, linewidths=0, rasterized=True)
            ax.set(xlim=(-5, 5), ylim=(-5, 5), aspect='equal')
            ax.set_title(title, loc='left')
            ax.grid(color=GRID, linewidth=.5)
        for ax in axes[-1]:
            ax.set_xlabel('$x_1$')
        for ax in axes[:, 0]:
            ax.set_ylabel('$x_2$')
        save(fig, 'synthetic-transport')


def energies(records: dict[str, list[tuple[float, float]]]) -> None:
    """Held-out energy of each method in the three seeds."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.2, 2.1), layout='constrained')
        for i, (name, values) in enumerate(records.items()):
            scores = np.asarray(values)[:, 0]
            ax.scatter(np.full(len(scores), i), scores, s=12, color=COLOUR.get(name, MUTED), alpha=.8, linewidths=0)
            ax.hlines(scores.mean(), i-.25, i+.25, color=INK, linewidth=1.2)
        ax.set_xticks(range(len(records)), list(records))
        ax.set_xlim(-.6, len(records)-.4)
        ax.set_ylabel('Held-out energy V-statistic')
        ax.grid(axis='y', color=GRID, linewidth=.5)
        ax.set_axisbelow(True)
        save(fig, 'energy-by-seed')
