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
COLOUR = {'Lifted BW': '#257de0', 'Nystrom MMD': '#f47230', 'Full MMD': '#555555', 'Energy': '#8c8c8c',
          'Gaussian GLR': '#3a3a3a', 'CUSUM': '#a8a8a8'}
MARKER = {'Lifted BW': 'o', 'Nystrom MMD': 's', 'Full MMD': '^', 'Energy': 'v', 'Gaussian GLR': 'D', 'CUSUM': 'P'}
LABEL = {'Nystrom MMD': 'Nyström MMD'}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict[str, str | int | float]], out: Path, *, methods: tuple[str, ...],
                  alternatives: tuple[str, ...], rhos: tuple[float, ...], alpha: float, max_delay: float) -> None:
    """False alarms under the null, then detection and restricted delay under each alternative."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.2), sharey=True, layout='constrained')
        for ax, rho in zip(axes, rhos):
            data = [r for r in rows if float(r['rho']) == rho and r['scenario'] == 'null']
            for k, (name, r) in enumerate(zip(methods, data)):
                y, lo, hi = float(r['rate']), float(r['lo']), float(r['hi'])
                ax.errorbar(k, y, yerr=[[y-lo], [hi-y]], fmt=MARKER[name], color=COLOUR[name], markersize=3.5,
                            capsize=2, elinewidth=.8, capthick=.8)
            ax.axhline(alpha, color=INK, linestyle='--', linewidth=.7)
            ax.set_xticks(range(len(methods)), [LABEL.get(m, m) for m in methods], rotation=40, ha='right')
            ax.set_title(f'Null AR coefficient {rho:g}', loc='left')
            ax.set_ylim(0, .13)
            ax.grid(axis='y', color=GRID, linewidth=.5)
            ax.set_axisbelow(True)
        axes[0].set_ylabel('Any alarm by the horizon')
        save(fig, out, 'false-alarms')

        for metric, name, label, top in (('rate', 'detection-power', 'Detection, no early alarm', 1.04),
                                          ('restricted', 'restricted-delay', 'Restricted delay (steps)', max_delay)):
            fig, axes = plt.subplots(len(rhos), 1, figsize=(4.6, 3.5), sharex=True, layout='constrained')
            for ax, rho in zip(axes, rhos):
                for i, method in enumerate(methods):
                    values = [float(next(r[metric] for r in rows if float(r['rho']) == rho and r['scenario'] == s
                                         and r['method'] == method)) for s in alternatives]
                    ax.plot(np.arange(len(alternatives))+(i-(len(methods)-1)/2)*.11, values, marker=MARKER[method],
                            color=COLOUR[method], linestyle='none', markersize=3.5, label=LABEL.get(method, method))
                ax.set_title(f'Null AR coefficient {rho:g}', loc='left')
                ax.set_ylabel(label)
                ax.set_ylim(0, top)
                ax.grid(axis='y', color=GRID, linewidth=.5)
                ax.set_axisbelow(True)
            axes[-1].set_xticks(range(len(alternatives)), alternatives)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='outside upper center', ncol=len(methods), handletextpad=.2, columnspacing=.9)
            save(fig, out, name)
