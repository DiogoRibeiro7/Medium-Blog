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
LABELS = ['Uncond', 'VAR', 'GMM', 'Resample', 'Local G', 'Mean', 'LGT', 'Oracle']
HIGHLIGHT = {'Conditional LGT': '#257de0', 'Mean-only': '#f47230'}
TITLES = {'energy': 'energy score', 'crps': 'CRPS', 'variogram': 'variogram score', 'coverage80': '80% coverage',
          'width80': '80% interval width'}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def print_figures(rows: list[dict], examples: dict[str, dict[str, np.ndarray]], out: Path, *,
                  models: tuple[str, ...], draws: int, horizon: int, channels: int) -> None:
    processes = ('VAR', 'Nonlinear')
    with plt.rc_context(STYLE):
        for fields, name, height in ((('energy', 'crps', 'variogram'), 'proper-scores', 3.4),
                                     (('coverage80', 'width80'), 'calibration-sharpness', 3.3)):
            fig, axes = plt.subplots(2, len(fields), figsize=(4.6 if len(fields) == 3 else 3.4, height), sharex=True,
                                     layout='constrained')
            for i, p in enumerate(processes):
                for ax, metric in zip(axes[i], fields):
                    for j, model in enumerate(models):
                        a = np.array([float(r[metric]) for r in rows if r['process'] == p and r['model'] == model])
                        ax.scatter(np.full(len(a), j), a, s=5, color=HIGHLIGHT.get(model, MUTED), alpha=.75, linewidths=0)
                        ax.hlines(a.mean(), j-.3, j+.3, color=INK, linewidth=1.1)
                    if metric == 'coverage80':
                        ax.axhline(.8, color=INK, linestyle='--', linewidth=.6)
                    ax.set_title(f'{p}: {TITLES[metric]}', loc='left')
                    ax.grid(axis='y', color=GRID, linewidth=.5)
                    ax.set_axisbelow(True)
            for ax in axes[-1]:
                ax.set_xticks(range(len(LABELS)), LABELS, rotation=50, ha='right')
            save(fig, out, name)

        fig, axes = plt.subplots(2, 4, figsize=(4.6, 2.9), sharex=True, sharey='row', layout='constrained')
        for i, p in enumerate(processes):
            e = examples[p]
            for j, (ax, model) in enumerate(zip(axes[i], ('VAR-residual', 'Conditional GMM', 'Conditional LGT', 'Oracle'))):
                s = e[model].reshape(draws, horizon, channels)[:, :, 0]
                q = np.quantile(s, [.1, .5, .9], axis=0)
                t = np.arange(1, horizon+1)
                ax.fill_between(t, q[0], q[2], color='#9cc3ef', alpha=.6, linewidth=0, label='80% marginal interval')
                ax.plot(t, q[1], color='#257de0', linewidth=1, label='Median')
                ax.plot(np.arange(horizon+1), np.r_[e['context'][0], e['truth'].reshape(horizon, channels)[:, 0]], 'o--',
                        color=INK, markersize=2.2, linewidth=.8, label='Observed')
                ax.set_title(model.replace('Conditional ', 'Cond. ') if i == 0 else '', loc='left', fontsize=6.5)
                ax.grid(color=GRID, linewidth=.5)
                if j == 0:
                    ax.set_ylabel(f'{p}\nchannel 1')
                if i == 1:
                    ax.set_xlabel('Horizon')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=3)
        save(fig, out, 'forecast-example')
