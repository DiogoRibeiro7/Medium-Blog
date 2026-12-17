"""Print versions of the two Phase B frontier figures, drawn from the frozen evidence table.

benchmark/aggregate.py draws the Medium PNGs evidence/figures/<metric>-frontier.png from
evidence/summary.csv. This script draws the same cells from the same table for the book:
4.6 inches wide, 7 pt type, no figure title (the caption carries it), families told apart
by marker and line style, and the two predefined settings by hollow (small) and filled
(large) markers. Every plotted cell completed all five seeds, so the Medium labels
"s 5/5" and "l 5/5" are not repeated. The PDFs go to figures/print/, outside the
hash-locked evidence/ tree, which this script only reads.

Usage: python lgt-comparative-assessment/print_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE/'benchmark'/'design.json').read_text())
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#b5b5b5',
         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False, 'lines.linewidth': 1}
FAMILY = {'Gaussian': ('#a8a8a8', ':', 'o'), 'Bootstrap': ('#7a7a7a', '--', 's'), 'GMM': (INK, '-.', '^'),
          'KDE': ('#4a4a4a', (0, (1, 1)), 'v'), 'Mean-only': ('#f47230', '--', 'D'), 'LGT': ('#257de0', '-', 'o'),
          'VAE': ('#9b9b9b', (0, (5, 1, 1, 1)), 'P')}
LABEL = {'energy': 'Full-space energy', 'structured_energy': 'Structured energy'}


def draw(summary: list[dict[str, str]], metric: str, out: Path) -> None:
    tiers = list(DESIGN['tiers'])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(DESIGN['laws']), figsize=(4.6, 2.3), layout='constrained')
        for ax, law in zip(axes, DESIGN['laws']):
            for family in DESIGN['families']:
                if family == 'Oracle':
                    continue
                rows = [r for r in summary if r['law'] == law and r['n'] == '512' and r['d'] == '8'
                        and r['family'] == family and int(r['completed']) > 0]
                if not rows:
                    continue
                if any(int(r['completed']) != int(r['planned']) for r in rows):
                    raise ValueError(f'{law} {family}: incomplete cell, the print figure would hide it')
                rows.sort(key=lambda r: tiers.index(r['tier']))
                colour, line, marker = FAMILY[family]
                x = [float(r['fit_wall_s_complete']) for r in rows]
                y = [float(r[metric]) for r in rows]
                ax.plot(x, y, color=colour, linestyle=line, linewidth=.9, label=family)
                for xi, yi, r in zip(x, y, rows):
                    ax.plot(xi, yi, marker=marker, markersize=3.2, color=colour, linestyle='none',
                            markerfacecolor=colour if r['tier'] == 'large' else 'white', markeredgewidth=.8)
            ax.set_xscale('log')
            ax.set_title(law, loc='left')
            ax.set_xlabel('Fit and search seconds')
            ax.grid(color=GRID, linewidth=.5)
        axes[0].set_ylabel(LABEL[metric])
        handles = [Line2D([], [], color=c, linestyle=l, marker=m, markersize=3.2, linewidth=.9)
                   for c, l, m in (FAMILY[f] for f in DESIGN['families'] if f != 'Oracle')]
        labels = [f for f in DESIGN['families'] if f != 'Oracle']
        handles += [Line2D([], [], color=MUTED, marker='o', linestyle='none', markersize=3.2, markerfacecolor='white'),
                    Line2D([], [], color=MUTED, marker='o', linestyle='none', markersize=3.2)]
        labels += ['small setting', 'large setting']
        fig.legend(handles, labels, loc='outside upper center', ncol=5, handlelength=2.2, columnspacing=1)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out/f'{metric}-frontier.pdf', bbox_inches='tight', metadata={'CreationDate': None})
        plt.close(fig)


def main() -> None:
    with (HERE/'evidence'/'summary.csv').open(encoding='utf-8') as f:
        summary = list(csv.DictReader(f))
    for metric in DESIGN['primary_metrics']:
        draw(summary, metric, HERE/'figures'/'print')


if __name__ == '__main__':
    main()
