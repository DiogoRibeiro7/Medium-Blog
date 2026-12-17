"""Print versions of the five Part 12 figures the articles use, drawn from the frozen evidence tables.

benchmark/aggregate.py draws the Medium PNGs evidence/figures/<metric>-frontier.png from
evidence/summary.csv. This script draws the same cells from the same table for the book:
4.6 inches wide, 7 pt type, no figure title (the caption carries it), families told apart
by marker and line style, and the two predefined settings by hollow (small) and filled
(large) markers. Every plotted cell completed all five seeds, so the Medium labels
"s 5/5" and "l 5/5" are not repeated.

The aggregators of neural-extension/, neural-extension/revision-c1/ and real-data/ wrote
13-inch figures to their evidence/figures/print/ folders, the Medium layout saved as PDF, which a
book page would shrink to a third. This script redraws the three the article shows from the same
evidence tables: structured energy by family with the clipped diffusion sampler, the resource
frontier of Phase C and structured energy by family on the three real tables. Families sit on
the vertical axis, so their names are set horizontally.

The PDFs go to figures/print/, outside the hash-locked evidence trees, which this script only reads.

Usage: python lgt-comparative-assessment/print_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.ticker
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


NEURAL = HERE/'neural-extension'
REAL = HERE/'real-data'
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
OTHER = '#4d4d4d'


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def by_family(rows: list[dict[str, str]], group: str, groups: list[str], families: list[str],
              names: dict[str, str], out: Path) -> None:
    """Structured test energy by family, large setting: one panel per group and dimension.

    Rows of a panel are families, top to bottom. Triangles are the five seeds with 128 training
    rows and circles those with 512, the vertical bar is their mean, and the shaded band spans the
    two held-out (oracle) means of the panel.
    """
    idx = {(r[group], r['n'], r['d'], r['seed'], r['tier'], r['family']): r for r in rows}
    seeds = [str(s) for s in DESIGN['seeds']]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(groups), figsize=(4.6, 3.9), sharey=True, layout='constrained')
        for col, g in enumerate(groups):
            for r_i, d in enumerate(('2', '8')):
                ax = axes[r_i, col]
                held = []
                for j, fam in enumerate(families):
                    colour = HIGHLIGHT.get(fam, OTHER)
                    for off, n, marker in ((-.18, '128', '^'), (.18, '512', 'o')):
                        cell = [idx[(g, n, d, s, 'large', fam)] for s in seeds]
                        if any(c['status'] != 'ok' for c in cell):
                            raise ValueError(f'{g} {n} {d} {fam}: incomplete cell, the print figure would hide it')
                        vals = [float(c['structured_energy']) for c in cell]
                        ax.plot(vals, [j + off]*len(vals), linestyle='none', marker=marker, markersize=2.4,
                                markerfacecolor='none', markeredgecolor=colour, markeredgewidth=.6)
                        m = sum(vals)/len(vals)
                        ax.plot([m, m], [j + off - .16, j + off + .16], color=colour, linewidth=1.3)
                for n in ('128', '512'):
                    held.append(sum(float(idx[(g, n, d, s, 'large', 'Oracle')]['structured_energy']) for s in seeds)/len(seeds))
                ax.axvspan(min(held), max(held), color='#e8e8e8', zorder=0, linewidth=0)
                ax.set_xscale('log')
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_title(f'{g}, $d$ = {d}', loc='left')
                ax.grid(axis='x', color=GRID, linewidth=.5)
                ax.tick_params(axis='y', length=0)
                if r_i == 1:
                    ax.set_xlabel('Structured test energy')
        axes[0, 0].set_yticks(range(len(families)), [names.get(f, f) for f in families])
        axes[0, 0].set_ylim(len(families) - .5, -.5)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches='tight', metadata={'CreationDate': None})
        plt.close(fig)


def resource_frontier(summary: list[dict[str, str]], out: Path) -> None:
    """Mean fit and search CPU seconds against mean structured test energy, n = 512 and d = 8."""
    tiers = list(DESIGN['tiers'])
    styles = {**{f: FAMILY[f] for f in ('Gaussian', 'GMM', 'KDE', 'Mean-only', 'LGT', 'VAE')},
              'Flow': (INK, '-', 's'), 'Diffusion': ('#6e6e6e', (0, (3, 1)), 'X')}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(DESIGN['laws']), figsize=(4.6, 2.3), layout='constrained')
        for ax, law in zip(axes, DESIGN['laws']):
            for fam, (colour, line, marker) in styles.items():
                pts = [r for r in summary if r['law'] == law and r['n'] == '512' and r['d'] == '8'
                       and r['family'] == fam and int(r['completed']) > 0]
                if any(int(r['completed']) != int(r['planned']) for r in pts):
                    raise ValueError(f'{law} {fam}: incomplete cell, the print figure would hide it')
                pts.sort(key=lambda r: tiers.index(r['tier']))
                x = [float(r['fit_cpu_s_all']) for r in pts]
                y = [float(r['structured_energy']) for r in pts]
                ax.plot(x, y, color=colour, linestyle=line, linewidth=.9)
                for xi, yi, r in zip(x, y, pts):
                    ax.plot(xi, yi, marker=marker, markersize=3.2, color=colour, linestyle='none',
                            markerfacecolor=colour if r['tier'] == 'large' else 'white', markeredgewidth=.8)
            ax.set_xscale('log')
            ax.set_yscale('log')
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(law, loc='left')
            ax.set_xlabel('CPU seconds')
            ax.grid(color=GRID, linewidth=.5)
        axes[0].set_ylabel('Structured test energy')
        handles = [Line2D([], [], color=c, linestyle=l, marker=m, markersize=3.2, linewidth=.9) for c, l, m in styles.values()]
        labels = list(styles)
        handles += [Line2D([], [], color=MUTED, marker='o', linestyle='none', markersize=3.2, markerfacecolor='white'),
                    Line2D([], [], color=MUTED, marker='o', linestyle='none', markersize=3.2)]
        labels += ['small setting', 'large setting']
        fig.legend(handles, labels, loc='outside upper center', ncol=5, handlelength=2.2, columnspacing=1)
        fig.savefig(out, bbox_inches='tight', metadata={'CreationDate': None})
        plt.close(fig)


def main() -> None:
    with (HERE/'evidence'/'summary.csv').open(encoding='utf-8') as f:
        summary = list(csv.DictReader(f))
    out = HERE/'figures'/'print'
    for metric in DESIGN['primary_metrics']:
        draw(summary, metric, out)
    phase_c = read_tsv(NEURAL/'evidence'/'results.tsv')
    clipped = read_tsv(NEURAL/'revision-c1'/'evidence'/'results.tsv')
    show = ['Gaussian', 'GMM', 'KDE', 'Mean-only', 'LGT', 'VAE', 'Flow', 'Diffusion']
    by_family(phase_c + clipped, 'law', list(DESIGN['laws']), show + ['Diffusion-clip'],
              {'Diffusion-clip': 'Diffusion, clipped'}, out/'structured_energy-with-clipped-diffusion.pdf')
    resource_frontier(read_tsv(NEURAL/'evidence'/'summary.tsv'), out/'resource-frontier.pdf')
    real = json.loads((REAL/'design.json').read_text())
    by_family(read_tsv(REAL/'evidence'/'results.tsv'), 'population', list(real['populations']), show, {},
              out/'structured_energy-by-family.pdf')


if __name__ == '__main__':
    main()
