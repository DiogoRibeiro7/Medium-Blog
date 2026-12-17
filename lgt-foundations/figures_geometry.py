"""Draw original explanatory figures for the LGT foundations article."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent / 'figures'
OUT.mkdir(exist_ok=True)


def geometry() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    x = np.linspace(-2.1, 2.5, 400)
    ax.plot(x, -.22*x*x, color='#334155', linewidth=2.4, label='Embedded data manifold (schematic)')
    ax.plot([-1.9, 2.25], [0, 0], '--', color='#94a3b8', linewidth=1.5)
    ax.scatter([0], [0], color='#111827', zorder=4)
    ax.annotate('', xy=(1.75, 1.50), xytext=(0, 0), arrowprops={'arrowstyle':'->', 'lw':2.8, 'color':'#2563eb'})
    ax.annotate('', xy=(1.75, 0), xytext=(0, 0), arrowprops={'arrowstyle':'->', 'lw':2.8, 'color':'#0f766e'})
    ax.annotate('', xy=(1.75, 1.50), xytext=(1.75, 0), arrowprops={'arrowstyle':'->', 'lw':2.2, 'color':'#b45309', 'linestyle':'--'})
    ax.text(-.2, -.22, 'φ(x)', fontsize=12, ha='right')
    ax.text(.58, 1.15, 'Prescribed feature velocity', fontsize=11, color='#2563eb', ha='center', rotation=27)
    ax.text(.95, .10, 'Realised tangent component', fontsize=11, color='#0f766e', ha='center')
    ax.text(1.86, .67, 'Lost normal\ncomponent', fontsize=11, color='#b45309', ha='left')
    ax.text(-1.75, -.61, 'Embedded manifold', fontsize=10, color='#334155', rotation=23)
    ax.text(-1.85, .09, 'Tangent space', fontsize=11, color='#64748b')
    ax.text(-2.0, -1.56, 'η = squared length of tangent component / squared length of feature velocity', fontsize=10)
    ax.set(xlim=(-2.2, 3.1), ylim=(-1.78, 1.9), aspect='equal', title='Forward matching: only tangential motion is feasible')
    ax.axis('off')
    fig.savefig(OUT / 'forward-matching.png', dpi=180, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2), layout='constrained')
    items = [(0.8,2.4,'1. Lift','Kernel means and\ncovariances'), (3.4,2.4,'2. Transport','Closed-form\nBures map'), (6.0,2.4,'3. Pull back','Project onto the\ntangent space'), (8.6,2.4,'4. Move','Update particle\npositions')]
    for x,y,title,desc in items:
        ax.add_patch(FancyBboxPatch((x-.98,y-.65),1.96,1.3,boxstyle='round,pad=.06',facecolor='#f1f5f9',edgecolor='#64748b',linewidth=1.2))
        ax.text(x,y+.24,title,ha='center',weight='bold',fontsize=12)
        ax.text(x,y-.22,desc,ha='center',va='center',fontsize=10)
    for left,right in zip(items,items[1:]):
        ax.annotate('',xy=(right[0]-1.05,2.4),xytext=(left[0]+1.05,2.4),arrowprops={'arrowstyle':'->','lw':1.7,'color':'#475569'})
    ax.annotate('',xy=(.8,1.67),xytext=(8.6,1.67),arrowprops={'arrowstyle':'->','connectionstyle':'bar,fraction=.13','lw':1.5,'color':'#0f766e'})
    ax.text(4.7,.32,'Recompute the Gaussian lift after each step; stop using held-out data.',ha='center',fontsize=11,color='#0f766e')
    ax.set(xlim=(-.5,9.9),ylim=(-.05,3.55),title='The Lifted Gaussian Transport fitting loop')
    ax.axis('off')
    fig.savefig(OUT/'lgt-workflow.png',dpi=180,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


if __name__ == '__main__':
    geometry()
    workflow()
    from figures_print import diagrams
    diagrams()
