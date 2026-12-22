"""Offline visualization for two-use BSC experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
from plot import plt


def render(folder):
    data = json.loads((folder/'summary.json').read_text())
    names, runs = data['labels'], data['runs']
    ref, p = data['reference_bit'], data['settings']['p']
    ranked = sorted(runs,key=lambda r:r['final']['true'],reverse=True)
    labels = ['Whiteboard']+[r['support'] for r in ranked]
    rows = [r['final'] for r in ranked]
    fig, axes = plt.subplots(1,4,figsize=(15,6.6),width_ratios=[4,4,4,4.7])
    fig.subplots_adjust(left=.106,right=.982,top=.735,bottom=.06,wspace=.09)
    fig.text(.035,.918,f"Two-use BSC    /    final policies",size=19,weight='bold')
    fig.text(.035,.858,f"Flip p = {p:g}     |     P(g) = {data['P_good']:.6f}     |     "
             f"Reference J = {ref:.7f} bit     |     Rows identify allowed inputs. "
             " Darker cells indicate larger probabilities.",color='#355267')
    for j,(prefix,title,target) in enumerate([
            ('PX_', 'Input  P(X)', [.5,0,0,.5]), ('Wg_', 'Good  W(g | Y)',[1,0,0,1]),
            ('We_', 'Erased  W(e | Y)',[0,1,1,0])]):
        ax = axes[j]
        mat = [target]+[[r[prefix+x] for x in names] for r in rows]
        ax.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap=['Blues','Greens','Purples'][j])
        for i,line in enumerate(mat):
            for k,x in enumerate(line):
                ax.text(k,i,f'{x:.4f}',ha='center',va='center',fontsize=9,
                        color='white' if x>.6 else '#152436')
        ax.set_xticks(range(4),names)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(labels)),labels if j==0 else ['']*len(labels))
        ax.set_title(title,pad=10,weight='bold')
    ax=axes[-1]
    ax.set_xlim(0,1)
    ax.set_ylim(len(rows)+.5,-.5)
    ax.axis('off')
    ax.set_title('True J (bit)     /     Policy step',pad=12,weight='bold')
    for i,r in enumerate([dict(true=ref,step='–',status='reference')]+rows):
        ax.text(.04,i,f"{r['true']:.7f}",va='center',weight='bold')
        ax.text(.39,i,str(r['step']),ha='center',va='center')
        ax.text(.51,i,r['status'],va='center',fontsize=9,
                color='#086451' if 'fit' in r['status'] else '#44556a')
    for ax in axes:
        ax.axhline(.5,color='#e99341',lw=1.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    fig.savefig(folder/'policies.png',dpi=140)
    plt.close(fig)

    traces = {
        run['support']: np.genfromtxt(folder/run['support']/'trace.csv', names=True,
                                     delimiter=',', dtype=None, encoding='utf8', ndmin=1)
        for run in ranked
    }
    primary = '00-11' if '00-11' in traces else next(iter(traces))
    compare = next((s for s in traces if s != primary), None)
    navy, orange, green = '#154970', '#c54a18', '#087059'

    def chart(title, subtitle, ylabel):
        fig, ax = plt.subplots(figsize=(11, 5.8))
        fig.subplots_adjust(left=.105, right=.96, top=.73, bottom=.14)
        fig.text(.065, .905, title, size=18, color=navy, weight='bold')
        fig.text(.065, .845, f'BSC   p = {p:g}     |     {subtitle}', color='#405569')
        ax.set(xlabel='Policy step', ylabel=ylabel)
        ax.margins(x=.01, y=.09)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.18)
        return fig, ax

    def save(fig, ax, filename):
        ax.legend(loc='lower left', bbox_to_anchor=(.09, 1), ncol=4,
                  frameon=False, fontsize=9, borderaxespad=0)
        fig.savefig(folder/filename, dpi=155)
        plt.close(fig)

    target = traces[primary]
    x = target['step']
    fig, ax = chart('Conditional mutual information difference',
                    f"Reference = {ref:.7f} bit     |     {primary} final = {target['true'][-1]:.7f} bit",
                    'Conditional MI difference (bit)')
    ax.axhline(ref, color=green, lw=2, ls=':', label='Whiteboard reference', zorder=5)
    ax.plot(x, target['true'], color=navy, lw=2.6, label=f'{primary} true')
    ax.plot(x, target['mine'], color=orange, lw=1.25, ls='--', label=f'{primary} MINE')
    if compare:
        other = traces[compare]
        ax.plot(other['step'], other['true'], color='#8856a7', ls='-.', lw=1.6,
                label=f'Best other final: {compare} (true)')
    save(fig, ax, 'convergence.png')

    maximum = np.max([row['I_XZ'] for row in traces.values()], axis=0)
    fig, ax = chart('Independence of X and Z',
                    f"{primary} final = {target['I_XZ'][-1]:.3e} bit     |     "
                    f"Peak across all supports = {maximum.max():.3e} bit", 'I(X; Z)  (bit)')
    ax.plot(x, target['I_XZ'], color=navy, lw=1.9, label=primary)
    ax.plot(x, maximum, color=orange, lw=1.3, ls='--', label='Maximum across supports at each step')
    ax.set_ylim(0, max(1e-18, maximum.max()*1.12))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    save(fig, ax, 'independence.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/bsc'))
    render(parser.parse_args().out)
