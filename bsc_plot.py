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
    colors = ['#156693','#bc5124','#13836d','#7455a9']
    for key, file in [('final','policies.png'),('best_observed','best_observed.png')]:
        ranked = sorted(runs,key=lambda r:r[key]['true'],reverse=True)
        labels = ['Whiteboard']+[r['support'] for r in ranked]
        rows = [r[key] for r in ranked]
        fig, axes = plt.subplots(1,4,figsize=(15,6.6),width_ratios=[4,4,4,4.7])
        fig.subplots_adjust(left=.106,right=.982,top=.735,bottom=.06,wspace=.09)
        fig.text(.035,.918,f"Two-use BSC    /    {key.replace('_',' ')} policies",size=19,weight='bold')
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
        fig.savefig(folder/file,dpi=140)
        plt.close(fig)
    for run in runs:
        path = folder/run['support']
        a = np.genfromtxt(path/'trace.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
        fig,axes = plt.subplots(2,2,figsize=(11,6.7),layout='constrained',sharex=True)
        fig.suptitle(f"BSC   p = {p:g}     |     Inputs {run['support']}     |     "
                     f"{run['final']['status']}     |     J = {run['final']['true']:.7f} bit",weight='bold')
        x=a['step']
        obj,ind,px,w=axes.flat
        obj.set_title('Conditional information difference (bit)')
        obj.axhline(ref,ls=':',color=colors[2],label='Whiteboard')
        obj.plot(x,a['mine'],ls='--',color=colors[1],label='MINE')
        obj.plot(x,a['true'],lw=2,color=colors[0],label='True')
        ind.set_title('Independence on allowed inputs')
        ind.set_yscale('symlog',linthresh=1e-17)
        ind.plot(x,a['residual'],color=colors[3],label='Max residual')
        ind.plot(x,a['I_XZ'],color=colors[2],label='I(X; Z) in bits')
        ind.set_ylim(bottom=0)
        for ax,prefix,title in [(px,'PX_','Input distribution'),(w,'Wg_','Good branch probability')]:
            for i,s in enumerate(names):
                ax.plot(x,a[prefix+s],label=s,color=colors[i],ls=['-','--',':','-.'][i])
            ax.set(title=title,ylim=(-.04,1.05),xlabel='Policy step')
        for ax in axes.flat:
            ax.legend(fontsize=8,ncol=2)
            ax.grid(alpha=.2)
        fig.savefig(path/'training.png',dpi=130)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/bsc'))
    render(parser.parse_args().out)
