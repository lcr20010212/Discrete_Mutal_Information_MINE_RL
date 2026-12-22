"""Render exactly three figures from the recorded deployment policy."""
import argparse
import json
from pathlib import Path
import numpy as np
from plot import plt


def render(folder):
    a=np.genfromtxt(folder/'trace.csv',names=True,delimiter=',',ndmin=1)
    data=json.loads((folder/'summary.json').read_text())
    title=f"{data['method']}   |   p = {data['settings']['p']:g}"
    x=a['step']
    colors=['#0c5275','#cb5422','#148568','#8056a5']
    labels=['00','01','10','11']
    def finish(fig,name):
        for ax in fig.axes:
            ax.grid(alpha=.2)
            ax.set_xlabel('Policy step')
            ax.legend(fontsize=9,ncol=2)
        fig.savefig(folder/name,dpi=155)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    fig.suptitle(title,weight='bold')
    for ax,key,label in zip(axes,['rho_','PX_','Wg_'],['Mask proposal','Input probability','Good branch probability']):
        for i,s in enumerate(labels):
            y=a[key+s]
            ax.plot(x,y,ls=['-','--',':','-.'][i],color=colors[i],label=f'{s}   {y[-1]:.5f}')
        ax.set(title=label+'   /   final values',ylim=(-.04,1.06))
    finish(fig,'policies.png')
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    ax.axhline(data['reference'],color=colors[2],ls=':',label='Whiteboard')
    ax.plot(x,a['mine'],ls='--',color=colors[1],label='MINE')
    ax.plot(x,a['true'],color=colors[0],label='True')
    ax.set(title=f"{title}   |   final J = {a['true'][-1]:.6f} bit",ylabel='Conditional MI difference (bit)')
    finish(fig,'convergence.png')
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    ax.plot(x,a['I_XZ'],color=colors[0],label='I(X; Z)')
    ax.set_yscale('symlog',linthresh=1e-16)
    ax.set_ylim(bottom=0,top=max(1e-15,a['I_XZ'].max()*1.5))
    ax.set(title=f"{title}   |   final leakage = {a['I_XZ'][-1]:.3e} bit    P(g) = {a['P_good'][-1]:.6f}",
           ylabel='I(X; Z) in bits')
    finish(fig,'independence.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    render(parser.parse_args().out)
