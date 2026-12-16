"""Render all iterations and the smaller signed estimation errors."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache').resolve()))
os.environ.setdefault('XDG_CACHE_HOME', str(Path('.cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    names = [name for name in ('V1', 'V2') if name in summary]
    fig, axes = plt.subplots(2, len(names), figsize=(11.4 if len(names)==2 else 8, 6.6),
                             sharex=True, squeeze=False,
                             gridspec_kw={'height_ratios': [2.25, 1]})
    blue, red, green = '#184a87', '#d25425', '#147360'
    fig.subplots_adjust(left=.095, right=.975, top=.81, bottom=.12, wspace=.20, hspace=.18)
    fig.text(.095, .93, 'Conditional mutual information difference', size=19, weight='bold')
    keys = [Line2D([], [], color=color, lw=2.3, ls=style, label=label)
            for color, style, label in [(blue, '-', 'True difference'),
                                        (red, '--', 'MINE estimate (fresh batch)'),
                                        (green, ':', 'Global upper bound')]]
    fig.legend(handles=keys, loc='upper right', bbox_to_anchor=(.987, .915),
               frameon=False, ncol=3)
    for col, name in enumerate(names):
        data = np.genfromtxt(folder / f'{name}_trace.csv', delimiter=',', names=True)
        step = data['step']
        info = summary[name]
        top, bottom = axes[:, col]
        for axis in (top, bottom):
            axis.set_xscale('symlog', linthresh=10, linscale=.65)
            axis.set_xlim(0, step[-1])
            ticks = [i for i in [0, 5, 10, 20, 50, 100, 200] if i < step[-1]] + [int(step[-1])]
            axis.set_xticks(ticks, labels=ticks)
            axis.grid(color='#e1e8ee', linewidth=.8)
            axis.set_axisbelow(True)
            axis.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
            axis.tick_params(length=0, pad=6, colors='#384b5e')
        top.set_title(f"{name}    |    P(Z = g) = {info['P_Z'][0]:.1f}", loc='left',
                      fontsize=13, pad=10, weight='bold')
        top.plot(step, data['true'], color=blue, lw=3.5)
        top.plot(step, data['mine'], color=red, lw=1.9, ls='--')
        top.axhline(info['bound']['upper_bit'], color=green, lw=1.6, ls=':')
        top.set_ylim(min(-.01, min(data['mine'].min(), data['true'].min()) - .01),
                     max(info['bound']['upper_bit'], data['mine'].max()) * 1.15)
        top.text(.97, .18, f"True   {data['true'][-1]:.6f} bit\nMINE   {data['mine'][-1]:.6f} bit",
                 transform=top.transAxes, ha='right', color='#29394e', linespacing=1.6)
        error = (data['mine'] - data['true']) * 1000
        bottom.axhline(0, color='#708090', lw=1)
        bottom.plot(step, error, lw=2, color=red)
        bottom.fill_between(step, 0, error, alpha=.10, color=red)
        bottom.set_xlabel('Iteration (log scale above 10)', labelpad=10)
    axes[0, 0].set_ylabel('Difference (bit)', labelpad=10)
    axes[1, 0].set_ylabel('MINE − true\n(10⁻³ bit)', labelpad=12)
    fig.savefig(folder / 'convergence.png', dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results'))
    plot(parser.parse_args().out)
