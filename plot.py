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


def dashboard(folder, name, upper, warmup):
    """Render from flushed CSVs. Keep the previous image readable until replacement."""
    trace = np.genfromtxt(folder / f'{name}_trace.csv', delimiter=',', names=True, ndmin=1)
    train = np.genfromtxt(folder / f'{name}_mine.csv', delimiter=',', names=True, ndmin=1)
    steps, updates = trace['step'], train['update']
    raw = train['dv_batch_bit']
    window = min(len(raw), 50)
    smooth = np.convolve(raw, np.ones(window)/window, mode='valid')
    navy, red, teal, purple = '#153f72', '#ca5022', '#007761', '#7858a8'
    fig, grid = plt.subplots(2, 2, figsize=(12, 8), facecolor='#f4f7fa')
    fig.subplots_adjust(left=.082, right=.974, top=.775, bottom=.092, hspace=.56, wspace=.225)
    fig.text(.05, .934, f'{name}   /   MINE and policy training', size=19,
             weight='bold', color='#132f4c')
    fig.text(.953, .94, f'POLICY STEP  {int(steps[-1]):,}', ha='right', color=navy, weight='bold')
    for i, (label, value) in enumerate([
            ('MINE difference', f"{trace['mine'][-1]:.6f} bit"),
            ('True difference', f"{trace['true'][-1]:.6f} bit"),
            ('Upper bound − true', f"{trace['gap_upper'][-1]:.3e} bit"),
            ('I(X; Z)', f"{trace['I_XZ'][-1]:.3e} bit")]):
        fig.text(.05+i*.24, .88, label, color='#486074', size=10)
        fig.text(.05+i*.24, .85, value, color=navy, weight='bold', size=13)

    a, b, c, d = grid.flat
    for axis, title in zip(grid.flat, [
            '01    MINE training  ·  I(X; Y)', '02    Conditional information difference',
            '03    Distance to optimum and estimation error', '04    Independence constraint']):
        axis.set_title(title, loc='left', color='#132f4c', weight='bold', fontsize=11, pad=10)
        axis.set_axisbelow(True)
        axis.grid(color='#e3eaf0', linewidth=.7)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9, colors='#425669', pad=5)
        axis.set_xlabel('MINE update' if axis is a else 'Policy step', fontsize=9)
        axis.set_xlim(0, max(1, updates[-1] if axis is a else steps[-1]))
        axis.set_ylabel('bit' if axis is not d else 'Magnitude', fontsize=9)
    mark = dict(marker='o', markersize=4) if len(steps) == 1 else {}
    a.axvspan(0, warmup, color='#eee6fa', alpha=.6, label='Warm-up')
    a.plot(updates, raw, color='#a2b9cf', alpha=.65, lw=.65, label='Batch DV')
    a.plot(updates[window-1:], smooth, color=red, lw=1.4, label=f'Mean ({window})',
           marker='.' if len(smooth) == 1 else None)
    a.plot(trace['update'], trace['true_xy'], color=navy, lw=2.2, label='True MI', **mark)
    a.plot(trace['update'], trace['dv_eval'], color=teal, ls='--', lw=1.7, label='Population DV', **mark)
    b.axhline(upper, color=teal, ls=':', lw=2, label='Global upper bound')
    b.plot(steps, trace['true'], color=navy, lw=2.7, label='True', **mark)
    b.plot(steps, trace['mine'], color=red, ls='--', lw=1.7, label='MINE', **mark)
    c.set_yscale('symlog', linthresh=1e-7, linscale=.5)
    c.axhline(1e-4, color=teal, ls=':', lw=2, label='0.0001 bit')
    c.plot(steps, trace['gap_upper'], color=navy, lw=2, label='Upper bound − true', **mark)
    c.plot(steps, abs(trace['mine']-trace['true']), color=red, lw=1.3, label='|MINE − true|', **mark)
    d.set_yscale('symlog', linthresh=1e-17, linscale=1.1)
    d.axhline(2e-6, color=red, ls=':', lw=2, label='Residual limit')
    d.plot(steps, trace['residual'], color=purple, lw=1.6, label='Max probability residual', **mark)
    d.plot(steps, trace['I_XZ'], color=teal, lw=1.6, label='I(X; Z) in bits', **mark)
    d.set_ylim(bottom=0)
    if trace['gap_upper'].min() >= 0 and c.get_ylim()[0] < 0:
        c.set_ylim(bottom=0)
    for axis in grid.flat:
        axis.legend(loc='best', ncol=2 if axis is a else 1, fontsize=8,
                    framealpha=.9, edgecolor='none')
    tmp = folder / f'.{name}_dashboard.tmp'
    fig.savefig(tmp, format='png', dpi=135)
    plt.close(fig)
    tmp.replace(folder / f'{name}_dashboard.png')


def plot(folder, refresh=True):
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
        if refresh and (folder / f'{name}_mine.csv').exists():
            dashboard(folder, name, info['bound']['upper_bit'], summary['settings']['warmup'])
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
