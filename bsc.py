"""Two independent BSC uses. Enumerate input supports and train both policies."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import xlogy

from experiment import evaluate, update
from model import JointModel

LABELS = ('00', '01', '10', '11')
REF = np.array([1., 0., 0., 1.])


def channel(p):
    if not 0 < p < 1 or p == .5:
        raise ValueError("Use 0 < p < 1, p != 0.5. At 0 and 1 the erased event is empty. "
                         "At 0.5 all rows coincide and every feasible objective is zero.")
    bit = np.array([[1-p, p], [p, 1-p]])
    v = np.kron(bit, bit)
    g = (1-p)**2 + p**2
    if min(1-g, abs(g-.5)) < 1e-6:
        raise ValueError("Too close to a degenerate channel for float32 training")
    e = p*p/g
    reference = 1 + (xlogy(e,e)+xlogy(1-e,1-e))/np.log(2)
    return v, g, float(reference)


def classify(row, reference, tol, gap_tol):
    q = np.array([row['PX_'+x] for x in LABELS])
    w = np.array([row['Wg_'+x] for x in LABELS])
    def distance(target):
        return max(abs(q-target/2).max(), abs(w-target).max())
    delta = row['true']-reference
    if delta > gap_tol:
        return 'above reference'
    if abs(delta) > gap_tol:
        return 'below reference'
    if distance(REF) <= tol:
        return 'reference fit'
    if distance(1-REF) <= tol:
        return 'symmetric fit'
    return 'similar objective'


def snapshot(net, v, ids, batch, step, reference):
    data = evaluate(net, v[list(ids)], batch, None)
    q = np.zeros(4)
    for i, j in enumerate(ids):
        q[j] = data.pop(f'PX_{i}')
    w = np.array([data.pop(f'W_good_{j}') for j in range(4)])
    return dict(step=step, **data, delta_bit=data['true']-reference,
                **{'PX_'+s: a for s,a in zip(LABELS,q)},
                **{'Wg_'+s: a for s,a in zip(LABELS,w)},
                **{'We_'+s: 1-a for s,a in zip(LABELS,w)})


def train(args, ids, seed, folder, v, g, reference):
    torch.manual_seed(seed)
    net = JointModel(v[list(ids)], g, args.width).to(args.device)
    critic = torch.optim.Adam(net.mine.parameters(), lr=args.mine_lr)
    actors = torch.optim.Adam([dict(params=net.input_net.parameters(), lr=args.x_lr),
                               dict(params=net.aux_net.parameters(), lr=args.w_lr)])
    params = [*net.input_net.parameters(), *net.aux_net.parameters()]
    best = None
    folder.mkdir()
    with (folder/'trace.csv').open('w',newline='') as stream:
        for step in range(args.steps+1):
            px, good = net.policies()
            for _ in range(args.critic_steps if step else args.warmup):
                loss = net.critic_loss(px.detach(), args.batch)
                update(loss, critic, net.mine.parameters())
            if step % args.eval_every == 0 or step == args.steps:
                row = snapshot(net, v, ids, args.eval_batch, step, reference)
                row['status'] = classify(row, reference, args.prob_tol, args.gap_tol)
                if step == 0:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if best is None or row['true'] > best['true']:
                    best = row
            if step < args.steps:
                lx, lw = net.policy_losses(px, good, args.batch)
                update(lx+lw, actors, params)
    torch.save(net.state_dict(),folder/'last.pt')
    return dict(support=folder.name, seed=seed, best_observed=best, final=row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p',type=float,default=.1,help='independent bit flip probability')
    parser.add_argument('--out', type=Path, default=Path('results/bsc'))
    parser.add_argument('--device', choices=['auto','cpu','cuda','mps'],default='auto')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--width',type=int,default=64)
    parser.add_argument('--warmup',type=int,default=300)
    parser.add_argument('--critic-steps',type=int,default=5)
    parser.add_argument('--batch',type=int,default=4096)
    parser.add_argument('--eval-batch',type=int,default=65536)
    parser.add_argument('--eval-every',type=int,default=25)
    parser.add_argument('--x-lr',type=float,default=.0003)
    parser.add_argument('--w-lr',type=float,default=.001)
    parser.add_argument('--mine-lr',type=float,default=.001)
    parser.add_argument('--prob-tol',type=float,default=.02)
    parser.add_argument('--gap-tol',type=float,default=.001)
    args = parser.parse_args()
    if min(args.batch-1,args.eval_batch,args.eval_every,args.steps,args.width,args.warmup,
           args.critic_steps,args.x_lr,args.w_lr,args.mine_lr,args.prob_tol,args.gap_tol)<=0:
        parser.error('Require batch >= 2 and positive counts, rates and tolerances')
    try:
        v,g,reference = channel(args.p)
    except ValueError as err:
        parser.error(str(err))
    if args.device=='auto':
        args.device = ('cuda' if torch.cuda.is_available() else
                       'mps' if torch.backends.mps.is_available() else 'cpu')
    if args.device=='cpu':
        torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('Choose an empty output directory')
    result = dict(settings=dict(vars(args),out=str(args.out)), labels=LABELS, V=v.tolist(),
                  P_good=g, reference_bit=reference, runs=[])
    print(f"p={args.p} P(g)={g:.6f} reference={reference:.8f} device={args.device}",flush=True)
    for size in (2,3,4):
        for ids in combinations(range(4),size):
            name = '-'.join(LABELS[i] for i in ids)
            seed = args.seed + sum(2**i for i in ids)
            run = train(args,ids,seed,args.out/name,v,g,reference)
            result['runs'].append(run)
            row = run['final']
            print(f"{name} J={row['true']:.7f} I(X;Z)={row['I_XZ']:.2e} {row['status']}",flush=True)
            (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    from bsc_plot import render
    render(args.out)


if __name__ == '__main__':
    main()
