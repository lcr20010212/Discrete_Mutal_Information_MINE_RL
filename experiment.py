"""Mini-batch training for one fixed channel per run. Evaluation never updates policies."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import rel_entr, logsumexp

from bounds import LN2, global_bound, mutual_information
from model import CHANNELS, JointModel


def update(loss, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.)
    optimizer.step()


@torch.no_grad()
def evaluate(model, channel, batch, bound):
    px, good = model.policies()
    x, y = model.sample(px, batch)
    density = model.density(px)[x, y]
    p = model.probability
    estimated = torch.stack([(density * good[y]).mean() / p,
                             (density * (1 - good[y])).mean() / (1 - p)])
    mg, me = estimated.cpu().double().numpy() / LN2
    q = px.cpu().double().numpy()
    q /= q.sum()
    w = good.cpu().double().numpy().clip(0, 1)
    conditional = channel @ np.stack([w, 1 - w], axis=1)
    marginal = q @ conditional
    leakage = (q @ rel_entr(conditional, marginal)).sum() / LN2
    residual = abs(conditional[:, 0] - p).max()
    if not np.isfinite([mg, me, residual, leakage]).all() or residual > 2e-6:
        raise ArithmeticError("Non-finite estimate or infeasible policy")
    # Evaluate the actual joint distribution, including float32 rounding of W.
    def branch(weight):
        joint = q[:, None] * channel * weight
        joint /= joint.sum()
        independent = joint.sum(1, keepdims=True) * joint.sum(0)
        return rel_entr(joint, independent).sum() / LN2

    ig, ie = branch(w), branch(1 - w)
    # Population DV on the known channel is diagnostic only, with no extra RNG draws.
    score = model.scores().cpu().double().numpy()
    joint = q[:, None] * channel
    dv = ((joint * score).sum() - logsumexp(score, b=q[:, None] * (q @ channel))) / LN2
    return dict(dv_eval=dv, true_xy=mutual_information(q, channel), mine_g=mg, mine_e=me, mine=mg-me, true_g=ig, true_e=ie,
                true=ig-ie, I_XZ=max(0., leakage), residual=residual,
                **({} if bound is None else {'gap_upper': bound['upper_bit'] - (ig-ie)}),
                **{f'PX_{i}': v for i, v in enumerate(q)},
                **{f'W_good_{i}': v for i, v in enumerate(w)})


def train(name, args, seed, device):
    torch.manual_seed(seed)
    channel, p = CHANNELS[name]
    model = JointModel(channel, p, args.width).to(device)
    critic = torch.optim.Adam(model.mine.parameters(), lr=args.mine_lr)
    actors = torch.optim.Adam([{'params': model.input_net.parameters(), 'lr': args.x_lr},
                               {'params': model.aux_net.parameters(), 'lr': args.w_lr}])
    bound = global_bound(channel, p)
    path = args.out / f'{name}_trace.csv'
    mine_path = args.out / f'{name}_mine.csv'
    with path.open('w', newline='') as stream, mine_path.open('w', newline='') as log:
        history = csv.writer(log, lineterminator='\n')
        history.writerow(['update', 'step', 'loss_nat', 'dv_batch_bit'])
        pending = []
        total = 0
        last_plot = 0
        for step in range(args.steps + 1):
            px, good = model.policies()
            rounds = args.warmup if step == 0 else args.critic_steps
            for _ in range(rounds):
                loss = model.critic_loss(px.detach(), args.batch)
                update(loss, critic, model.mine.parameters())
                pending.append(loss.detach())
            # Transfer one block per evaluation rather than synchronizing CUDA each update.
            if step % args.eval_every == 0 or step == args.steps:
                for value in torch.stack(pending).cpu().tolist():
                    total += 1
                    policy_step = max(0, (total - args.warmup + args.critic_steps - 1)
                                      // args.critic_steps)
                    history.writerow([total, policy_step, value, -value / LN2])
                log.flush()
                pending.clear()
                row = dict(step=step, update=total, **evaluate(model, channel, args.eval_batch, bound))
                if step == 0:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if args.plot_every and (step in (0, args.steps) or step-last_plot >= args.plot_every):
                    from plot import dashboard
                    dashboard(args.out, name, bound['upper_bit'], args.warmup)
                    last_plot = step
                print(f"{name} step={step} estimate={row['mine']:.6f} "
                      f"true={row['true']:.6f} gap={row['gap_upper']:.2e} I(X;Z)={row['I_XZ']:.2e}", flush=True)
            if step < args.steps:
                lx, lw = model.policy_losses(px, good, args.batch)
                update(lx + lw, actors, list(model.input_net.parameters()) +
                       list(model.aux_net.parameters()))
    torch.save(model.state_dict(), args.out / f'{name}.pt')
    return dict(seed=seed, channel=channel.tolist(), P_Z=[p, 1-p], bound=bound, final=row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--channel', choices=['both', *CHANNELS], default='both')
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--warmup', type=int, default=300)
    parser.add_argument('--critic-steps', type=int, default=5)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--plot-every', type=int, default=250,
                        help='Refresh dashboard at evaluation points after N steps (0 disables plots)')
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--eval-batch', type=int, default=65536)
    parser.add_argument('--mine-lr', type=float, default=.001)
    parser.add_argument('--x-lr', type=float, default=.0003)
    parser.add_argument('--w-lr', type=float, default=.001)
    args = parser.parse_args()
    if args.plot_every < 0 or min(args.steps, args.warmup, args.critic_steps, args.width, args.batch-1,
           args.eval_every, args.eval_batch, args.mine_lr, args.x_lr, args.w_lr) <= 0:
        parser.error("Positive counts and learning rates required, batch >= 2")
    device = args.device
    if device == 'auto':
        device = ('cuda' if torch.cuda.is_available() else
                  'mps' if torch.backends.mps.is_available() else 'cpu')
    if device == 'cpu':
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose an empty --out directory to preserve earlier runs")
    print(f"device={device} output={args.out}", flush=True)
    result = {'settings': dict(vars(args), out=str(args.out), device=device, torch=torch.__version__)}
    for i, name in enumerate(CHANNELS):
        if args.channel in ('both', name):
            result[name] = train(name, args, args.seed+i, device)
            (args.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))

    if args.plot_every:
        from plot import plot
        plot(args.out, refresh=False)


if __name__ == '__main__':
    main()
