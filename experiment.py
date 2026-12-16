"""Single reference MINE and alternating projected policies for (4.49)."""
import argparse
import csv
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
from scipy.special import rel_entr

from bounds import LN2, global_bound, true_branches

CHANNELS = {
    "V1": (np.array([[.75, .20, .05], [.15, .20, .65]]), .8),
    "V2": (np.array([[.14, .26, .20, .24, .10, .06],
                     [.04, .21, .34, .04, .04, .33],
                     [.24, .19, .07, .27, .06, .17]]), .5)
}


def sample_rows(rng, channel, size):
    # Sufficient statistics for size independent draws per input symbol.
    counts = np.array([rng.multinomial(size, row) for row in channel])
    if np.any(counts == 0):
        raise ValueError("Missing cell in positive channel. Increase --samples.")
    return torch.from_numpy(counts / size)


def fit_mine(samples):
    """Saturated neural critic: a linear layer on joint one-hot features."""
    joint = samples / len(samples)
    log_product = (joint.sum(1, keepdim=True) * joint.sum(0)).log()
    scores = torch.nn.Parameter(torch.zeros_like(joint))
    optimizer = torch.optim.LBFGS([scores], max_iter=300, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-12, tolerance_change=1e-15)

    def loss():
        optimizer.zero_grad()
        normalizer = torch.logsumexp(log_product + scores, dim=(0, 1))
        objective = (joint * scores).sum() - normalizer
        (-objective).backward()
        return -objective

    optimizer.step(loss)
    loss()
    residual = scores.grad.abs().max().item()
    if residual > 1e-7:
        raise RuntimeError(f"DV optimizer residual {residual:g}")
    return scores.detach(), residual


def project_inputs(values):
    ordered = values.sort(descending=True).values
    shifts = (ordered.cumsum(1) - 1) / torch.arange(1, values.size(1) + 1)
    index = (ordered > shifts).sum(1, keepdim=True) - 1
    return (values - shifts.gather(1, index)).clamp_min(0)


class AuxiliaryProjection:
    """Project the good column onto V w = probability, 0 <= w <= 1.

    For these small examples, precompute affine projections onto all possible
    independent active sets. The nearest feasible one is the Euclidean projection.
    """
    def __init__(self, channel, probability):
        rows, cols = channel.shape
        eye = np.eye(cols)
        matrices, offsets = [], []
        for size in range(cols - rows + 1):
            for fixed in combinations(range(cols), size):
                constraints = np.vstack((channel, eye[list(fixed)]))
                if np.linalg.matrix_rank(constraints) < rows + size:
                    continue
                inverse = np.linalg.pinv(constraints)
                for bits in product([0., 1.], repeat=size):
                    rhs = np.r_[np.full(rows, probability), list(bits)]
                    point = inverse @ rhs
                    if size == cols - rows and (point.min() < -1e-10 or point.max() > 1 + 1e-10):
                        continue
                    matrices.append(eye - inverse @ constraints)
                    offsets.append(point)
        self.matrix = torch.from_numpy(np.stack(matrices))
        self.offset = torch.from_numpy(np.stack(offsets))

    def __call__(self, values):
        points = torch.einsum("kij,bj->bki", self.matrix, values) + self.offset
        invalid = ((points < -1e-10) | (points > 1 + 1e-10)).any(-1)
        distances = (points - values[:, None]).square().sum(-1)
        distances[invalid] = torch.inf
        if invalid.all(1).any():
            raise ArithmeticError("No feasible auxiliary projection")
        return points[torch.arange(len(values)), distances.argmin(1)].clamp(0, 1)


def information(scores, inputs):
    # Re-normalization is valid also for inputs on the simplex boundary.
    return scores - (inputs @ scores.exp()).log()[:, None, :]


def estimated(inputs, good, samples, scores, probability):
    density = information(scores, inputs)
    local = (inputs[:, :, None] * samples * density).sum(1) / LN2
    return ((local * good).sum(1) / probability,
            (local * (1 - good)).sum(1) / (1 - probability))


def optimize(channel, probability, samples, scores, initial, steps):
    projection = AuxiliaryProjection(channel, probability)
    inputs = torch.from_numpy(initial)
    good = torch.full((len(inputs), channel.shape[1]), probability, dtype=inputs.dtype)
    history = []
    for step in range(steps + 1):
        history.append(torch.cat((inputs, good), dim=1))
        if step == steps:
            break
        weighted = information(scores, inputs) * samples
        local = (inputs[:, :, None] * weighted).sum(1)
        # Frobenius projection of both W columns gives half the column-gradient difference.
        gradient = local / (probability * (1 - probability))
        good = projection(good + 0.5 * 0.8 * gradient)
        rewards = good / probability - (1 - good) / (1 - probability)
        actions = (weighted * rewards[:, None, :]).sum(2)
        inputs = project_inputs(inputs + 0.2 * actions)
    return torch.stack(history)


def metrics(inputs, good, channel, probability, scores, test):
    x, w = inputs.numpy(), good.numpy()
    ig, ie = estimated(inputs, good, test, scores, probability)
    # Direct evaluation via conditional transition matrices; no learned scores.
    real_g, real_e = np.asarray([true_branches(q, channel, a, probability)
                                 for q, a in zip(x, w)]).T
    induced = w @ channel.T
    conditional = np.stack([induced, 1 - induced], axis=2)
    marginal = (x[:, :, None] * conditional).sum(axis=1, keepdims=True)
    leakage = (x[:, :, None] * rel_entr(conditional, marginal)).sum(axis=(1, 2)) / LN2
    residual = abs(induced - probability).max(axis=1)
    return dict(mine_g=ig.numpy(), mine_e=ie.numpy(), mine=(ig - ie).numpy(),
                true_g=real_g, true_e=real_e, true=real_g - real_e,
                I_XZ=np.maximum(leakage, 0), residual=residual)


def write_csv(path, columns):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def run(name, channel, probability, args, seed):
    rng = np.random.default_rng(seed)
    train, update, validation, test = [sample_rows(rng, channel, args.samples) for _ in range(4)]
    scores, dv_error = fit_mine(train)
    initial = rng.dirichlet(np.ones(len(channel)), args.starts)
    initial[0] = 1 / len(channel)
    path = optimize(channel, probability, update, scores, initial, args.steps)
    inputs, good = path.split(channel.shape, dim=2)
    ig, ie = estimated(inputs[-1], good[-1], validation, scores, probability)
    chosen = int((ig - ie).argmax())
    # Only now use the test set, exact channel objective and independent optimality bound.
    bound = global_bound(channel, probability)
    last = metrics(inputs[-1], good[-1], channel, probability, scores, test)
    trace = metrics(inputs[:, chosen], good[:, chosen], channel, probability, scores, test)
    all_residual = abs(good.numpy() @ channel.T - probability).max()
    assert all_residual < 1e-9 and np.max(abs(inputs.numpy().sum(2) - 1)) < 1e-10
    assert last['true'].max() <= bound['upper_bit'] + 1e-9
    gaps = bound['upper_bit'] - last['true']
    drift = (path[-1] - path[-11]).abs().amax(dim=1).numpy()
    chosen_good = good[-1, chosen].numpy()
    summary = dict(channel=channel.tolist(), P_Z=[probability, 1 - probability], seed=seed,
                   dv_gradient_max=dv_error, selected_start=chosen, bound=bound,
                   P_X=inputs[-1, chosen].tolist(),
                   W=np.stack([chosen_good, 1 - chosen_good], axis=1).tolist(),
                   final={key: float(values[chosen]) for key, values in last.items()},
                   max_constraint_residual_all_steps=float(all_residual),
                   last_10_step_change=float(drift[chosen]),
                   gap_upper_bit=float(gaps[chosen]), hits_1e_4=int((gaps <= 1e-4).sum()),
                   worst_true_bit=float(last['true'].min()))
    policies = [f'PX_{i}' for i in range(len(channel))] + [
        f'W_good_{j}' for j in range(channel.shape[1])]
    write_csv(args.out / f'{name}_starts.csv',
              dict(start=range(args.starts), validation=(ig - ie).numpy(), **last,
                   gap_upper=gaps, change10=drift,
                   **dict(zip(policies, path[-1].numpy().T))))
    write_csv(args.out / f'{name}_trace.csv', dict(step=range(args.steps + 1), **trace,
              **dict(zip(policies, path[:, chosen].numpy().T))))
    print(name, json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--starts', type=int, default=100)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--samples', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.steps < 10 or args.starts < 1 or args.samples < 1:
        parser.error('Require steps >= 10, starts >= 1 and samples >= 1')
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    result = {name: run(name, v, p, args, args.seed + i)
              for i, (name, (v, p)) in enumerate(CHANNELS.items())}
    settings = dict(starts=args.starts, steps=args.steps, samples_per_input_per_split=args.samples)
    (args.out / 'summary.json').write_text(json.dumps(dict(settings=settings, **result), indent=2))
