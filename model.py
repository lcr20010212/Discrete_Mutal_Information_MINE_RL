"""One DV critic, two neural policies and a fixed discrete channel."""
import numpy as np
import torch
from torch import nn

from bounds import vertices

CHANNELS = {
    "V1": (np.array([[.75, .20, .05], [.15, .20, .65]]), .8),
    "V2": (np.array([[.14, .26, .20, .24, .10, .06],
                     [.04, .21, .34, .04, .04, .33],
                     [.24, .19, .07, .27, .06, .17]]), .5)
}


def scorer(dim, width):
    return nn.Sequential(nn.Linear(dim, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, 1, bias=False), nn.Flatten(0))


class JointModel(nn.Module):
    def __init__(self, channel, probability, width=64):
        super().__init__()
        nx, ny = channel.shape
        self.probability = probability
        self.register_buffer("channel", torch.tensor(channel, dtype=torch.float32))
        self.register_buffer("symbols", torch.eye(nx))
        pairs = torch.cat([torch.eye(nx).repeat_interleave(ny, 0),
                           torch.eye(ny).repeat(nx, 1)], dim=1)
        self.register_buffer("pairs", pairs)
        candidates = np.stack(vertices(channel, probability))
        self.register_buffer("candidates", torch.tensor(candidates, dtype=torch.float32))
        self.mine = scorer(nx + ny, width)
        self.input_net = scorer(nx, width)
        self.aux_net = scorer(ny, width)

    def policies(self):
        px = self.input_net(self.symbols).softmax(0)
        mixture = self.aux_net(self.candidates).softmax(0)
        return px, mixture @ self.candidates

    def scores(self):
        # Evaluate the MLP once per distinct pair, then gather the sampled pairs.
        return self.mine(self.pairs).reshape_as(self.channel)

    @torch.no_grad()
    def sample(self, px, batch):
        x = torch.multinomial(px, batch, replacement=True)
        u = torch.rand(batch, 1, device=px.device)
        y = (u >= self.channel[x].cumsum(1)[:, :-1]).sum(1)
        return x, y

    def critic_loss(self, px, batch):
        # x' independent of the positive pair, hence (x', y) ~ P_X P_Y.
        x, y = self.sample(px, batch)
        independent = torch.multinomial(px.detach(), batch, replacement=True)
        t = self.scores()
        return torch.logsumexp(t[independent, y], 0) - np.log(batch) - t[x, y].mean()

    @torch.no_grad()
    def density(self, px):
        t = self.scores()
        return t - torch.logsumexp(px.log()[:, None] + t, dim=0)

    def weight(self, good):
        return good / self.probability - (1 - good) / (1 - self.probability)

    def policy_losses(self, px, good, batch):
        # Fresh on-policy sample. Integrate out Z to reduce variance.
        x, y = self.sample(px, batch)
        info = self.density(px)[x, y]
        reward = self.weight(good[y]) * info
        # Leave-one-out baseline, independent of the current action.
        r = reward.detach()
        advantage = (r - r.mean()) * (batch / (batch - 1))
        loss_x = -(px[x].clamp_min(1e-30).log() * advantage).mean()
        loss_w = -reward.mean()
        return loss_x, loss_w
