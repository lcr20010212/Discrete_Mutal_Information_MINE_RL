import unittest

import torch

from model import CHANNELS, JointModel


class TestTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_policies(self):
        for v, p in CHANNELS.values():
            model = JointModel(v, p)
            q, w = model.policies()
            torch.testing.assert_close(q.sum(), torch.tensor(1.))
            self.assertTrue(((w >= 0) & (w <= 1)).all())
            torch.testing.assert_close(model.channel @ w, torch.full_like(q, p),
                                       rtol=0, atol=2e-7)
            t = model.density(q)
            torch.testing.assert_close(q @ t.exp(), torch.ones_like(w))

    def test_gradient_isolation(self):
        def active(module):
            return any(a.grad is not None and a.grad.abs().sum() > 0
                       for a in module.parameters())
        for v, p in CHANNELS.values():
            model = JointModel(v, p)
            q, w = model.policies()
            lx, lw = model.policy_losses(q, w, 512)
            modules = [model.mine, model.input_net, model.aux_net]
            for i, loss in enumerate([model.critic_loss(q, 512), lx, lw]):
                model.zero_grad(set_to_none=True)
                loss.backward()
                self.assertEqual([bool(active(m)) for m in modules], [j == i for j in range(3)])


if __name__ == '__main__':
    unittest.main()
