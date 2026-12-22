import unittest
from types import SimpleNamespace

import torch
from bsc import Agent, METHOD, channel, estimate, metrics


class Autonomous(unittest.TestCase):
    def test_correction_and_gradient(self):
        v,g,ref=channel(.1)
        V=torch.tensor(v)
        x=torch.tensor([.3,.1,-.3,.5],dtype=torch.double,requires_grad=True)
        y=torch.tensor([.9,-.2,-.3,.31],dtype=torch.double,requires_grad=True)
        q,w=x.softmax(0),y.sigmoid()
        t=V.log()-(V.mean(0)).log()
        j=estimate(t,q,w,V,V)
        exact=metrics(q.detach().numpy(),w.detach().numpy(),v,g,ref)
        self.assertAlmostEqual(j.item(),exact['true'])
        self.assertTrue(torch.autograd.gradcheck(
            lambda a,b:estimate(t,a.softmax(0),b.sigmoid(),V,V),(x,y)))

    def test_update(self):
        args=SimpleNamespace(width=16,dual_lr=1.)
        v,g,_=channel(.1)
        agent=Agent(v,g,args)
        for _ in range(10):
            q,w,ctx=agent(True)
            if METHOD=='hard':
                self.assertGreaterEqual(int((q>0).sum()),2)
                self.assertLess(float(abs((torch.Tensor(v)@w)[q>0]-g).detach().max()),1e-6)
            else:
                self.assertTrue((q>0).all())
            agent.zero_grad()
            agent.objective(q@w,ctx,0,args).backward()
            self.assertTrue(all(a.grad is not None and a.grad.isfinite().all() for a in agent.parameters()))
