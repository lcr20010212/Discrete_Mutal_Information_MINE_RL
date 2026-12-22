"""Soft primal-dual policy. No mask and no target labels."""
import torch
from model import scorer

METHOD='soft'


class Agent(torch.nn.Module):
    @staticmethod
    def options(parser):
        parser.add_argument('--dual-lr',type=float,default=1.)

    def __init__(self,v,g,args):
        super().__init__()
        self.register_buffer('symbols',torch.eye(4))
        self.register_buffer('v',torch.tensor(v,dtype=torch.float32))
        self.register_buffer('dual',torch.tensor(10.))
        self.g=g
        self.register_buffer("bias",torch.randn(4))
        self.x=scorer(4,args.width)
        self.w=scorer(4,args.width)

    def groups(self,args):
        return [dict(params=self.x.parameters(),lr=args.x_lr),
                dict(params=self.w.parameters(),lr=args.w_lr)]

    def forward(self,training):
        q=(4*self.x(self.symbols)).softmax(0)
        w=(self.w(self.symbols)+self.bias).sigmoid().clamp(1e-7,1-1e-7)
        return q,w,q @ ((self.v @ w-self.g)**2)

    def objective(self,reward,cost,step,args):
        multiplier=self.dual.clone()
        self.dual.add_(args.dual_lr*cost.detach()).clamp_(min=0)
        return -reward+multiplier*cost

    def diagnostics(self):
        return dict(dual=self.dual.item())
