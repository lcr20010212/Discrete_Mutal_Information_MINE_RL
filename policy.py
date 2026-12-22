"""Learn a support with conditional Bernoulli sampling and REINFORCE."""
import torch
import numpy as np
from bounds import vertices
from model import scorer

METHOD='hard'


class Agent(torch.nn.Module):
    @staticmethod
    def options(parser):
        parser.add_argument('--mask-lr',type=float,default=.002)

    def __init__(self,v,g,args):
        super().__init__()
        self.register_buffer('symbols',torch.eye(4))
        self.register_buffer('baseline',torch.tensor(0.))
        self.v,self.g=v,g
        self.cache={}
        self.x=scorer(4,args.width)
        self.w=scorer(4,args.width)
        self.selector=scorer(4,args.width)

    def groups(self,args):
        return [dict(params=self.x.parameters(),lr=args.x_lr),
                dict(params=self.w.parameters(),lr=args.w_lr),
                dict(params=self.selector.parameters(),lr=args.mask_lr)]

    def probabilities(self):
        return .025+.95*self.selector(self.symbols).sigmoid()

    def forward(self,training):
        rho=self.probabilities()
        if training:
            # Sample independent Bernoulli bits conditional on at least two successes.
            with torch.no_grad():
                while True:
                    draws=torch.rand(64,4,device=rho.device)<rho
                    valid=draws[draws.sum(1)>=2]
                    if len(valid):
                        mask=valid[0]
                        break
        else:
            mask=rho>=.5
            if mask.sum()<2:
                mask[rho.topk(2).indices]=True
        p0=(1-rho).prod()
        p1=p0*(rho/(1-rho)).sum()
        logp=torch.where(mask,rho,1-rho).log().sum()-torch.log1p(-p0-p1)
        ids=tuple(mask.nonzero().flatten().tolist())
        if ids not in self.cache:
            points=np.stack(vertices(self.v[list(ids)],self.g))
            self.cache[ids]=self.symbols.new_tensor(points)
        points=self.cache[ids]
        q=self.x(self.symbols).masked_fill(~mask,-torch.inf).softmax(0)
        w=self.w(points).softmax(0) @ points
        return q,w,logp

    def objective(self,reward,logp,step,args):
        advantage=reward.detach()-self.baseline
        self.baseline.lerp_(reward.detach(),.05)
        return -reward-advantage*logp

    def diagnostics(self):
        return dict(zip(['rho_00','rho_01','rho_10','rho_11'],self.probabilities().tolist()))
