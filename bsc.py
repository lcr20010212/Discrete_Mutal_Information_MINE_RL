"""Two-use BSC with autonomous policies and a frozen reference MINE."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import xlogy, rel_entr
from policy import Agent, METHOD

from experiment import update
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




def estimate(t, q, w, v, samples):
    """Stratified Monte Carlo; keep derivatives through q, W and both marginals."""
    weighted = q[:, None] * samples
    density = t - ((q[:, None] * t.exp()).sum(0)).log()
    def branch(col):
        conditional = v @ col
        mass = q @ conditional
        correction = (conditional / mass).log()
        return (weighted * col * (density - correction[:, None])).sum() / mass
    return (branch(w) - branch(1-w)) / np.log(2)


def metrics(q, w, v, g, ref):
    q = q / q.sum()
    w = np.clip(w, 0, 1)
    def branch(col):
        j = q[:,None] * v * col
        j /= j.sum()
        return rel_entr(j, j.sum(0)*j.sum(1)[:,None]).sum()/np.log(2)
    z = v @ np.stack([w, 1-w], axis=1)
    leak = (q @ rel_entr(z, q @ z)).sum()/np.log(2)
    true = branch(w)-branch(1-w)
    return dict(true=true, delta=true-ref, I_XZ=max(leak,0.), P_good=q @ z[:,0],
                constraint=q @ ((z[:,0]-g)**2),
                **{'PX_'+s:x for s,x in zip(LABELS,q)},
                **{'Wg_'+s:x for s,x in zip(LABELS,w)},
                **{'We_'+s:1-x for s,x in zip(LABELS,w)})


def run(args):
    v,g,ref = channel(args.p)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    net = JointModel(v,g,args.width).to(args.device)
    agent = Agent(v,g,args).to(args.device)
    actor = torch.optim.Adam(agent.groups(args))
    critic = torch.optim.Adam(net.mine.parameters(), lr=args.mine_lr)
    uniform = net.symbols[0].new_full((4,),.25)
    for _ in range(args.warmup):
        update(net.critic_loss(uniform,args.batch),critic,net.mine.parameters())
    t = net.scores().detach()
    t = t - t.max(0).values
    def sample(n):
        draws = torch.multinomial(net.channel, max(1,n//4), replacement=True)
        return (draws[:,:,None] == torch.arange(4,device=args.device)).float().mean(1)
    rows = []
    with (args.out/'trace.csv').open('w',newline='') as stream:
        for step in range(args.steps+1):
            if step % args.eval_every == 0 or step == args.steps:
                with torch.no_grad():
                    q,w,_ = agent(False)
                    mine = estimate(t,q,w,net.channel,sample(args.eval_batch)).item()
                    row = dict(step=step,mine=mine,**metrics(q.cpu().double().numpy(),
                               w.cpu().double().numpy(),v,g,ref),**agent.diagnostics())
                if not np.isfinite(list(row.values())).all():
                    raise ArithmeticError('Nonfinite evaluation')
                if not rows:
                    writer = csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"{METHOD} {step} J={row['true']:.7f} leakage={row['I_XZ']:.2e} "
                      f"P(g)={row['P_good']:.6f}",flush=True)
            if step == args.steps:
                break
            q,w,context = agent(True)
            reward = estimate(t,q,w,net.channel,sample(args.batch))
            loss = agent.objective(reward,context,step,args)
            update(loss,actor,agent.parameters())
    settings = dict(vars(args),out=str(args.out))
    torch.save(dict(agent=agent.state_dict(),mine=net.mine.state_dict(),settings=settings),
               args.out/'last.pt')
    feasible = [r for r in rows if r['constraint']<=1e-8 and r['I_XZ']<=1e-6]
    result = dict(method=METHOD,settings=settings,reference=ref,target_good=g,final=rows[-1],
                  best_feasible=max(feasible,key=lambda r:r['true'],default=None))
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    from bsc_plot import render
    render(args.out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--p',type=float,default=.1)
    parser.add_argument('--out',type=Path,default=Path('results')/METHOD)
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    for key,value in dict(seed=42,steps=2500,width=64,batch=4096,warmup=1000,
                          eval_every=25,eval_batch=65536,x_lr=.001,w_lr=.002,mine_lr=.001).items():
        parser.add_argument('--'+key.replace('_','-'),type=type(value),default=value)
    Agent.options(parser)
    args=parser.parse_args()
    if min(args.steps,args.width,args.batch-3,args.warmup,args.eval_every,args.eval_batch-3,
           args.x_lr,args.w_lr,args.mine_lr)<=0:
        parser.error('Positive sizes and rates required, batches >= 4')
    if args.device=='auto':
        args.device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    args.out.mkdir(exist_ok=True,parents=True)
    if any(args.out.iterdir()):
        parser.error('Choose an empty --out directory')
    run(args)
