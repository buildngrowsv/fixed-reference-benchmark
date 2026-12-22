"""Two scheduled writes with unit total weight and a full attention bypass."""
from functools import partial
import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
from e3.model import Config, DenseBlock
from e9.data import MODES, BATCH, LENGTH
from e9.oracle import check

WIDTH = 640
DEPTH = 8

def unit(x):
    return mx.fast.rms_norm(x, None, 1e-5)

class Network(nn.Module):
    def __init__(self, adaptive, width=WIDTH, depth=DEPTH):
        super().__init__()
        self.adaptive = adaptive
        self.dim = width
        self.embed = mx.random.normal((72,width)) * .02
        self.pos = mx.random.normal((LENGTH,width)) * .02
        cfg = Config(d=width, layers=depth, vocab=72, seq=LENGTH)
        self.body = [DenseBlock(cfg,(2*depth)**-.5) for _ in range(depth)]
        self.split = mx.zeros((width,8))
        self.head = mx.random.normal((width,32)) * .02

    def prepare(self, tokens):
        x = self.embed[tokens] + self.pos
        for block in self.body[:len(self.body)//2]:
            x,_ = block(x)
        source = unit(x[:,5]) if self.adaptive else mx.ones_like(x[:,5])
        share = mx.sigmoid((source @ self.split) * (self.dim**-.5))
        for block in self.body[len(self.body)//2:-2]:
            x,_ = block(x)
        q = ((tokens==36) | (tokens==37))[:,:,None].astype(mx.float32)
        return x,q,share

    def finish(self,x,q,share,ids,enabled):
        vals = unit(self.embed[ids]).reshape(ids.shape[0],2,8,-1)
        kept = share[:,:,None]*vals[:,0]
        kept = kept + (1-share[:,:,None])*vals[:,1]
        x = x + q * (enabled * .65 * kept.reshape(ids.shape[0],1,-1))
        for block in self.body[-2:]:
            x,_ = block(x)
        return unit((q*x).sum(axis=1)) @ self.head

    def __call__(self,tokens):
        x,q,p = self.prepare(tokens)
        return self.finish(x,q,p,tokens[:,7:9],mx.array(1.))

def build(seed,adaptive,width=WIDTH,depth=DEPTH):
    mx.random.seed(seed)
    net = Network(adaptive,width,depth)
    opt = optim.AdamW(learning_rate=0.,betas=[.9,.95],eps=1e-8,weight_decay=.05,bias_correction=True)
    opt.init(net.trainable_parameters())
    mx.eval(net.parameters(),opt.state)
    return net,opt

def train_step(net,opt):
    def objective(m,x,y):
        z = m(x)
        return nn.losses.cross_entropy(z,y,reduction='mean'), (mx.argmax(z,axis=1)==y).astype(mx.float32).mean()
    vg = nn.value_and_grad(net,objective)
    state = [net.state,opt.state]
    @partial(mx.compile,inputs=state,outputs=state)
    def step(x,y,lr):
        (loss,acc),grad = vg(net,x,y)
        grad,norm=optim.clip_grad_norm(grad,1.)
        opt.learning_rate=lr
        opt.update(net,grad)
        return loss,acc,norm
    return step

def step_once(net,opt,step,x,y,rate):
    values=step(mx.array(x),mx.array(y),mx.array(rate,dtype=mx.float32))
    mx.eval(values,net.parameters(),opt.state)
    values=[float(z.item()) for z in values]
    check(all(math.isfinite(v) for v in values),'nonfinite training')
    return values

def read_batch(net,x,alternates):
    # Keep every recipient in its original row. Donor rows supply only eight scalars.
    n=len(x)
    check(n==BATCH and alternates.shape==(n//8,4),'batch')
    idx=np.arange(n)
    t=mx.array(x)
    h,q,p=net.prepare(t)
    mx.eval(h,q,p)
    shares=np.array(p)
    check(np.isfinite(shares).all() and shares.min()>=0 and shares.max()<=1,'share range')
    check(np.array_equal(shares[::2],shares[1::2]),'query leakage')
    if not net.adaptive:check(np.all(shares==shares[:1]),'fixed varies')
    def score(state,mask,a,ids,on=1.):
        out=net.finish(state,mask,mx.array(a),mx.array(np.ascontiguousarray(ids)),mx.array(on))
        mx.eval(out)
        return np.array(out)
    ids=x[:,7:9].copy()
    z={'native':score(h,q,shares,ids)}
    z['self']=score(h,q,shares.copy(),ids)
    for name,src in [('same',idx^6),('header',idx^4),('cue',idx^2),('other',((idx+16)%n)^2)]:
        z[name]=score(h,q,shares[src],ids)
    z['equal']=score(h,q,np.full_like(shares,.5),ids)
    z['off']=score(h,q,shares,ids,0.)
    for i in range(2):
        for j in range(2):
            new_ids=alternates[idx//8][:,[i,j+2]]
            for k in range(2):
                z[f'bind{i}{j}{k}']=score(h,q,shares[idx^(4 if k else 0)],new_ids)
    # Fresh full recomputation from untouched input, without changing row or batch.
    h2,q2,p2=net.prepare(mx.array(x.copy()))
    mx.eval(h2,q2,p2)
    check(bool(mx.array_equal(h,h2).item()) and bool(mx.array_equal(q,q2).item())
          and np.array_equal(shares,np.array(p2)),'restore prefix')
    z['restore']=score(h2,q2,np.array(p2),ids)
    check(tuple(z)==MODES and np.isfinite(np.stack(list(z.values()))).all(),'output')
    check(all(np.array_equal(z['native'],z[k]) for k in ('self','restore')),'restore scores')
    if not net.adaptive:
        check(all(np.array_equal(z['native'],z[k]) for k in ('same','header','cue','other')),'static leakage')
    return np.stack(list(z.values())),shares
