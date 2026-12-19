"""Two read-only decoders with the same fixed pair width and intervention site."""
from dataclasses import dataclass
import math
import mlx.core as mx
import numpy as np

from control57.panel import bounds, check


@dataclass
class Site:
    incoming: mx.array
    scale: mx.array
    direction: mx.array
    gates: mx.array
    n: int


def aligned(x):
    # Only unreachable trailing states. No vocabulary lookup or leading padding.
    check(x.shape in ((2,15,2048),(2,27,2048)),'sequence layout')
    return mx.pad(x,((0,0),(0,32-x.shape[1]),(0,0)))


def array(x):
    return np.array(x.astype(mx.float32),copy=True)


class Module:
    def __init__(self,w,route,rates,depth):
        from e3.model import Config
        from e7.model import Routed, kernels
        self.net = Routed(Config(d=2048,layers=depth),'uniform-search',71)
        self.net.load_weights(list(w.items()),strict=True)
        self.net._kernel = kernels(np.array(rates),32)
        self.route = mx.array(route,dtype=mx.int32)
        self.split = depth//2
        self.limits = bounds(array(self.net.gate),array(self.net.bias))

    def capture(self,ids):
        from e7.model import rms, traces
        x = aligned(self.net.embed[mx.array(ids)])
        for block in self.net.blocks[:self.split]:
            x,_ = block(x)
        z = x.reshape(2,32,8,256).transpose(0,2,1,3)
        mag = rms(z)
        g = mx.sigmoid((z/mag*self.net.gate[None,:,None,:]).sum(axis=-1,keepdims=True)
                       /16 + self.net.bias[None,:,None,None])
        m = mx.take(traces(z,self.net._kernel),self.route,axis=1)
        return Site(z,mag,m/rms(m),g,ids.shape[1])

    def decode(self,site,override):
        g = site.gates
        if override is not None:
            g = mx.concatenate([g[:,:,:site.n-1,:],mx.array(override)[:,:,None,None],g[:,:,site.n:,:]],axis=2)
        u = .125*g*site.scale*site.direction
        z = site.incoming+u
        x = z.transpose(0,2,1,3).reshape(2,z.shape[2],2048)
        for block in self.net.blocks[self.split:]:
            x,_ = block(x)
        x = mx.fast.rms_norm(x,self.net.norm,1e-5).astype(mx.bfloat16)
        y = x @ self.net.unembed.astype(mx.bfloat16)
        return y[:,site.n-1],u[:,:,site.n-1],z[:,:,site.n-1]


class Flat:
    def __init__(self,w,route,rates,depth):
        from e7.replay import memory_filter
        self.w,self.senders,self.depth = w,route,depth
        self.filter = memory_filter(rates,32)
        self.limits = bounds(array(w['gate']),array(w['bias']))

    def blocks(self,h,indices):
        b,t,d = h.shape
        def rope(a):
            return mx.fast.rope(a,64,traditional=False,base=10000.,scale=1.,offset=0)
        for layer in indices:
            p = f'blocks.{layer}.'
            def project(v,key):
                return v @ self.w[p+key].astype(mx.bfloat16)
            def norm(key):
                return mx.fast.rms_norm(h,self.w[p+key],1e-5).astype(mx.bfloat16)
            qkv = project(norm('n1'),'wqkv')
            q,k,v = [a.reshape(b,t,32,64).transpose(0,2,1,3) for a in mx.split(qkv,3,axis=-1)]
            attn = mx.fast.scaled_dot_product_attention(rope(q),rope(k),v,scale=.125,mask='causal')
            h = h+project(attn.transpose(0,2,1,3).reshape(b,t,d),'wo').astype(mx.float32)
            a,beta = mx.split(project(norm('n2'),'wgu'),2,axis=-1)
            h = h+project((mx.sigmoid(a)*a)*beta,'wd').astype(mx.float32)
        return h

    def capture(self,ids):
        w = self.w
        x = w['embed'][mx.array(ids)]
        h = self.blocks(mx.concatenate([x,mx.zeros((2,32-ids.shape[1],2048))],axis=1),
                        range(self.depth//2))
        n = ids.shape[1]
        x = h.reshape(2,32,8,256).transpose(0,2,1,3)
        def mag(a):
            return mx.sqrt(mx.mean(mx.square(a),axis=-1,keepdims=True)+1e-5)
        r = mag(x)
        score = mx.sum((x/r)*w['gate'].reshape(1,8,1,256),axis=-1,keepdims=True)
        g = mx.sigmoid(score/math.sqrt(256)+w['bias'].reshape(1,8,1,1))
        memory = self.filter[None] @ x
        m = mx.stack([memory[:,s] for s in self.senders],axis=1)
        return Site(x,r,m/mag(m),g,n)

    def decode(self,site,override):
        g = site.gates
        if override is not None:
            g = mx.where((mx.arange(g.shape[2])==site.n-1)[None,None,:,None],
                         mx.array(override).reshape(2,8,1,1),g)
        delta = (g/8)*site.scale*site.direction
        states = site.incoming+delta
        h = states.transpose(0,2,1,3).reshape(2,-1,2048)
        h = self.blocks(h,range(self.depth//2,self.depth))
        h = mx.fast.rms_norm(h,self.w['norm'],1e-5).astype(mx.bfloat16)
        out = h @ self.w['unembed'].astype(mx.bfloat16)
        return out[:,site.n-1],delta[:,:,site.n-1],states[:,:,site.n-1]


def gates(site):
    g = array(site.gates[:,:,site.n-1,0])
    check(g.shape==(2,8) and np.isfinite(g).all(),'gate capture')
    return g.astype('d')


def messages(site):
    size = array(site.scale[:,:,site.n-1]).astype('d')/8
    return size*array(site.direction[:,:,site.n-1]).astype('d')


def predict(reader,site,edit=None):
    if edit is not None:
        check(edit.shape==(2,8) and edit.dtype==np.float32,'override shape or dtype')
    tensors = reader.decode(site,edit)
    mx.eval(*tensors)
    y,delta,state = map(array,tensors)
    check(y.shape==(2,8192) and state.shape==delta.shape==(2,8,256)
          and all(np.isfinite(a).all() for a in (y,delta,state)),'decode outputs')
    return y,delta,state
