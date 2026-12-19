"""Persistent, degree- and span-preserving sparse connections with causal state."""
import itertools
from functools import lru_cache
import numpy as np
import mlx.core as mx
from e3.model import Model

N=8
ARMS=('dense','uniform-fixed','uniform-search','uniform-random',
      'varied-fixed','varied-search','varied-random')
def valid(p):
    if sorted(p)!=list(range(N)): return False
    s=[min((x-i)%N,(i-x)%N) for i,x in enumerate(p)]
    return sorted(s)==[2,2,3,3,3,3,4,4]

@lru_cache(maxsize=1)
def bank():
    return tuple(p for p in itertools.permutations(range(N)) if valid(p))

def initial(seed):
    rng=np.random.default_rng(seed+27239)
    routes=bank()
    return routes[int(rng.integers(len(routes)))]

def proposals(seed,step,current):
    current=tuple(current)
    if not valid(current): raise ValueError('invalid matching')
    near=[p for p in bank() if 2<=sum(x!=y for x,y in zip(current,p))<=4]
    rng=np.random.default_rng([seed,step,76531])
    a,b=rng.choice(len(near),size=2,replace=False)
    return current,near[a],near[b]

def select(policy,losses,seed,step):
    if len(losses)!=3 or not np.isfinite(losses).all(): raise ValueError('invalid search scores')
    if policy=='search': return int(np.argmin(losses))
    if policy=='random': return int(np.random.default_rng([seed,step,399]).integers(3))
    if policy=='fixed': return 0
    raise ValueError(policy)

def rates(seed,varied):
    if not varied: return np.full(N,.5,dtype=np.float32)
    return np.random.default_rng(seed+7103).permutation(
        np.array([1/16,1/4,3/4,15/16]*2,dtype=np.float32))

def kernels(alpha,seq):
    # Zero-start leaky state unrolled exactly as a lower-triangular linear operator.
    lag=np.arange(seq)[:,None]-np.arange(seq)[None,:]
    a=alpha[:,None,None].astype(np.float64)
    return mx.array(np.where(lag>=0,a*(1-a)**np.maximum(lag,0),0).astype(np.float32))

def traces(h,kernel):
    t=h.shape[2]
    return kernel[None,:,:t,:t]@h

def rms(x):
    return mx.sqrt((x*x).mean(axis=-1,keepdims=True)+1e-5)

class Routed(Model):
    def __init__(self,cfg,arm,seed):
        super().__init__(cfg)
        if arm not in ARMS or cfg.d%N: raise ValueError('unsupported shape or arm')
        self.arm=arm
        self._start=initial(seed)
        self._dense=arm=='dense'
        if not self._dense:
            self.gate=mx.zeros((N,cfg.d//N))
            self.bias=mx.zeros((N,))
            self._kernel=kernels(rates(seed,arm.startswith('varied')),cfg.seq)

    def branch(self,x,route,mode):
        b,t,d=x.shape
        h=x.reshape(b,t,N,-1).transpose(0,2,1,3)
        mag=rms(h)
        gate=mx.sigmoid((h/mag*self.gate[None,:,None,:]).sum(axis=-1,keepdims=True)
                        /(d//N)**.5+self.bias[None,:,None,None])
        k=self._kernel
        if mode=='uniform': k=kernels(rates(0,False),t)
        if mode=='shift_rates': k=mx.concatenate([k[1:],k[:1]],axis=0)
        memory=traces(h,k)
        z=mx.take(memory,route,axis=1)
        result=h+.125*gate*mag*(z/rms(z))
        return result.transpose(0,2,1,3).reshape(b,t,d)

    def hidden(self,ids,remove=None,keep_states=False,upto=None):
        # A dynamic integer input carries matching IDs through compiled gradients.
        route,mode=(mx.array(self._start),None) if remove is None else remove
        x=self.embed[ids]
        past=[x] if keep_states else None
        for i,block in enumerate(self.blocks[:upto]):
            if i==self.c.layers//2 and not self._dense and mode!='off':
                x=self.branch(x,route,mode)
            x,_=block(x)
            if keep_states: past.append(x)
        return x,mx.array(0.),past
