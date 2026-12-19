"""Replay primitives used in E8 and Control 57."""
import math

import mlx.core as mx
import numpy as np
from e6.replay import sha
from e7.audit_search import require

DOMAINS=('english','code','welsh')


TOL=2e-5


def memory_filter(rates,length):
    # Generate one impulse response per sender by recurrence, then lay it
    # along the lower diagonals. A new window always starts at zero.
    alpha=np.array(rates,dtype=np.float64)
    filt=np.zeros((8,length,length),dtype=np.float32)
    for t in range(length):
        filt[:,t,t]=alpha
    impulse=alpha.copy()
    for k in range(1,length):
        impulse*=1-alpha
        columns=np.arange(length-k)
        filt[:,columns+k,columns]=impulse[:,None]
    return mx.array(filt)


def connect(x,w,route,filt):
    # Preserve the precision of the original arithmetic at BF16 boundaries.
    b,t,d=x.shape
    width=d//8
    z=x.reshape(b,t,8,width).transpose(0,2,1,3)
    def magnitude(a): return mx.sqrt(mx.mean(mx.square(a),axis=-1,keepdims=True)+1e-5)
    scale=magnitude(z)
    gate_logits=mx.sum((z/scale)*w['gate'].reshape(1,8,1,width),axis=-1,keepdims=True)
    gate=mx.sigmoid(gate_logits/math.sqrt(width)+w['bias'].reshape(1,8,1,1))
    trace=filt[None]@z
    # Index receivers individually so that sender/receiver inversion is detectable.
    messages=mx.stack([trace[:,int(sender)] for sender in route],axis=1)
    increment=(gate/8)*scale*(messages/magnitude(messages))
    return (z+increment).transpose(0,2,1,3).reshape(b,t,d)


def predict(w,depth,x,route,filt):
    b,t=x.shape
    h=w['embed'][x]
    d=h.shape[-1]
    dtype=mx.bfloat16
    def linear(v,k):return v@w[k].astype(dtype)
    def norm(v,k):return mx.fast.rms_norm(v,w[k],1e-5).astype(dtype)
    for layer in range(depth):
        if layer==depth//2 and filt is not None:
            h=connect(h,w,route,filt)
        k='blocks.'+str(layer)+'.'
        qkv=linear(norm(h,k+'n1'),k+'wqkv')
        q,key,v=[a.reshape(b,t,d//64,64).transpose(0,2,1,3) for a in mx.split(qkv,3,axis=-1)]
        def position(u):
            return mx.fast.rope(u,64,traditional=False,base=10000.,scale=1.,offset=0)
        attn=mx.fast.scaled_dot_product_attention(position(q),position(key),v,scale=.125,mask='causal')
        h=h+linear(attn.transpose(0,2,1,3).reshape(b,t,d),k+'wo').astype(mx.float32)
        u,v=mx.split(linear(norm(h,k+'n2'),k+'wgu'),2,axis=-1)
        h=h+linear((mx.sigmoid(u)*u)*v,k+'wd').astype(mx.float32)
    return linear(norm(h,'norm'),'unembed')


def inputs(spec,data,fixture):
    if fixture:
        require(spec['data']=={'fixture':'synthetic-755'},'fixture source')
        rng=np.random.default_rng(755)
        rng.integers(0,8192,size=(6,6,17),dtype=np.int32)
        return {d:rng.integers(0,8192,(4,17),dtype=np.int32)[2:] for d in DOMAINS}
    require(data is not None,'missing main data')
    panel={}
    for d in DOMAINS:
        file=data/(d+'.val.u32')
        require(sha(file)==spec['data'][file.name],'validation digest')
        panel[d]=np.fromfile(file,dtype='<u4').reshape(64,513)[16:].astype(np.int32)
    return panel
