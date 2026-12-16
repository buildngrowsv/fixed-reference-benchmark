"""Descriptive only. Decompose E6 route changes on the 72 stored monitoring positions.

No model execution. A local perturbation holds all incoming states fixed, hence is
not the downstream effect of intervening at several junctions during inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

REV='8be226c72973742c9db4c3fdb9ff064c6d3c7ce2'
MARKS=[round(i*4096/9) for i in range(10)]
SHAPES={'1b':(20,2048),'260m':(12,1280),'98m':(12,768),'34m':(8,512)}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def partition(weights):
    # Sum squared departures from the common starting coefficients, accounting
    # for all sources, junctions and 64-channel groups with equal weight.
    w=weights.astype(np.float64)
    delta=w-float(np.float32(1/3))
    per_junction=delta.mean(axis=1,keepdims=True)
    shared=per_junction.mean(axis=0,keepdims=True)
    ss=lambda a: float(np.broadcast_to(a,w.shape).ravel() @ np.broadcast_to(a,w.shape).ravel())
    total=ss(delta)
    parts={'shared':ss(shared),'junction':ss(per_junction-shared),'group':ss(delta-per_junction)}
    need(np.isclose(sum(parts.values()),total,rtol=1e-11,atol=1e-24),'decomposition')
    return dict(squared_change=total,fractions={k:v/total for k,v in parts.items()} if total else None,
                mean_weights=w.mean(axis=(0,1)).tolist())


def changes(states,weights):
    # RMS change in the local residual addition divided by RMS of x at that
    # junction. Aggregate by RMS over junctions, without propagation.
    w=weights.astype(np.float64)
    cases={'equal':np.full_like(w,float(np.float32(1/3))),
           'reverse':w[:,::-1,:],'rotate':w[:,:,[1,2,0]],
           'junction_mean':np.broadcast_to(w.mean(axis=1,keepdims=True),w.shape)}
    sums={mode:0. for mode in cases}
    for j in range(len(w)):
        i=4*(j+1)
        source=states[[0,i//2,i-1]].astype(np.float64).reshape(3,72,len(w[j]),64)
        norm2=float(np.square(states[i],dtype=np.float64).sum())
        need(norm2>0,'zero residual')
        for mode,alt in cases.items():
            dx=.25*np.einsum('gs,stgc->tgc',alt[j]-w[j],source)
            sums[mode]+=float(np.square(dx).sum())/norm2
    return {mode:float(np.sqrt(v/len(w))) for mode,v in sums.items()}


def verify_final(p,w):
    with p.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        need(0<size<16*1024**2,'tensor header')
        info=json.loads(f.read(size))['links']
        begin,end=info['data_offsets']
        need(info['dtype']=='F32' and info['shape']==list(w.shape) and
             0<=begin<end and end-begin==w.size*4,'coefficient metadata')
        f.seek(8+size+begin)
        a=np.frombuffer(f.read(end-begin),dtype='<f4').reshape(w.shape).astype(np.float64)
    t=np.exp(8*(a-a.max(axis=-1,keepdims=True)))
    error=float(np.max(np.abs(w-t/t.sum(axis=-1,keepdims=True))))
    need(error<1e-6,'checkpoint differs from final probe')
    return error


def analyze(run,include_routes=False):
    def read(name): return json.loads((run/name).read_text())
    spec=read('spec.json')
    size,seed=spec['size'],spec['seed']
    layers,width=SHAPES[size]
    need(spec['arm']=='learned' and (seed==61 or (seed==62 and size=='1b')),'design')
    need(run.name==f'e6-{size}-learned-s{seed}','run identity')
    if (run/'receipt.json').is_file():
        rc=read('receipt.json')
        need((rc['job'],rc['status'],rc['revision'])==(run.name,'done',REV),'receipt')
    else:
        need((run/'revision.txt').read_text().strip()==REV,'revision')
    result=read('result.json')
    latest=read('latest.json')
    need(result['decision']=='scored' and result['step']==spec['steps']==latest['step']==4096 and
         latest['slot'] in ('a','b') and result['tokens']==50331648,'incomplete')
    folder=run/'checkpoints'/latest['slot']
    need(json.loads((folder/'state.json').read_text())['step']==4096,'state')
    rows=[]
    token_hash=None
    for step in MARKS:
        path=run/f'probe-{step:05}.npz'
        h=digest(path)
        with np.load(path,allow_pickle=False) as data:
            states,w,tokens=data['states'],data['routes'],data['tokens']
        need(digest(path)==h and states.shape==(layers+1,72,width) and states.dtype==np.float16
             and np.isfinite(states).all(),'probe')
        need(w.shape==((layers-1)//4,width//64,3) and w.dtype==np.float32 and np.isfinite(w).all()
             and np.all(w>=0.) and np.allclose(w.sum(axis=2),1.,atol=2e-7,rtol=0),'weights')
        if step==0: need(np.all(w==np.float32(1/3)),'initial')
        current=hashlib.sha256(tokens.tobytes()).hexdigest()
        if token_hash is None: token_hash=current
        need(tokens.shape==(3,24) and current==token_hash,'probe inputs')
        row=dict(step=step,probe_sha256=h,**partition(w),relative_local_rms=changes(states,w))
        if include_routes: row['routes']=w.tolist()
        rows.append(row)
    err=verify_final(folder/'params.safetensors',w)
    return dict(run=run.name,token_sha256=token_hash,final_max_abs_error=err,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--include-routes',action='store_true',help='For private independent arithmetic checks')
    args=parser.parse_args()
    out=[analyze(p,args.include_routes) for p in args.runs]
    need(len({r['token_sha256'] for r in out})==1,'different probes')
    print(json.dumps(out,allow_nan=False))
