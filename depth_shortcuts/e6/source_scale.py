"""Describe the scale of the added E6 signals on saved monitoring probes only.
All ratios divide a source's weighted contribution by the pre-junction RMS.
They are not fractions of variance explained, because the signals can correlate.
"""
import json,hashlib,sys
from pathlib import Path
import numpy as np

def rms(a):
    return np.sqrt(np.mean(a*a,axis=(-1,-2)))

def describe(folder):
    spec=json.loads((folder/'spec.json').read_text())
    if spec['arm']!='learned': raise ValueError('learned weights required')
    d=spec['config']['d']
    depth=spec['config']['layers']
    rows=[]
    text=None
    for p in sorted(folder.glob('probe-*.npz')):
        step=int(p.stem.split('-')[-1])
        with np.load(p) as r:
            states=r['states'].astype(np.float64)
            routes=r['routes'].astype(np.float64)
            if text is None: text=r['tokens']
            if not np.array_equal(text,r['tokens']): raise ValueError('different probe tokens')
        if states.shape!=(depth+1,72,d) or routes.shape!=((depth-1)//4,d//64,3):
            raise ValueError('wrong shape')
        if not np.isfinite(states).all() or not np.allclose(routes.sum(-1),1) or routes.min()<0:
            raise ValueError('invalid probe')
        junctions=[]
        for q,w in enumerate(routes):
            i=4*(q+1)
            x=states[i]
            source=states[[0,i//2,i-1]]
            scale=np.repeat(w.T,64,axis=-1)[:,None,:]
            z=.25*source*scale
            base=rms(x)
            if base<=0: raise ValueError('invalid RMS')
            junctions.append(dict(depth=i,weights=w.mean(axis=0).tolist(),
                     signal_to_residual=(rms(z)/base).tolist(),
                     summed_signal_to_residual=float(rms(z.sum(axis=0))/base)))
        rows.append(dict(step=step,probe_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         weights=routes.mean(axis=(0,1)).tolist(),
                         signal_to_residual=np.mean([j['signal_to_residual'] for j in junctions],axis=0).tolist(),
                         junctions=junctions))
    if not rows or rows[0]['step']!=0 or not np.allclose(rows[0]['weights'],1/3): raise ValueError('initialization')
    return dict(size=spec['size'],seed=spec['seed'],columns=['input','middle','prior'],positions=72,
                rows=rows,token_digest=hashlib.sha256(text.tobytes()).hexdigest())
if __name__=='__main__':
    payload=[describe(Path(p)) for p in sys.argv[1:]]
    if len({r['token_digest'] for r in payload})!=1: raise ValueError('probe inputs differ')
    print(json.dumps(payload,indent=2))
