"""Independent E6 paired bootstrap for diagnostics. Never issues the main verdict.

Use a folder with one subdirectory per verified endpoint and the overlap audit.
Weights are counted per window before taking the paired, domain-balanced means.
No model, token data, network, or training modules required.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
import numpy as np

DOMAINS=('english','code','welsh')
REV='8be226c72973742c9db4c3fdb9ff064c6d3c7ce2'
MODES={'dense':('native',),'fixed':('native','off'),'learned':('native','off','equal','rotate','reverse')}

def check(ok,message):
    if not ok: raise ValueError(message)

def read(p): return json.loads(p.read_text())

def endpoint(root,arm,size,seed,manifest):
    name=f'e6-{size}-{arm}-s{seed}'
    d=root/name
    spec=read(d/'spec.json')
    result=read(d/'result.json')
    replay=read(d/'replay.json')
    if (d/'receipt.json').is_file():
        r=read(d/'receipt.json')
        check((r['job'],r['revision'],r['status'])==(name,REV,'done'),'receipt')
    else:
        check((d/'revision.txt').read_text().strip()==REV,'revision')
    check((spec['arm'],spec['size'],spec['seed'],spec['data'])==(arm,size,seed,manifest),'unmatched spec')
    check(spec['steps']==result['step']==4096 and spec['tokens_per_step']==12288 and
          result['decision']=='scored' and result['tokens']==50331648 and spec['params']==result['params'],'budget')
    check(replay['verified'] and not replay['fixture'] and
          replay['run']==result['job']==f'e6-{size}-{arm}-{seed}','replay')
    raw=(d/'windows.json').read_bytes()
    check(replay['endpoint_sha256']==hashlib.sha256(raw).hexdigest(),'endpoint hash')
    windows=json.loads(raw)
    check(set(windows)==set(MODES[arm])==set(result['losses'])==set(replay['cases']),'missing mode')
    panel={}
    for mode,scores in windows.items():
        case=replay['cases'][mode]
        check(case['n']==144 and case['outside']==0 and 0<=case['max_abs']<=2e-5,'drift')
        check(set(scores)==set(DOMAINS),'domains')
        x=np.array([scores[d] for d in DOMAINS],dtype=float)
        check(x.shape==(3,48) and np.isfinite(x).all() and
              abs(fmean(x.ravel())-result['losses'][mode])<1e-7,'window data')
        panel[arm+'.'+mode]=x
    return panel,(spec['config'],spec['micro']),replay['model_sha256']

def bounds(draws):
    # Linear interpolation at the same empirical quantiles as the registration.
    seq=sorted(draws)
    def interp(p):
        x=p*(len(seq)-1)
        i=int(x)
        return float(seq[i]+(x-i)*(seq[i+1]-seq[i]))
    return [interp(.025),interp(.975)]

def estimate(panel,mask):
    rng=np.random.default_rng(606)
    contrasts={}
    for arm,cases in MODES.items():
        for mode in cases[1:]:
            if arm+'.native' in panel:
                contrasts[arm+'_'+mode+'_minus_native']=panel[arm+'.'+mode]-panel[arm+'.native']
    for a,b in [('dense','fixed'),('dense','learned'),('fixed','learned')]:
        if a+'.native' in panel and b+'.native' in panel:
            contrasts[a+'_minus_'+b]=panel[a+'.native']-panel[b+'.native']
    check(contrasts,'no contrast')
    names=list(contrasts)
    draws=np.zeros((10000,len(names)),dtype=float)
    means={name:{} for name in names}
    counts={}
    for i,domain in enumerate(DOMAINS):
        n=int(mask[i].sum())
        check(2<=n<=48,'insufficient windows')
        counts[domain]=n
        values=np.column_stack([contrasts[k][i,mask[i]] for k in names])
        for k,column in zip(names,values.T):
            means[k][domain]=fmean(column)
        # Each row stores multiplicities, shared across all contrasts.
        idx=rng.integers(0,n,size=(10000,n),dtype=np.int64)
        bins=(idx+np.arange(10000)[:,None]*n).ravel()
        weights=np.bincount(bins,minlength=10000*n).reshape(10000,n)
        draws+=(weights@values)/(n*3)
    return dict(windows=counts,contrasts={name:dict(nats=fmean(means[name].values()),
                domains=means[name],interval95=bounds(draws[:,i])) for i,name in enumerate(names)})

def calculate(root,audit,size,seed,arms):
    check((size,seed) in [('1b',61),('1b',62),('34m',61),('98m',61),('260m',61)],'unregistered pair')
    check(len(arms)>=2 and len(set(arms))==len(arms),'distinct arms required')
    panel={}
    hashes={}
    first=None
    for arm in arms:
        scores,settings,h=endpoint(root,arm,size,seed,audit['data'])
        if first is None: first=settings
        check(first==settings and h not in hashes.values(),'unmatched model')
        hashes[arm]=h
        panel.update(scores)
    out=dict(size=size,seed=seed,arms=list(arms),model_sha256=hashes,draws=10000,rng=606)
    for scope,n in [('primary',None),('exclude64',64),('exclude32',32)]:
        mask=np.ones((3,48),dtype=bool) if not n else np.array([
             [row['matched']==0 for row in audit['matches'][str(n)][d][16:]] for d in DOMAINS])
        check(mask.shape==(3,48),'row exclusions')
        out[scope]=estimate(panel,mask)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('audit',type=Path)
    parser.add_argument('size',choices=['34m','98m','260m','1b'])
    parser.add_argument('seed',type=int)
    parser.add_argument('arms',nargs='+',choices=list(MODES))
    args=parser.parse_args()
    print(json.dumps(calculate(args.root,read(args.audit),args.size,args.seed,args.arms),indent=2,allow_nan=False))
