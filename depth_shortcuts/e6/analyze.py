"""E6 paired inference contrasts. Require matching data, seeds, arms and scored endpoints."""
import argparse, json
from pathlib import Path
import numpy as np

DOMAINS=('english','code','welsh')
ARMS={'dense':('native',),'fixed':('native','off'),
      'learned':('native','off','equal','rotate','reverse')}
TRIALS=[('1b',61),('1b',62),('260m',61),('98m',61),('34m',61)]
REVISION='8be226c72973742c9db4c3fdb9ff064c6d3c7ce2'
def read(p):
    return json.loads(p.read_text())

def collect(root,size,seed,hashes):
    panel={}
    ref=None
    for arm,modes in ARMS.items():
        path=root/f'e6-{size}-{arm}-s{seed}'
        spec=read(path/'spec.json')
        result=read(path/'result.json')
        expected=dict(data=hashes,arm=arm,size=size,seed=seed,steps=4096,tokens_per_step=12288)
        if any(spec[k]!=v for k,v in expected.items()): raise ValueError(f'{path} configuration')
        if result['decision']!='scored' or result['step']!=4096 or result['tokens']!=50331648:
            raise ValueError(f'{path} incomplete')
        if result['params']!=spec['params']: raise ValueError(f'{path} parameter count')
        if (path/'receipt.json').exists():
            receipt=read(path/'receipt.json')
            if receipt['status']!='done' or receipt['revision']!=REVISION: raise ValueError(f'{path} receipt')
        elif (path/'revision.txt').read_text().strip()!=REVISION: raise ValueError(f'{path} revision')
        config=(spec['config'],spec['micro'])
        if ref and ref!=config: raise ValueError(f'{path} mismatched')
        ref=config
        scores=read(path/'windows.json')
        if set(scores)!=set(modes): raise ValueError(f'{path} controls')
        for mode in modes:
            x=np.array([scores[mode][d] for d in DOMAINS])
            if x.shape!=(3,48) or not np.isfinite(x).all() or not np.isclose(x.mean(),result['losses'][mode]):
                raise ValueError(f'{path} invalid endpoint')
            panel[arm+'.'+mode]=x
    return panel

def analyze(panel,include):
    rng=np.random.default_rng(606)
    valid=[np.flatnonzero(m) for m in include]
    if any(len(r)<2 for r in valid): raise ValueError('insufficient windows')
    samples=[rng.choice(r,size=(10000,len(r))) for r in valid]
    def contrast(x):
        domains={d:float(x[j,valid[j]].mean()) for j,d in enumerate(DOMAINS)}
        draw=sum(x[j,s].mean(axis=1) for j,s in enumerate(samples))/3
        return dict(nats=float(np.mean(list(domains.values()))),domains=domains,
                    interval95=np.quantile(draw,[.025,.975]).tolist())
    pairs={'dense_minus_learned':('dense.native','learned.native'),
           'fixed_minus_learned':('fixed.native','learned.native'),
           'dense_minus_fixed':('dense.native','fixed.native'),
           'fixed_off_minus_native':('fixed.off','fixed.native')}
    for mode in ARMS['learned'][1:]:
        pairs['learned_'+mode+'_minus_native']=('learned.'+mode,'learned.native')
    return dict(windows=dict(zip(DOMAINS,map(len,valid))),
                means={k:contrast(x)['nats'] for k,x in panel.items()},
                contrasts={k:contrast(panel[a]-panel[b]) for k,(a,b) in pairs.items()})

def classify(stats):
    tests=[stats[f'1b-s{s}']['contrasts'][key] for s in (61,62)
           for key in ('dense_minus_learned','fixed_minus_learned')]
    if all(t['nats']>=.01 and t['interval95'][0]>0 for t in tests): return 'learned advantage'
    if all(t['nats']<=-.01 and t['interval95'][1]<0 for t in tests): return 'controls favored'
    return 'mixed or inconclusive'

def main(root,audit):
    overlap=read(audit)
    stats={}
    panels={(size,seed):collect(root,size,seed,overlap['data']) for size,seed in TRIALS}
    for scope,n in [('primary',None),('exclude64',64),('exclude32',32)]:
        mask=np.ones((3,48),dtype=bool) if n is None else np.array(
            [[s['matched']==0 for s in overlap['matches'][str(n)][d][16:]] for d in DOMAINS])
        scores={f'{a}-s{b}':analyze(p,mask) for (a,b),p in panels.items()}
        stats[scope]=dict(runs=scores,primary_1b=classify(scores))
    return stats
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('audit',type=Path)
    args=parser.parse_args()
    print(json.dumps(main(args.root,args.audit),indent=2))
