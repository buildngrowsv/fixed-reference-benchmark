"""Paired E6 secondary estimates. Require two full, independently verified learned runs."""
import json,sys
from pathlib import Path
import numpy as np

DOMAINS=('english','code','welsh')
ORIGINAL={'native','off','equal','rotate','reverse'}
ALL=ORIGINAL|{'attenuate','magnitude_only','direction_only','zero_input','zero_middle',
              'zero_prior','swap_input','restored'}
def load(name):
    return json.loads(Path(name).read_text())

def panel(report,seed,manifest):
    if report['fixture'] or not report['verified'] or report['seed']!=seed or report['data']!=manifest:
        raise ValueError('unverified or mismatched seed')
    if report['run']!=f'e6-1b-learned-{seed}' or set(report['cases'])!=ORIGINAL:
        raise ValueError('incorrect control set or source')
    for c in report['cases'].values():
        if c['n']!=144 or c['outside'] or not 0<=c['max_abs']<=2e-5:
            raise ValueError('verification discrepancy')
    values={k:np.array(x,dtype=np.float64) for k,x in report['windows'].items()}
    if set(values)!=ALL or any(x.shape!=(3,48) or not np.isfinite(x).all() for x in values.values()):
        raise ValueError('missing or invalid windows')
    if not np.array_equal(values['native'],values['restored']): raise ValueError('restoration')
    return values

def interval(x):
    return np.quantile(x,[.025,.975]).tolist()

def summarize(values,mask):
    rng=np.random.default_rng(61044)
    active=[np.flatnonzero(keep) for keep in mask]
    if any(len(a)<2 for a in active): raise ValueError('insufficient rows')
    index=[rng.choice(a,(10000,len(a))) for a in active]
    table={}
    draws={}
    for k,x in values.items():
        delta=x-values['native']
        mu=[float(delta[i,a].mean()) for i,a in enumerate(active)]
        draws[k]=sum(delta[i,j].mean(axis=1) for i,j in enumerate(index))/3
        table[k]=dict(mean=float(np.mean(mu)),interval=interval(draws[k]),domain=dict(zip(DOMAINS,mu)))
    off=table['off']
    eligible=off['mean']>=.01 and off['interval'][0]>0
    summary=dict(delta=table,eligible=eligible,windows=list(map(len,active)),ratio=None,ratio_interval=None)
    if eligible:
        summary['ratio']=1-table['attenuate']['mean']/off['mean']
        if np.all(draws['off']>0):
            summary['ratio_interval']=interval(1-draws['attenuate']/draws['off'])
    return summary

def classify(results):
    if any(r['ratio_interval'] is None for r in results): return 'unresolved'
    if all(r['ratio']>=.75 and r['ratio_interval'][0]>.5 for r in results):
        return 'predominantly scalar recovery'
    if all(r['ratio_interval'][1]<.5 for r in results): return 'less than half recovered'
    return 'unresolved'

def analyze(first,second,audit):
    if first['model_sha256']==second['model_sha256']: raise ValueError('duplicate checkpoint')
    panels={k:panel(report,k,audit['data']) for k,report in [(61,first),(62,second)]}
    results={}
    for n in (None,64,32):
        keep=np.ones((3,48),dtype=bool) if not n else np.array(
            [[v['matched']==0 for v in audit['matches'][str(n)][d][16:]] for d in DOMAINS])
        if keep.shape!=(3,48): raise ValueError('overlap dimensions')
        scores={seed:summarize(v,keep) for seed,v in panels.items()}
        verdict=classify(scores.values())
        if not all(r['eligible'] for r in scores.values()):
            for v in scores.values(): v['ratio']=v['ratio_interval']=None
        results['primary' if n is None else f'exclude{n}']=dict(seeds=scores,decision=verdict)
    return results
if __name__=='__main__':
    print(json.dumps(analyze(*map(load,sys.argv[1:])),indent=2))
