"""Reconstruct E7 calibration decisions from logged scores without training imports.

A check of proposal generation, policy and serialized state. Does not rerun the
forward passes or authorize training. Smoke runs can never pass calibration.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ARMS=('uniform-fixed','uniform-search','varied-fixed','varied-search')
SEED=67

def matchings(path=(),remaining=(0,0,2,4,2)):
    if len(path)==8:
        yield path
        return
    for j in range(8):
        gap=abs(j-len(path))
        span=min(gap,8-gap)
        if j in path or not remaining[span]:
            continue
        counts=list(remaining)
        counts[span]-=1
        yield from matchings(path+(j,),counts)

def require(ok,description):
    if not ok: raise ValueError(description)

def reconstruct(events,arm,smoke,*,through=None):
    routes=list(matchings())
    require(len(routes)==160,'matching count')
    route=routes[int(np.random.default_rng(27239+SEED).integers(160))]
    times=[1,2,3,4] if smoke else [64,128,192]
    if through is not None:
        require(not smoke and type(through) is int and 0<through<256,'calibration pause step')
        times=[step for step in times if step<=through]
    require([e['step'] for e in events]==times,'search schedule')
    record={0:list(route)}
    changes=0
    for step,e in zip(times,events):
        pool=[p for p in routes if 4<=sum(i==j for i,j in zip(route,p))<=6]
        draws=np.random.default_rng([SEED,step,76531]).choice(len(pool),2,replace=False)
        options=[route]+[pool[i] for i in draws]
        require([list(p) for p in options]==e['candidates'],f'menu at {step}')
        loss=e['losses']
        require(len(loss)==3 and all(math.isfinite(x) and x>=0 for x in loss),'loss')
        idx=0 if arm.endswith('-fixed') else min(range(3),key=loss.__getitem__)
        require(type(e['selected']) is int and e['selected']==idx,f'decision at {step}')
        route=options[idx]
        record[step]=list(route)
        changes+=int(idx!=0)
    return record,changes

def audit(path,arm,smoke):
    hashes={}
    def read(file):
        raw=(path/file).read_bytes()
        hashes[file]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    s=read('spec.json')
    result=read('result.json')
    latest=read('latest.json')
    require(latest['slot'] in ('a','b'),'slot')
    state=read('checkpoints/'+latest['slot']+'/state.json')
    history=read('search.json')
    require(history==state['history'],'serialized history')
    steps,period,seq,micro,n,dim,depth,targets=(6,1,16,2,2,128,6,96) if smoke else (256,64,512,8,16,768,12,12288)
    stage='smoke' if smoke else 'calibrate'
    require(arm in ARMS and (s['stage'],s['arm'],s['seed'])==(stage,arm,SEED),'design')
    require(result['decision']==('fixture' if smoke else 'calibrated') and
            result['job']==f'e7-{stage}-{arm}-s{SEED}','result identity')
    require((s['steps'],s['search_every'],s['micro'],s['tokens_per_step'])==(steps,period,micro,targets),'budget')
    cfg=s['config']
    require((cfg['seq'],cfg['d'],cfg['layers'],cfg['vocab'],cfg['head_dim'])==(seq,dim,depth,8192,64),'shape')
    manifest={'fixture':'synthetic-755'} if smoke else json.loads(Path(__file__).with_name('hashes.json').read_text())
    require(s['data']==manifest,'data hashes')
    if not smoke:
        require(not any((path/f).exists() for f in ['windows.json','cases.json']) and 'losses' not in result,
                'calibration endpoint opened')
    rates=[.5]*8
    if arm.startswith('varied'):
        rates=np.random.default_rng(SEED+7103).permutation([.0625,.25,.75,.9375]*2).tolist()
    require(s['rates']==rates,'rates')
    routes,changes=reconstruct(history,arm,smoke)
    require(routes[0]==s['initial'],'initial')
    require(result['changes']==changes and result['search_targets']==len(history)*18*seq,'search count')
    require(result['params']==s['params'] and s['params']>0 and result['tokens']==steps*targets,'counts')
    final=routes[max(routes)]
    for row in (latest,state,result):
        require(row['step']==steps and row['route']==final,'serialized endpoint')
    means=[]
    for step in range(0,steps+1,period):
        m=read(f'monitor-{step:05}.json')
        require(m['step']==step and m['route']==routes[min(step,max(routes))],'monitor route')
        require(math.isfinite(m['gate_norm']),'gate norm')
        losses=m['losses']
        require(set(losses)=={'english','code','welsh'},'domains')
        scores=np.asarray(list(losses.values()),dtype=float)
        require(scores.shape==(3,n) and np.isfinite(scores).all() and (scores>=0).all(),'monitor losses')
        means.append(float(scores.mean()))
    return dict(arm=arm,params=s['params'],changes=changes,initial=routes[0],final=final,
                surviving=sum(a==b for a,b in zip(routes[0],final)),monitor_means=means,
                evidence_sha256=hashes)

def check(root,smoke):
    runs=[audit(root/arm,arm,smoke) for arm in ARMS]
    require(len({r['params'] for r in runs})==1,'unequal parameters')
    failures=[]
    for r in runs:
        if r['arm'].endswith('-search') and not r['changes']:
            failures.append(r['arm']+' no motion')
        if r['monitor_means'][-1]>r['monitor_means'][0]:
            failures.append(r['arm']+' monitor worse than initialization')
    return dict(stage='smoke' if smoke else 'calibrate',decisions_reconstructed=True,
                calibration_passed=not smoke and not failures,
                failures=failures if not smoke else [],runs=runs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,help='directory with four subdirectories named for arms')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    report=check(args.root,args.smoke)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not args.smoke and not report['calibration_passed']: raise SystemExit(1)
