"""CPU-only reconstruction of the E8 graph. Never evaluate a training model."""
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from e7.audit_search import matchings,require

ARMS=('uniform-search','varied-search','uniform-random','varied-random')
SEED=68


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=4)
def reference(seed):
    # Enumerate each receiver/sender subset independently. Find completions of
    # each candidate via the residual multiset of spans on the other side.
    from collections import Counter
    def distances(receivers,senders):
        return tuple(sorted(min((i-j)%8,(j-i)%8) for i,j in zip(receivers,senders)))
    def other(part):
        return tuple(sorted(set(range(8))-set(part)))
    target=Counter((2,2,3,3,3,3,4,4))
    pairs=[]
    for lhs in itertools.combinations(range(8),4):
        rhs=other(lhs)
        for send in itertools.combinations(range(8),4):
            menus={}
            for p in itertools.permutations(send):
                key=distances(lhs,p)
                if Counter(key)<=target:
                    menus.setdefault(key,[]).append(p)
            for key,a in sorted(menus.items()):
                if len(a)!=4:
                    continue
                b=[p for p in itertools.permutations(other(send))
                   if Counter(distances(rhs,p))==target-Counter(key)]
                if len(b)==4:
                    pairs.append(((lhs,a),(rhs,b)))
    require(len(pairs)==8,'partition count')
    rng=np.random.default_rng([seed,8013])
    selected=pairs[rng.choice(len(pairs))]
    out=[]
    for side,options in selected:
        options=list(options)
        rng.shuffle(options)
        out.append((side,tuple(options)))
    return tuple(out)


def reconstruct(events,arm,steps,through,seed=SEED):
    require(arm in ARMS and steps in (8,256,4096) and type(through) is int and
            0<=through<=steps,'stage')
    times=[i for i in (steps//4,steps//2) if i<=through]
    require([e['step'] for e in events]==times,'decision schedule')
    menus=reference(seed)
    route=[-1]*8
    routes={0:route}
    distinct=0
    for event,(receivers,choices) in zip(events,menus):
        offered=[]
        for row in choices:
            p=route.copy()
            for i,j in zip(receivers,row,strict=True):
                require(p[i]==-1,'previous edge overwritten')
                p[i]=j
            offered.append(p)
        require(event['candidates']==offered,'candidate assignments')
        for field in ('losses','blind'):
            v=np.array(event[field],dtype=float)
            require(v.shape==(4,) and np.isfinite(v).all() and np.all(v>=0),'loss')
        values=event['losses']
        idx=values.index(min(values)) if arm.endswith('search') else 0
        require(type(event['selected']) is int and event['selected']==idx,'choice')
        require(event['blind_delta']==event['blind'][idx]-event['blind'][0],'blind diagnostic')
        distinct+=int(idx!=0 and values.count(values[idx])==1)
        route=offered[idx]
        routes[event['step']]=route
    if len(events)==2:
        require(tuple(route) in set(matchings()),'final graph')
    return routes,distinct


def audit(folder,arm,fixture=False):
    steps,n,seq,width,depth,micro,rows=(8,2,16,128,6,2,12) if fixture else (256,16,512,768,12,8,24)
    hashes={}
    def load(k):
        b=(folder/k).read_bytes()
        hashes[k]=hashlib.sha256(b).hexdigest()
        return json.loads(b)
    s=load('spec.json')
    r=load('result.json')
    stage='smoke' if fixture else 'calibrate'
    require((s['stage'],s['arm'],s['seed'],s['steps'],s['micro'],s['tokens_per_step'])==
            (stage,arm,SEED,steps,micro,rows*seq),'design')
    require(r['job']==f'e8-{stage}-{arm}-s68' and
            r['decision']==('fixture' if fixture else 'calibrated'),'result')
    cfg=s['config']
    require((cfg['d'],cfg['layers'],cfg['seq'],cfg['head_dim'],cfg['vocab'])==
            (width,depth,seq,64,8192),'shape')
    expected=[.5]*8
    if arm.startswith('varied'):
        expected=np.random.default_rng(7103+SEED).permutation([1/16,1/4,3/4,15/16]*2).tolist()
    require(s['rates']==expected,'dynamics')
    data={'fixture':808} if fixture else read(Path(__file__).parents[1]/'e7/hashes.json')
    require(s['data']==data and s['initial']==[-1]*8,'data or initial state')
    require(s['growth_steps']==[steps//4,steps//2],'opening times')
    require('losses' not in r and not any((folder/f).exists() for f in ('cases.json','windows.json')),
            'endpoint accessed')
    require(r['tokens']==steps*seq*rows and r['search_targets']==8*seq*rows,'budget')
    require(s['params']==r['params'] and (fixture or r['params']==97537544),'parameters')
    pointer=load('latest.json')
    require(pointer['slot'] in ('a','b'),'slot')
    state=load('checkpoints/'+pointer['slot']+'/state.json')
    events=load('search.json')
    require(events==state['history'],'history')
    routes,strict=reconstruct(events,arm,steps,steps)
    final=routes[steps//2]
    for row in (pointer,state,r):
        require(row['step']==steps and row['route']==final,'final graph')
    means=[]
    for step in range(0,steps+1,steps//4):
        probe=load(f'monitor-{step:05}.json')
        require(probe['step']==step and probe['route']==routes[min(step,steps//2)],'monitor route')
        loss=probe['losses']
        a=np.array(list(loss.values()))
        require(set(loss)=={'english','code','welsh'} and a.shape==(3,n) and np.isfinite(a).all()
                and np.all(a>=0) and np.isfinite(probe['gate_norm']),'monitor scores')
        means.append(float(a.mean()))
    failures=[]
    if not fixture:
        if arm.endswith('search') and not strict:
            failures.append('no strict departure from random')
        if means[-1]>means[0]:
            failures.append('worse than initialization')
    return dict(arm=arm,fixture=fixture,strict_departures=strict,final=final,
                choices=[e['selected'] for e in events],blind_deltas=[e['blind_delta'] for e in events],
                monitor_means=means,failures=failures,evidence_sha256=hashes)
