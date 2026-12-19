"""Read the registered E8 primary comparison. Never accept calibration records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from e7.audit_search import require
from e8.main_history import resolve, ARMS, DOMAINS, SEEDS

MANIFEST=Path(__file__).resolve().parents[1]/'e7/hashes.json'


def load(p):
    return json.loads(p.read_bytes())


def check_clock(path,revision,elapsed):
    """Reject missing, stale or over-budget clocks even if the result says scored."""
    admission=(path/'admission.json').read_bytes()
    h=hashlib.sha256(admission).hexdigest()
    gate=json.loads(admission)
    start=load(path/'attempt-start.json')
    end=load(path/'attempt-end.json')
    require((gate['job'],gate['revision'],gate['attempt'],gate['seconds'])==
            (path.name,revision,1,36*3600),'attempt identity')
    require(start['initial']['runner']==gate['runner'] and
            start['source_sha256']==gate['source_sha256'] and
            start['admission_sha256']==end['admission_sha256']==h,'changed admission')
    if (path/'receipt.json').exists():
        receipt=load(path/'receipt.json')
        require(receipt['runner']==gate['runner'] and receipt['attempt']==1,'runner or retry')
    require(end['within_budget'] is True and type(end['charged_seconds']) is int and
            0<elapsed<=end['charged_seconds']<=start['limit_seconds']==36*3600,'attempt clock')
    return end['charged_seconds']


def collect(root,seed,arm,revision,*,fixture=False):
    stage='smoke' if fixture else 'main'
    name=f'e8-{stage}-{arm}-s{seed}'
    p=root/name
    if not fixture:
        require(re.fullmatch('[0-9a-f]{40}',revision or '') is not None,'expected training revision')
        if (p/'receipt.json').exists():
            rc=load(p/'receipt.json')
            require((rc['job'],rc['status'],rc['revision'],rc['exit'])==
                    (name,'done',revision,0),'receipt')
        else:
            require((p/'revision.txt').read_text().strip()==revision,'local revision')
    s,z,ptr,events,cases,windows=[load(p/(k+'.json')) for k in
        ('spec','result','latest','search','cases','windows')]
    steps,seq,rows,micro,d,layers,n=(8,16,12,2,128,6,2) if fixture else (4096,512,24,6,2048,20,48)
    data={'fixture':808} if fixture else load(MANIFEST)
    require((s['stage'],s['arm'],s['seed'],s['data'])==(stage,arm,seed,data),'spec')
    require(s['growth_steps']==([] if arm=='dense' else [steps//4,steps//2]),'schedule')
    require((s['steps'],s['tokens_per_step'],s['micro'])==(steps,seq*rows,micro),'batch')
    cfg=s['config']
    require((cfg['seq'],cfg['vocab'],cfg['d'],cfg['layers'],cfg['head_dim'])==
            (seq,8192,d,layers,64),'shape')
    require(z['job']==name and z['decision']==('fixture' if fixture else 'scored'),'endpoint')
    require(z['params']==s['params'] and (fixture or z['params']==1037649920+
            (2056 if arm!='dense' else 0)),'parameter count')
    rates=np.random.default_rng(seed+7103).permutation([.0625,.25,.75,.9375]*2).tolist()
    require(s['rates']==(rates if arm.startswith('varied') else [.5]*8),'rates')
    start,route,expected=resolve(seed,arm,steps,events,steps)
    require(start==s['initial'] and cases==expected,'recorded graphs')
    require(z['tokens']==seq*rows*steps and z['search_targets']==len(events)*4*seq*rows,
            'target budget')
    require(ptr['slot'] in ('a','b'),'slot')
    state=load(p/'checkpoints'/ptr['slot']/'state.json')
    require(state['history']==events and all(r['step']==steps and r['route']==route
            for r in (ptr,z,state)),'serialized graph')
    require(0<=state['elapsed']<=z['elapsed']<=36*3600,'active seconds')
    require(set(windows)==set(z['losses'])==set(cases),'interventions')
    panel={}
    for k,scores in windows.items():
        require(set(scores)==set(DOMAINS),'domains')
        x=np.array([scores[domain] for domain in DOMAINS],dtype=float)
        require(x.shape==(3,n) and np.isfinite(x).all() and np.min(x)>=0 and
                abs(x.mean()-z['losses'][k])<1e-7,'scores')
        panel[k]=x
    if arm!='dense' and cases['original'][0]==route:
        require(np.array_equal(panel['original'],panel['native']),'restoring unchanged graph')
    desc=dict(params=z['params'],gradient_targets=z['tokens'],proposal_targets=z['search_targets'],
              elapsed_seconds=z['elapsed'],peak_memory_gb=z['peak_memory_gb'],
              windows_sha256=hashlib.sha256((p/'windows.json').read_bytes()).hexdigest())
    if not fixture:
        desc['charged_seconds']=check_clock(p,revision,z['elapsed'])
    if arm!='dense':
        base=cases['original'][0]
        desc.update(initial=start,final=route,preset=base,
                    different_senders=sum(i!=j for i,j in zip(base,route)),
                    choices=[e['selected'] for e in events],
                    blind_deltas=[e['blind_delta'] for e in events])
    return panel,desc


def estimate(panels,mask):
    require(set(panels)==set(ARMS) and mask.shape==(3,48) and mask.dtype==bool,'incomplete design')
    rng=np.random.default_rng(808)
    keep=[np.flatnonzero(d) for d in mask]
    require(all(len(k)>1 for k in keep),'insufficient rows')
    samples=[rng.choice(k,(10000,len(k))) for k in keep]
    def contrast(x):
        require(x.shape==(3,48) and np.isfinite(x).all(),'window shape')
        means={d:float(x[i,k].mean()) for i,(d,k) in enumerate(zip(DOMAINS,keep))}
        draw=sum(x[i,r].mean(axis=1) for i,r in enumerate(samples))/3
        return dict(nats=float(np.mean(list(means.values()))),domains=means,
                    interval95=np.quantile(draw,[.025,.975]).tolist())
    n={a:v['native'] for a,v in panels.items()}
    varied=n['varied-random']-n['varied-search']
    uniform=n['uniform-random']-n['uniform-search']
    pairs={'interaction':varied-uniform,'varied_gain':varied,'uniform_gain':uniform,
           'varied_timing':n['varied-fixed']-n['varied-random'],
           'uniform_timing':n['uniform-fixed']-n['uniform-random'],
           'varied_fixed_gap':n['varied-fixed']-n['varied-search'],
           'dense_gap':n['dense']-n['varied-search']}
    controls={arm:{case:contrast(data-n[arm]) for case,data in panel.items() if case!='native'}
              for arm,panel in panels.items()}
    return dict(windows=dict(zip(DOMAINS,map(len,keep))),native={a:contrast(x) for a,x in n.items()},
                contrasts={k:contrast(x) for k,x in pairs.items()},interventions=controls)

def classify(runs):
    require(set(runs)==set(SEEDS),'both seeds required')
    def passes(name,direction=1,margin=.005):
        for result in runs.values():
            est=result['contrasts'][name]
            limit=est['interval95'][0 if direction==1 else 1]
            if not (direction*est['nats']>=margin and direction*limit>0): return False
        return True
    verdict='unresolved'
    if passes('interaction') and passes('varied_gain'):
        verdict='greater benefit with varied memory'
    elif passes('interaction',-1) and passes('uniform_gain'):
        verdict='greater benefit with uniform memory'
    return dict(interaction=verdict,
                practical=passes('dense_gap',margin=.01) and passes('varied_fixed_gap',margin=.01))


def main(root,audit,revision):
    require(audit['data']==load(MANIFEST),'wrong overlap audit')
    panels={}; description={}
    for seed in SEEDS:
        panels[seed]={}; description[seed]={}
        for arm in ARMS:
            panels[seed][arm],description[seed][arm]=collect(root,seed,arm,revision)
    out=dict(training_revision=revision,rng=808,draws=10000,arms=description,
             note='Statistical audit only. Require independent replay before publication.')
    for scope,cut in [('primary',None),('exclude64',64),('exclude32',32)]:
        mask=np.ones((3,48),bool) if not cut else np.array([
            [item['matched']==0 for item in audit['matches'][str(cut)][d][16:]] for d in DOMAINS])
        runs={s:estimate(p,mask) for s,p in panels.items()}
        out[scope]=dict(seeds=runs,decision=classify(runs))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('overlap',type=Path)
    parser.add_argument('--training-revision',required=True)
    args=parser.parse_args()
    print(json.dumps(main(args.root,load(args.overlap),args.training_revision),indent=2,allow_nan=False))
