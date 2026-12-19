"""Read an E8 final graph and replay every case with the independent E7 decoder.

No E8 training module is imported. The same inference equations apply once
all eight connections have formed. A fixture can never count as verification.
"""
import argparse
import json
import time
from pathlib import Path
import mlx.core as mx
import numpy as np

from e6.replay import nll,safe,sha
from e7.audit_search import require
from e7.replay import inputs as final_inputs,memory_filter,predict,TOL
from e8.analyze import collect,load
from e8.main_history import DOMAINS


def replay(path,data=None,fixture=False,seconds=1800,revision=None,*,resource_check=None):
    require(0<seconds<=3600,'budget')
    stop=time.monotonic()+seconds
    def guard():
        safe(stop,path)
        if resource_check is not None:
            resource_check()
    spec=load(path/'spec.json')
    require(spec['stage']==('smoke' if fixture else 'main'),'calibration or wrong stage')
    guard()
    arm,seed=spec['arm'],spec['seed']
    require(path.name==f"e8-{spec['stage']}-{arm}-s{seed}",'directory identity')
    names=['spec','result','search','latest','cases','windows']
    digest={s:sha(path/(s+'.json')) for s in names}
    latest=load(path/'latest.json')
    require(latest['slot'] in ('a','b'),'slot')
    folder=path/'checkpoints'/latest['slot']
    state=sha(folder/'state.json')
    collect(path.parent,seed,arm,revision,fixture=fixture)
    result=load(path/'result.json')
    cases=load(path/'cases.json')
    scores=load(path/'windows.json')
    expected=set(cases)
    if fixture:
        rng=np.random.default_rng(808)
        rng.integers(0,8192,size=(8,12,17),dtype=np.int32)
        panel={d:rng.integers(0,8192,(4,17),dtype=np.int32)[2:] for d in DOMAINS}
        width,depth,length,n=128,6,16,2
    else:
        require(load(path/'environment.json')['packages']['mlx']==mx.__version__,'MLX version')
        panel=final_inputs(spec,data,False)
        width,depth,length,n=2048,20,512,48
    params=folder/'params.safetensors'
    model_hash=sha(params)
    guard()
    w=mx.load(str(params))
    require(sum(p.size for p in w.values())==spec['params']==result['params'],'weights')
    require(set(w).intersection({'gate','bias'})==(set() if arm=='dense' else {'gate','bias'}),'gate')
    if arm!='dense':
        require(w['gate'].shape==(8,width//8) and w['bias'].shape==(8,),'gate shape')
    report=dict(run=result['job'],fixture=fixture,model_sha256=model_hash,records_sha256=digest,
                mlx=mx.__version__,device=str(mx.default_device()),tolerance=TOL,cases={},
                verified=False,restored=False)
    native=None
    for name in ['native',*sorted(expected-{'native'}),'restored']:
        key='native' if name=='restored' else name
        route,action=cases[key]
        rates=list(spec['rates'])
        if action=='uniform': rates=[.5]*8
        elif action=='shift_rates': rates=rates[1:]+rates[:1]
        filt=None if action=='off' or arm=='dense' else memory_filter(rates,length)
        predicted=[]
        require(set(scores[key])==set(DOMAINS),'domain names')
        for d in DOMAINS:
            for i in range(0,n,2):
                if i%12==0: guard()
                pair=panel[d][i:i+2]
                logits=predict(w,depth,mx.array(pair[:,:-1]),route,filt)
                predicted.extend(nll(np.asarray(logits.astype(mx.float32)),pair[:,1:]))
                del logits
        observed=np.asarray(predicted).reshape(3,n)
        reference=np.asarray([scores[key][d] for d in DOMAINS])
        require(reference.shape==observed.shape and np.isfinite(observed).all() and
                np.isfinite(reference).all() and abs(reference.mean()-result['losses'][key])<1e-7,'scores')
        if name=='native': native=observed
        if name=='restored':
            report['restored']=bool(np.array_equal(observed,native))
            break
        err=np.abs(reference-observed)
        report['cases'][name]=dict(n=err.size,max_abs=float(err.max()),mean_abs=float(err.mean()),
                                    outside=int((err>TOL).sum()))
        if report['cases'][name]['outside']: break
    guard()
    require(sha(params)==model_hash and all(sha(path/(k+'.json'))==v for k,v in digest.items())
            and sha(folder/'state.json')==state,'changed checkpoint or record')
    guard()
    report['checkpoint_state_sha256']=state
    report['peak_bytes']=mx.get_peak_memory()
    report['matched']=report['restored'] and set(report['cases'])==expected and all(
            v['outside']==0 for v in report['cases'].values())
    report['verified']=report['matched'] and not fixture
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--seconds',type=int,default=1800)
    parser.add_argument('--training-revision')
    a=parser.parse_args()
    if a.output.resolve().is_relative_to(a.path.resolve()):
        raise SystemExit('write reports outside the training folder')
    if a.output.exists(): raise SystemExit('report exists')
    if a.fixture: mx.set_default_device(mx.cpu)
    mx.set_cache_limit((32 if a.fixture else 512)*1024**2)
    result=replay(a.path,a.data,a.fixture,a.seconds,a.training_revision)
    with a.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    if not result['matched']: raise SystemExit('replay requires review')
