"""E8 full design. Only the synthetic fixture is exposed as a CLI.

A qualified main job uses a separate resource-guarded Job factory supplied
by the launcher. This module has no scheduler or automatic real-data mode.
"""
import argparse
import math
import shutil
import time
from functools import partial
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_map
import numpy as np

from common import ckpt
from common.job import Job
from e3.model import Config,loss_fn
from e3.trainer import lr_at
from e6.train import scores,SIZES,DOMAINS
from e7.model import rates
from e7.train import data
from e8.growth import Growing,EMPTY,decide,offers,predetermined
from e8.main_history import ARMS,SEEDS,resolve


def controls(arm,seed,route,history):
    cases={'native':(route,None)}
    if arm=='dense':
        return cases
    other=EMPTY
    for phase,event in enumerate(history):
        other=offers(seed,phase,other)[(event['selected']+1)%4]
    cases.update(off=(route,'off'),original=(predetermined(seed),None),reassign=(other,None))
    if arm.startswith('varied'):
        cases.update(uniform=(route,'uniform'),shift_rates=(route,'shift_rates'))
    return cases


def run(arm,seed,*,fixture,hours,job_type=None):
    if arm not in ARMS or seed not in SEEDS or not 0<hours<=(.25 if fixture else 36):
        raise ValueError('main design or budget')
    stage='smoke' if fixture else 'main'
    size,steps,micro,length,peak=('smoke',8,2,16,.0006) if fixture else ('1b',4096,6,512,.00024)
    if fixture:
        mx.set_default_device(mx.cpu)
        job_type=Job
    elif job_type is None or job_type is Job:
        raise ValueError('missing guarded main launcher')
    job=job_type(f'e8-{stage}-{arm}-s{seed}',dict(stage=stage,seed=seed,arm=arm,hours=hours))
    mx.set_cache_limit((32 if fixture else 2048)*1024**2)
    if fixture:
        rng=np.random.default_rng(808)
        batches=rng.integers(0,8192,(8,12,17),dtype=np.int32)
        batch=lambda i:batches[i]
        val={d:rng.integers(0,8192,(4,17),dtype=np.int32) for d in DOMAINS}
        manifest={'fixture':808}
    else:
        batch,val,manifest=data(stage,seed)
    dim,depth=SIZES[size]
    cfg=Config(d=dim,layers=depth,seq=length,head_dim=64)
    mx.random.seed(seed)
    model=Growing(cfg,arm,seed)
    opt=optim.AdamW(learning_rate=0.,betas=[.9,.95],weight_decay=.1)
    opt.init(model.trainable_parameters())
    count=sum(p.size for _,p in tree_flatten(model.parameters()))
    route=predetermined(seed) if arm=='dense' or arm.endswith('-fixed') else EMPTY
    targets=length*len(batch(0))
    spec=dict(stage=stage,seed=seed,arm=arm,params=count,data=manifest,micro=micro,steps=steps,
              config=cfg.to_dict(),initial=list(route),tokens_per_step=targets,growth_steps=[] if arm=='dense' else [steps//4,steps//2],
              rates=rates(seed,arm.startswith('varied')).tolist())
    if job.load('spec.json',spec)!=spec: raise ValueError('settings changed')
    if job.load('result.json',{}).get('decision') in ('calibrated','scored','fixture'):
        raise ValueError('already finished')
    job.save('spec.json',spec)
    directory=job.dir/'checkpoints'
    pointer=job.load('latest.json',{})
    slot=pointer.get('slot','a')
    start=0
    elapsed=0.
    history=[]
    if pointer:
        if slot not in ('a','b'): raise ValueError('slot')
        folder=directory/slot
        if not (folder/'optimizer.safetensors').is_file(): raise ValueError('missing optimizer')
        start,weights,extra=ckpt.load(folder,opt)
        if weights is None or start!=pointer['step']: raise ValueError('checkpoint mismatch')
        route=tuple(extra['route'])
        history=extra['history']
        elapsed=extra['elapsed']
        if not math.isfinite(elapsed) or elapsed<0 or elapsed>=36*3600:
            raise ValueError('elapsed budget')
        _,restored,_=resolve(seed,arm,steps,history,start)
        if restored!=list(route) or pointer['route']!=list(route):
            raise ValueError('saved graph')
        model.install(route)
        model.update(weights)
        del weights
    mx.eval(model.parameters(),opt.state)
    def total_seconds():
        return elapsed+time.time()-job.started
    def out_of_time():
        return total_seconds()>=3600*36 or time.time()-job.started>=hours*3600
    def stopped():
        if not fixture:
            job.check_resources()
        return (job.dir/'PAUSE').exists() or (job.dir/'HOLD').exists()
    def save(step):
        nonlocal slot
        target='b' if slot=='a' else 'a'
        if shutil.disk_usage(job.dir).free<13*count+1024**3: raise RuntimeError('insufficient disk')
        ckpt.save(directory/target,step,model.parameters(),opt,
                  extra=dict(route=route,history=history,elapsed=total_seconds()))
        job.save('latest.json',dict(slot=target,step=step,route=route))
        slot=target
    vg=nn.value_and_grad(model,loss_fn)
    @partial(mx.compile,inputs=[model.state],outputs=[model.state])
    def grad(rows,edges):
        (loss,_),g=vg(model,rows,(edges,None))
        return loss,g
    state=[model.state,opt.state]
    @partial(mx.compile,inputs=state,outputs=state)
    def update(g,lr):
        opt.learning_rate=lr
        clipped,_=optim.clip_grad_norm(g,1.)
        opt.update(model,clipped)
    monitor=2 if stage=='smoke' else 16
    def probe(step):
        losses=scores(model,val,monitor,(mx.array(route),None))
        job.save(f'monitor-{step:05}.json',dict(step=step,route=route,losses=losses,
                 gate_norm=None if arm=='dense' else float(mx.linalg.norm(model.gate).item())))
    def evaluate(block,candidate):
        pieces=np.array_split(block,len(block)//2)
        losses=[float(loss_fn(model,mx.array(q),(mx.array(candidate),None))[1].item()) for q in pieces]
        return sum(losses)/len(losses)
    if stopped() or out_of_time():
        job.finish('paused' if stopped() else 'incomplete',step=start)
        return
    if not start or (start%(steps//4)==0 and not (job.dir/f'monitor-{start:05}.json').exists()):
        probe(start)
    last=t0=time.monotonic()
    for i in range(start,steps):
        if stopped() or out_of_time():
            if i>start and job.load('latest.json',{}).get('step')!=i:
                save(i)
            job.finish('paused' if stopped() else 'incomplete',step=i)
            return
        step=i+1
        rows=batch(i)
        if step in spec['growth_steps']:
            route,entry=decide(seed,len(history),route,arm.split('-')[1],rows,evaluate)
            history.append(dict(step=step,**entry))
            model.install(route)
        edges=mx.array(route)
        total=0.
        gsum=None
        for part in np.array_split(rows,micro):
            loss,g=grad(mx.array(part),edges)
            gsum=g if gsum is None else tree_map(mx.add,gsum,g)
            mx.eval(loss,gsum)
            total+=float(loss.item())/micro
        if not math.isfinite(total): raise FloatingPointError(step)
        update(tree_map(lambda x:x/micro,gsum),mx.array(lr_at(step,steps,peak,max(1,steps//20))))
        mx.eval(model.parameters(),opt.state)
        del gsum,g
        tps=(step-start)*targets/max(.001,time.monotonic()-t0)
        job.progress(arm,step,steps,tps,force=step<=2 or step==steps,loss=total,route=route,
                     peak_GB=round(mx.get_peak_memory()/1e9,3))
        if step%(steps//4)==0 and not stopped() and not out_of_time(): probe(step)
        pause=stopped()
        expired=out_of_time()
        if step==16 or step==steps or pause or expired or time.monotonic()-last>=1200:
            save(step)
            last=time.monotonic()
        if pause or expired:
            job.finish('paused' if pause else 'incomplete',step=step)
            return
    job.save('search.json',history)
    cases=controls(arm,seed,route,history)
    panel={d:x[monitor:] for d,x in val.items()}
    raw={}
    for name,(path,mode) in cases.items():
        if stopped() or out_of_time():
            job.finish('paused' if stopped() else 'incomplete',step=steps)
            return
        raw[name]=scores(model,panel,len(panel['code']),(mx.array(path),mode))
    if stopped() or out_of_time():
        job.finish('paused' if stopped() else 'incomplete',step=steps)
        return
    job.save('cases.json',cases)
    job.save('windows.json',raw)
    job.finish('fixture' if fixture else 'scored',step=steps,params=count,tokens=targets*steps,
               search_targets=targets*4*len(history),route=route,elapsed=total_seconds(),
               losses={k:float(np.mean(list(v.values()))) for k,v in raw.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',required=True,action='store_true')
    parser.add_argument('--arm',required=True,choices=ARMS)
    parser.add_argument('--seed',required=True,type=int,choices=SEEDS)
    args=parser.parse_args()
    run(args.arm,args.seed,fixture=True,hours=.25)
