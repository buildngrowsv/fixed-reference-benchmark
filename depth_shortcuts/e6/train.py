"""E6. Persistent cross-layer references. Run with python -m e6.train."""
import argparse, hashlib, json, math, os, shutil, time
from pathlib import Path
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from common import ckpt
from common.job import Job, write_json
from e3.model import Config, Model, loss_fn
from e3.trainer import lr_at, probe_states

DOMAINS = ("english", "code", "welsh")
SIZES = {"smoke": (128, 6), "34m": (512, 8), "98m": (768, 12),
         "260m": (1280, 12), "1b": (2048, 20)}
TOKENS = 24 * 512


class ReferenceModel(Model):
    def __init__(self, cfg, arm):
        super().__init__(cfg)
        self.arm = arm
        # One score per 64-channel region and source at every fourth block boundary.
        if arm == "learned":
            self.links = mx.zeros(((cfg.layers-1)//4, cfg.d//64, 3))

    def hidden(self, ids, remove=None, keep_states=False, upto=None):
        x = self.embed[ids]
        past = [x]
        for i, block in enumerate(self.blocks[:upto]):
            if i and i % 4 == 0 and self.arm != "dense" and remove != "off":
                # Sources are the input and two earlier block outputs for this same token.
                # Resolve each route with no access to future tokens.
                taps = [past[0], past[i//2], past[i-1]]
                if self.arm == "learned" and remove != "equal":
                    w = mx.softmax(8*self.links[i//4-1], axis=-1)
                    if remove == "rotate":
                        w = mx.concatenate([w[:,1:], w[:,:1]], axis=-1)
                    if remove == "reverse":
                        w = w[::-1]
                else:
                    w = mx.full((self.c.d//64,3), 1/3)
                mixed = sum(t.reshape(*x.shape[:2], -1, 64)*w[None,None,:,j,None]
                            for j,t in enumerate(taps)).reshape(x.shape)
                x = 0.75*x + 0.25*mixed
            x, _ = block(x)
            past.append(x)
        return x, mx.array(0.0), past if keep_states else None


def get_data(root, seed):
    hashes=json.loads((root/"hashes.json").read_text())
    arrays={}
    for d in DOMAINS:
        for kind, rows in [("train",32768),("val",64)]:
            key=f"{d}.{kind}.u32"
            p=root/key
            if hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[key]:
                raise ValueError(key)
            a=np.memmap(p, dtype="<u4", mode="r").reshape(rows,513)
            if int(a.max())>=8192:
                raise ValueError("unexpected vocabulary")
            arrays[d,kind]=a
    order=np.random.default_rng(seed+1729).permutation(32768).reshape(-1,8)
    def batch(i):
        return np.stack([arrays[d,"train"][order[i]] for d in DOMAINS],axis=1).reshape(24,513).astype(np.int32)
    return batch, {d:arrays[d,"val"].astype(np.int32) for d in DOMAINS}, hashes


def scores(model, val, rows, mode=None):
    out={}
    for d in DOMAINS:
        by_window=[]
        for c in np.array_split(val[d][:rows], rows//2):
            x=mx.array(c)
            logits,_=model(x[:,:-1],mode)
            loss=nn.losses.cross_entropy(logits.astype(mx.float32),x[:,1:],reduction="none")
            by_window.extend(np.array(loss.mean(axis=1)).tolist())
        if not np.all(np.isfinite(by_window)):
            raise FloatingPointError("invalid evaluation")
        out[d]=by_window
    return out


def run(args):
    job=Job("e6-"+args.size+"-"+args.arm+"-"+str(args.seed),vars(args))
    root=Path(os.environ.get("E6_DATA",Path("slices/e6")))
    mx.set_cache_limit(768*1024**2 if args.size!="1b" else 2*1024**3)
    batch,val,hashes=get_data(root,args.seed)
    d,L=SIZES[args.size]
    cfg=Config(d=d,layers=L,seq=512,head_dim=64)
    assert 0<args.steps<=4096 and 24%args.micro==0
    mx.random.seed(args.seed)
    model=ReferenceModel(cfg,args.arm)
    opt=optim.AdamW(learning_rate=0.0,betas=[.9,.95],weight_decay=.1)
    opt.init(model.trainable_parameters())
    params=sum(p.size for _,p in tree_flatten(model.parameters()))
    spec=dict(arm=args.arm,size=args.size,seed=args.seed,steps=args.steps,micro=args.micro,
              data=hashes,params=params,config=cfg.to_dict(),tokens_per_step=TOKENS)
    if job.load("spec.json",spec)!=spec:
        raise ValueError("checkpoint settings changed")
    # Identify the protocol for the standalone replay reader.
    marker = job.dir / "revision.txt"
    protocol = "8be226c72973742c9db4c3fdb9ff064c6d3c7ce2"
    if marker.exists() and marker.read_text().strip() != protocol:
        raise ValueError("Training protocol mismatch")
    if not marker.exists():
        with marker.open("x") as stream:
            print(protocol, file=stream)
    job.save("spec.json",spec)
    job.log("parameters", params, "tokens",args.steps*TOKENS)
    directory=job.dir/"checkpoints"
    directory.mkdir(exist_ok=True)
    current=job.load("latest.json",{}).get("slot","a")
    start=0
    if (job.dir/"latest.json").exists():
        start,weights,_=ckpt.load(directory/current,opt)
        if start!=job.load("latest.json")["step"] or weights is None:
            raise RuntimeError("checkpoint mismatch")
        model.update(weights)
        del weights
        job.log("restored",start)
    mx.eval(model.parameters(),opt.state)
    def checkpoint(step):
        nonlocal current
        dest="b" if current=="a" else "a"
        if shutil.disk_usage(job.dir).free < (params*13+1024**3):
            raise RuntimeError("insufficient checkpoint space")
        ckpt.save(directory/dest,step,model.parameters(),opt)
        job.save("latest.json",dict(slot=dest,step=step))
        current=dest
    vg=nn.value_and_grad(model,loss_fn)
    @partial(mx.compile,inputs=[model.state],outputs=[model.state])
    def calc(b):
        (loss,_),g=vg(model,b)
        return loss,g
    state=[model.state,opt.state]
    @partial(mx.compile,inputs=state,outputs=state)
    def apply(g,lr):
        opt.learning_rate=lr
        clipped,_=optim.clip_grad_norm(g,1.)
        opt.update(model,clipped)
    peak={"1b":0.00024,"260m":0.00035,"98m":0.00050,"34m":0.0007,"smoke":0.0006}[args.size]
    probes=np.stack([a[0,:24] for a in val.values()])
    def evaluate(step,full=False):
        # Keep 48 windows locked per domain for endpoint scoring.
        raw=scores(model,val,16)
        metrics={d:float(np.mean(v)) for d,v in raw.items()}
        job.metrics(dict(step=step,validation=metrics,peak_GB=mx.get_peak_memory()/1e9))
        job.log("validation",step,metrics)
        arrays={"states":probe_states(model,probes),"tokens":probes}
        if args.arm=="learned":
            arrays["routes"]=np.array(mx.softmax(8*model.links,axis=-1))
        np.savez_compressed(job.dir/f"probe-{step:05}.npz",**arrays)
    marks={round(i*args.steps/9) for i in range(10)}
    if not start:
        evaluate(0)
    t0=last=time.monotonic()
    for i in range(start,args.steps):
        accum=None
        ce=0.
        for c in np.array_split(batch(i),args.micro):
            loss,g=calc(mx.array(c))
            accum=g if accum is None else tree_map(mx.add,accum,g)
            mx.eval(accum,loss)
            ce+=float(loss.item())/args.micro
        if not math.isfinite(ce):
            raise FloatingPointError(f"step {i} nonfinite")
        lr=lr_at(i+1,args.steps,peak,max(1,args.steps//20))
        apply(tree_map(lambda v:v/args.micro,accum),mx.array(lr))
        mx.eval(model.parameters(),opt.state)
        del g,accum
        step=i+1
        elapsed=time.monotonic()-t0
        rate=TOKENS*(step-start)/max(elapsed,.001)
        job.progress(args.arm,step,args.steps,rate,force=(step<=2 or step==args.steps),loss=ce,
                     peak_GB=round(mx.get_peak_memory()/1e9,3))
        if step<=2 or step%50==0:
            job.metrics(dict(step=step,loss=ce,lr=lr,tps=rate))
        if step in marks:
            evaluate(step)
        expired=(time.time()-job.started>=3600*args.hours)
        pause=(job.dir/"PAUSE").exists()
        if step==args.steps or step==16 or time.monotonic()-last>=1200 or expired or pause:
            checkpoint(step)
            last=time.monotonic()
        if step<args.steps and (expired or pause):
            job.finish("paused" if pause else "incomplete",step=step,params=params)
            return
    panel={d:x[16:] for d,x in val.items()}
    modes=[None]+(["off","equal","rotate","reverse"] if args.arm=="learned" else
                   ["off"] if args.arm=="fixed" else [])
    results={str(mode or "native"):scores(model,panel,48,mode) for mode in modes}
    job.save("windows.json",results)
    job.finish("scored",step=args.steps,params=params,tokens=args.steps*TOKENS,
               losses={k:float(np.mean(list(v.values()))) for k,v in results.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=["dense","fixed","learned"],required=True)
    p.add_argument("--size",choices=list(SIZES),required=True)
    p.add_argument("--steps",type=int,default=4096)
    p.add_argument("--micro",type=int,default=6)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--hours",type=float,required=True)
    run(p.parse_args())
