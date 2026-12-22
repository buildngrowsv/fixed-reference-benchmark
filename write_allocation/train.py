"""Reproduction on a separate Apple silicon machine. Expects an empty new output directory."""
import hashlib, json, math, os, sys, time
from pathlib import Path
from e9.oracle import check
GIB=2**30
LIMIT=7200
PINS=['e31b204025b95648c7587d10421e81928b26f4fbc519841b609678152bd5aeb0', '4289a47942af41d54db3c52913b60bbce3a6b7f2ef3237f63df475cb574c55c2']

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def put(path,v,replace=False):
    tmp=path.with_suffix('.writing')
    with tmp.open('x') as f:
        json.dump(v,f,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    check(replace or not path.exists(),'duplicate '+path.name)
    os.replace(tmp,path)


def guard(run,start,full=True):
    check(time.monotonic()-start < LIMIT, 'time limit')

def execute(run,start):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from common import ckpt
    from e9.data import STEPS,BATCH,SEEDS,MODES,manifests,fingerprint
    from e9 import model,measure,oracle
    check(mx.__version__=='0.32.4' and np.__version__=='2.5.5' and 'gpu' in str(mx.default_device()).lower(),'versions')
    mx.set_cache_limit(512*2**20)
    train,test=manifests()
    check(oracle.audit(train,test)==PINS==[fingerprint(train),fingerprint(test)],'manifest')
    tx,ty,_=train
    x,y,extra=test
    def keep(full=True):
        guard(run,start,full)
        check(mx.get_peak_memory()<24*GIB,'allocation')
    def progress(**vals):
        report=dict(seconds=round(time.monotonic()-start,2),peak=mx.get_peak_memory(),**vals)
        put(run/'progress.json',report,True)
        print(json.dumps(report),flush=True)
    def weights(net):
        h=hashlib.sha256()
        for name,p in sorted(tree_flatten(net.parameters())):
            a=np.array(p)
            check(np.isfinite(a).all(),'nonfinite weights')
            h.update(name.encode()+b'\0'+a.tobytes())
        return h.hexdigest()
    def arm(seed,adaptive):
        tag=f'{seed}-'+('adaptive' if adaptive else 'static')
        folder=run/tag
        folder.mkdir()
        keep()
        net,opt=model.build(seed,adaptive)
        initial=weights(net)
        count=sum(p.size for _,p in tree_flatten(net.parameters()))
        check(count==39751680,'parameter count')
        step=model.train_step(net,opt)
        history=[]
        progress(arm=tag,step=0,params=count,phase='training')
        for s in range(1,STEPS+1):
            if s%8==1:keep((s-1)%64==0)
            part=slice((s-1)*BATCH,s*BATCH)
            lr=.00035*min(1.,s/48)*(.1+.9*(1+math.cos(math.pi*max(0,s-48)/(STEPS-48)))/2)
            loss,acc,norm=model.step_once(net,opt,step,tx[part],ty[part],lr)
            history.append([loss,acc,norm,lr])
            if s%32==0:
                progress(arm=tag,step=s,phase='training',mean_loss=float(np.mean(history[-32:],axis=0)[0]),
                         mean_accuracy=float(np.mean(history[-32:],axis=0)[1]))
            if s in (STEPS//2,STEPS):
                keep()
                check(int(opt.step.item())==s,'optimizer clock')
                ckpt.save(folder/str(s),s,net.parameters(),opt,dict(seed=seed,adaptive=adaptive))
                put(folder/f'train-{s}.json',history)
        final=weights(net)
        check(final!=initial and bool(mx.any(net.split!=0).item()),'no update')
        params=folder/str(STEPS)/'params.safetensors'
        reloaded=mx.load(str(params))
        check(set(reloaded)=={k for k,_ in tree_flatten(net.parameters())} and
              all(bool(mx.array_equal(p,reloaded[k]).item()) for k,p in tree_flatten(net.parameters())),'checkpoint')
        scores=[];shares=[]
        for i in range(0,len(x),BATCH):
            keep(i%(BATCH*16)==0)
            if i%(BATCH*16)==0:progress(arm=tag,step=STEPS,phase='evaluation',rows=i)
            a,b=model.read_batch(net,x[i:i+BATCH],extra[i//8:(i+BATCH)//8])
            scores.append(a);shares.append(b)
        scores=np.concatenate(scores,axis=1)
        shares=np.concatenate(shares)
        check(weights(net)==final,'evaluation mutated weights')
        m=measure.metrics(x,y,extra,scores,shares)
        with (folder/'outcomes.npz').open('xb') as f:np.savez(f,scores=scores,shares=shares)
        with np.load(folder/'outcomes.npz',allow_pickle=False) as a:
            check(np.array_equal(a['scores'],scores) and np.array_equal(a['shares'],shares),'save')
        hashes={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
        record=dict(seed=seed,adaptive=adaptive,parameters=count,initial=initial,final=final,
                    steps=STEPS,conditions=list(MODES),hashes=hashes,stats=measure.summarize(m))
        put(folder/'arm.json',record)
        keep()
        return m,record
    results={}
    for i,seed in enumerate(SEEDS):
        pair={}
        for adapt in ([True,False] if i==0 else [False,True]):
            pair[adapt]=arm(seed,adapt)
            mx.clear_cache()
        check(pair[True][1]['initial']==pair[False][1]['initial'],'unmatched start')
        results[str(seed)]=measure.compare(pair[True][0],pair[False][0])
        put(run/f'pair-{seed}.json',results[str(seed)])
    keep()
    return dict(decision='recorded',pairs=results,peak=mx.get_peak_memory(),mlx=mx.__version__,numpy=np.__version__)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python train.py NEW_DIRECTORY')
    folder=Path(sys.argv[1])
    folder.mkdir()
    result=execute(folder,time.monotonic())
    put(folder/'result.json',result)
