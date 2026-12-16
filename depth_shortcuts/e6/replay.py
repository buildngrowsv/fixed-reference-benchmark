"""Frozen E6 endpoint replay. This file imports no training code.

Uses the same MLX arithmetic primitives to preserve BF16 execution, with a
separate state reader, routing implementation and float64 NLL reduction.
Use the original hardware and software if a cross-device comparison drifts.
"""
import argparse, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

DT=mx.bfloat16
REVISION='8be226c72973742c9db4c3fdb9ff064c6d3c7ce2'
SIZES={'1b':(2048,20,6),'260m':(1280,12,6),'98m':(768,12,8),'34m':(512,8,12),'smoke':(128,6,12)}
CASES={'dense':['native'],'fixed':['native','off'],
       'learned':['native','off','equal','rotate','reverse']}
LANGS=('english','code','welsh')
TOL=2e-5

def read(p):
    return json.loads(p.read_text())

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def safe(stop,folder):
    flags=[folder/'PAUSE',Path.cwd()/'PAUSE',Path.cwd()/'HOLD']
    if 'STUDIO_QUEUE_ROOT' in os.environ: flags.append(Path(os.environ['STUDIO_QUEUE_ROOT'])/'HOLD')
    if 'STUDIO_JOB_DIR' in os.environ: flags.append(Path(os.environ['STUDIO_JOB_DIR'])/'PAUSE')
    if time.monotonic()>=stop or any(f.exists() for f in flags):
        raise RuntimeError('paused or budget reached')
    if sys.platform=='darwin':
        battery=subprocess.check_output(['pmset','-g','batt'],text=True,timeout=8)
        if 'AC Power' not in battery.splitlines()[0]: raise RuntimeError('on battery')
        if subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],
                                   text=True,timeout=8).strip()!='1':
            raise RuntimeError('memory pressure')

def residual(before,extra,mode):
    base=.75*before
    if mode=='attenuate': return base
    normal=base+.25*extra
    if mode in ('magnitude_only','direction_only'):
        def length(a):
            return mx.sqrt(mx.maximum(mx.sum(a*a,axis=-1,keepdims=True),1e-30))
        ratio=length(normal)/length(before)
        return before*ratio if mode=='magnitude_only' else normal/ratio
    return normal

def decoder(w,x,depth,d,mode,inspect_sources=None):
    batch,time_steps=x.shape
    h=w['embed'][x]
    saved={0:h}
    def norm(a,n):
        return mx.fast.rms_norm(a,w[n],1e-5).astype(DT)
    def mm(a,name):
        return a@w[name].astype(DT)
    for j in range(depth):
        if j and j%4==0 and mode!='off':
            if 'links' not in w or mode=='equal':
                alpha=mx.full((d//64,3),1/3)
            else:
                alpha=mx.softmax(w['links'][j//4-1]*8,axis=1)
                if mode=='rotate': alpha=mx.take(alpha,mx.array([1,2,0]),axis=1)
                if mode=='reverse': alpha=mx.take(alpha,mx.arange(d//64-1,-1,-1),axis=0)
            # Expand the weights into contiguous 64-channel bands.
            coeff=mx.repeat(alpha,64,axis=0)
            sources=(saved[0],saved[j//2],saved[j-1])
            if inspect_sources is not None:
                sources=inspect_sources(j,sources)
            z=sources[0]*coeff[:,0]+sources[1]*coeff[:,1]+sources[2]*coeff[:,2]
            h=residual(h,z,mode)
        prefix='blocks.'+str(j)+'.'
        linear=mm(norm(h,prefix+'n1'),prefix+'wqkv')
        q,k,v=[a.reshape(batch,time_steps,d//64,64).transpose(0,2,1,3)
               for a in mx.split(linear,3,axis=2)]
        def rotate(a):
            return mx.fast.rope(a,64,traditional=False,base=10000.0,scale=1.0,offset=0)
        a=mx.fast.scaled_dot_product_attention(rotate(q),rotate(k),v,scale=1/8,mask='causal')
        h=h+mm(a.transpose(0,2,1,3).reshape(batch,time_steps,d),prefix+'wo').astype(mx.float32)
        u,v=mx.split(mm(norm(h,prefix+'n2'),prefix+'wgu'),2,axis=2)
        h=h+mm((mx.sigmoid(u)*u)*v,prefix+'wd').astype(mx.float32)
        saved[j+1]=h
    return mm(norm(h,'norm'),'unembed')

def nll(logits,y):
    # Bound the temporary float64 arrays to 32 positions per row.
    out=np.zeros(len(y))
    for t in range(0,y.shape[1],32):
        a=logits[:,t:t+32].astype(np.float64)
        a-=a.max(axis=-1,keepdims=True)
        gold=np.take_along_axis(a,y[:,t:t+32,None],axis=-1)[:,:,0]
        out+=(np.log(np.exp(a).sum(axis=-1))-gold).sum(axis=-1)
    return out/y.shape[1]

def replay(run,data,fixture,limit,source_controls=False):
    stop=time.monotonic()+limit
    safe(stop,run)
    spec=read(run/'spec.json')
    final=read(run/'result.json')
    info=read(run/'latest.json')
    if info['slot'] not in ('a','b'): raise ValueError('checkpoint slot')
    folder=run/'checkpoints'/info['slot']
    steps=3 if fixture else 4096
    if any(k!=steps for k in (spec['steps'],info['step'],read(folder/'state.json')['step'],final['step'])):
        raise ValueError('step mismatch')
    if (spec['size']=='smoke')!=fixture or final['decision']!='scored':
        raise ValueError('non-endpoint')
    d,L,micro=SIZES[spec['size']]
    cfg=spec['config']
    if (cfg['d'],cfg['layers'],cfg['head_dim'],cfg['vocab'],cfg['seq'],spec['micro'])!=(d,L,64,8192,512,micro):
        raise ValueError('model mismatch')
    if spec['tokens_per_step']!=12288 or final['tokens']!=12288*steps: raise ValueError('tokens')
    if not fixture:
        job=f"e6-{spec['size']}-{spec['arm']}-s{spec['seed']}"
        receipt=run/'receipt.json'
        if job!=run.name: raise ValueError('wrong run')
        if receipt.exists():
            meta=read(receipt)
            if meta['status']!='done' or meta['revision']!=REVISION or meta['job']!=job:
                raise ValueError('wrong receipt')
        elif (run/'revision.txt').read_text().strip()!=REVISION:
            raise ValueError('source revision')
    arm=spec['arm']
    ref=read(run/'windows.json')
    if set(ref)!=set(CASES[arm]) or set(final['losses'])!=set(ref): raise ValueError('control set')
    p=folder/'params.safetensors'
    digest=sha(p)
    weights=mx.load(str(p))
    if sum(a.size for a in weights.values())!=spec['params'] or spec['params']!=final['params']:
        raise ValueError('parameter count')
    if ('links' in weights)!=(arm=='learned'): raise ValueError('missing or unexpected links')
    panel={}
    for dom in LANGS:
        file=data/(dom+'.val.u32')
        if sha(file)!=spec['data'][file.name]: raise ValueError('validation digest')
        panel[dom]=np.fromfile(file,dtype='<u4').reshape(64,513)[-48:].astype(np.int32)
    report=dict(run=final['job'],fixture=fixture,model_sha256=digest,endpoint_sha256=sha(run/'windows.json'),
                mlx=mx.__version__,backend=str(mx.default_device()),tolerance=TOL,cases={})
    cases=CASES[arm].copy()
    if source_controls:
        if arm!='learned' or (not fixture and (spec['size']!='1b' or spec['seed'] not in (61,62))):
            raise ValueError('unsupported secondary case')
        from e6.source_probe import intervene
        cases+=['attenuate','magnitude_only','direction_only','zero_input','zero_middle',
                'zero_prior','swap_input','restored']
        report['windows']={}
        report['seed']=spec['seed']
        report['data']=spec['data']
    for case in cases:
        if case in ref and set(ref[case])!=set(LANGS): raise ValueError('domains')
        if case not in ref and any(v['outside'] for v in report['cases'].values()):
            report['secondary_stopped']='replay mismatch before secondary scoring'
            break
        callback=intervene(case) if source_controls and case.startswith(('zero_','swap_')) else None
        observed=[]
        for dom in LANGS:
            safe(stop,run)
            for j in range(0,48,2):
                pair=panel[dom][j:j+2]
                x=mx.array(pair[:,:512])
                pred=decoder(weights,x,L,d,'off' if arm=='dense' else case,callback)
                observed.extend(nll(np.asarray(pred.astype(mx.float32)),pair[:,1:]))
                del pred
                if j%12==10: safe(stop,run)
        if source_controls:
            if not np.isfinite(observed).all(): raise ValueError('nonfinite')
            report['windows'][case]=np.asarray(observed).reshape(3,48).tolist()
            if case=='restored' and report['windows']['restored']!=report['windows']['native']:
                raise ValueError('restoration failed')
        if case not in ref: continue
        reference=np.array([ref[case][k] for k in LANGS],dtype=np.float64)
        if reference.shape!=(3,48) or not np.isfinite(reference).all() or not np.isfinite(observed).all():
            raise ValueError('invalid windows')
        if abs(reference.mean()-final['losses'][case])>1e-7: raise ValueError('summary')
        diff=np.abs(reference.ravel()-observed)
        report['cases'][case]=dict(n=len(diff),max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                                   outside=int((diff>TOL).sum()))
        print(case,report['cases'][case],flush=True)
    if sha(p)!=digest or read(run/'latest.json')!=info: raise ValueError('checkpoint changed')
    report['verified']=all(r['outside']==0 for r in report['cases'].values())
    report['peak_bytes']=mx.get_peak_memory()
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fixture',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--source-controls',action='store_true')
    parser.add_argument('--seconds',type=int,default=1800)
    args=parser.parse_args()
    if args.output.exists() or not 0<args.seconds<=7200: raise SystemExit('output exists or invalid budget')
    if args.cpu: mx.set_default_device(mx.cpu)
    mx.set_cache_limit(64*1024**2 if args.fixture else 512*1024**2)
    report=replay(args.run,args.data,args.fixture,args.seconds,args.source_controls)
    with args.output.open('x') as f: json.dump(report,f,indent=2)
    if not report['verified']: raise SystemExit('numerical drift, requires review')
