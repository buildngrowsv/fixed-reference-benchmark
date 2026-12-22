"""Per-family readouts. Ties never count. Report every family."""
import numpy as np
from e9.data import MODES
from e9.oracle import check

def metrics(x,y,extra,scores,shares):
    n=len(x)//8
    check(scores.shape==(len(MODES),len(x),32) and np.isfinite(scores).all(),'scores')
    check(shares.shape==(len(x),8) and np.isfinite(shares).all(),'shares')
    guesses=np.argmax(scores,axis=-1)
    guesses[(scores==scores.max(axis=-1,keepdims=True)).sum(axis=-1)!=1]=-1
    pred=dict(zip(MODES,guesses))
    i=np.arange(len(x))
    first=x[:,5]==x[:,1]
    secondary=(i%2==1)
    opposite=y[i^4]
    def all8(ok):
        return ok.reshape(n,8).all(axis=1)
    intact=all8(pred['native']==y)
    same=all8(pred['same']==y)
    swaps=[all8(pred[k]==opposite) for k in ('header','cue','other')]
    flipped=intact & same & swaps[0] & swaps[1] & swaps[2]
    bound=np.ones(n,dtype=bool)
    for a in range(2):
        for b in range(2):
            for k in range(2):
                want=np.where(secondary,y,extra[i//8,np.where(first ^ bool(k),a,b+2)])
                bound &= all8(pred[f'bind{a}{b}{k}']==want)
    output={'intact':intact,'same':same,'header':swaps[0],'cue':swaps[1],'other':swaps[2],
            'transfer':flipped,'binding':bound,'joint':flipped & bound}
    for k in ['native','equal','off','same','header','cue','other']:
        target=opposite if k in ['header','cue','other'] else y
        for j,q in enumerate(('target','unrelated')):
            output[k+'_'+q]=(pred[k]==target).reshape(n,4,2)[:,:,j].mean(axis=1)
    z=scores[0].astype(np.float64)
    output['loss']=(np.logaddexp.reduce(z,axis=1)-z[i,y]).reshape(n,8).mean(axis=1)
    output['share_change']=np.abs(shares-shares[i^4]).reshape(n,-1).mean(axis=1)
    output['share_correct']=np.where(first[:,None],shares,1-shares).reshape(n,-1).mean(axis=1)
    return output

def summarize(m):
    return {d:{k:float(v[j::2].mean()) for k,v in m.items()} for j,d in enumerate(('short','long'))}

def decide(summary,interval):
    qualified=True
    passed=True
    for d in ('short','long'):
        a=summary[d]
        qualified &= min(a['native_target'],a['native_unrelated'])>=.90 and a['intact']>=.70
        passed &= a['joint']>=.50 and interval[d][0]>.30
    if not qualified:return 'insufficient native accuracy'
    if not passed:return 'no robust transfer'
    return 'selective transfer'

def compare(a,b):
    check(not np.any(b['transfer']) and not np.any(b['joint']),'control leaked')
    rng=np.random.default_rng(91251)
    interval={}
    for j,d in enumerate(('short','long')):
        dif=a['joint'][j::2].astype(float)-b['joint'][j::2].astype(float)
        draws=rng.integers(len(dif),size=(10000,len(dif)))
        interval[d]=np.quantile(dif[draws].mean(axis=1),[.025,.975]).tolist()
    return {'adaptive':summarize(a),'static':summarize(b),'interval':interval,
            'decision':decide(summarize(a),interval)}
