"""Recount every held-out family on CPU from released per-row predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
from e9 import data, oracle

BASE=Path(__file__).resolve().parent

def read(path):
    return json.loads((BASE/path).read_bytes())

def recount():
    results=read('results.json')
    train,test=data.manifests()
    assert oracle.audit(train,test)==results['split_sha256']
    assert results['modes']==list(data.MODES)
    tokens,labels,extra=test
    select=(tokens[:,5]==tokens[:,1])
    aux=(tokens==37).any(axis=1)
    expected=np.broadcast_to(labels,(17,len(tokens))).copy()
    expected[3:6,~aux]=np.where(select,tokens[:,8],tokens[:,7])[~aux]
    for i in range(8,16):
        a,b,swap=map(int,data.MODES[i][-3:])
        first=np.repeat(extra[:,a],8)
        second=np.repeat(extra[:,b+2],8)
        expected[i,~aux]=np.where(select!=bool(swap),first,second)[~aux]
    print('seed  arm      delay  intact  target  other  equal  off   transfer  binding  joint   loss')
    for seed,pair in results['summaries'].items():
        joined={}
        start=set()
        finish=set()
        for arm in ['adaptive','static']:
            name=seed+'-'+arm
            rec=results['arms'][name]
            assert rec['parameters']==39751680 and rec['updates']==768
            start.add(rec['start'])
            finish.add(rec['end'])
            hist=np.asarray(read('data/'+name+'.json'))
            assert hist.shape==(768,4) and np.isfinite(hist).all()
            dig=rec['score_digests']
            assert dig[0]==dig[1]==dig[16]
            file=BASE/'data'/(name+'.npz')
            assert hashlib.sha256(file.read_bytes()).hexdigest()==rec['evidence_sha256']
            with np.load(file,allow_pickle=False) as z:
                top,gap,margin,loss,share=[z[k] for k in ['winner','top_gap','margin','native_loss','share']]
            assert all(m.shape==(17,4096) for m in [top,gap,margin])
            assert loss.shape==(4096,) and share.shape==(4096,8)
            assert all(np.isfinite(m).all() for m in [top,gap,margin,loss,share])
            assert top.max()<32 and gap.min()>=0 and np.all((share>=0)&(share<=1))
            assert np.array_equal(share[aux],share[~aux])
            if arm=='static':
                assert np.all(share==share[0]) and all(dig[i]==dig[0] for i in range(2,6))
            right=(top==expected)&(gap>0)
            assert np.array_equal(right,margin>0)
            families=right.reshape(17,512,8).all(axis=2)
            transfer=np.all(families[[0,2,3,4,5]],axis=0)
            binding=np.all(families[8:16],axis=0)
            joined[arm]=binding & transfer
            if arm=='static':assert not transfer.any()
            for delay,q in [('short',15),('long',31)]:
                rows=np.isin(tokens[:,q],[36,37])
                f=rows[::8]
                assert f.sum()==256 and (rows & aux).sum()==1024 and rows.sum()==2048
                counts={k:int(families[i,f].sum()) for i,k in ((0,'intact'),(2,'same'),(3,'header'),(4,'cue'),(5,'other'))}
                counts.update(transfer=int(transfer[f].sum()),binding=int(binding[f].sum()),joint=int(joined[arm][f].sum()))
                stats=pair[arm][delay]
                for k,v in counts.items():assert stats[k]*256==v
                for i in [0,2,3,4,5,6,7]:
                    for suffix,mask in [('target',~aux),('unrelated',aux)]:
                        assert stats[data.MODES[i]+'_'+suffix]*1024==int(right[i,rows & mask].sum())
                assert abs(float(loss[rows].mean())-stats['loss'])<2e-12
                correct=np.where(select[:,None],share,1-share)
                a,b=np.split(share[rows].reshape(256,8,8),2,axis=1)
                assert abs(float(correct[rows].mean())-stats['share_correct'])<2e-7
                assert abs(float(np.abs(a-b).mean())-stats['share_change'])<2e-7
                print(seed,f'{arm:8}',f'{delay:5}',f"{counts['intact']:6}",
                      *(f'{right[i,rows & m].sum():6}' for i,m in [(0,~aux),(0,aux),(6,~aux),(7,~aux)]),
                      *(f'{counts[k]:7}' for k in ['transfer','binding','joint']),f"{stats['loss']:.8g}")
        assert len(start)==1 and len(finish)==2 and not start.intersection(finish)
        rng=np.random.default_rng(91251)
        eligible=passed=True
        for offset,d in enumerate(['short','long']):
            diff=joined['adaptive'][offset::2].astype(int)-joined['static'][offset::2].astype(int)
            samples=rng.choice(diff,(10000,256),replace=True).mean(axis=1)
            lo,hi=np.percentile(samples,[2.5,97.5])
            assert pair['interval'][d]==[lo,hi]
            a=pair['adaptive'][d]
            eligible &= a['intact']>=.7 and min(a['native_target'],a['native_unrelated'])>=.9
            passed &= a['joint']>=.5 and lo>.3
        assert eligible and passed and pair['decision']=='selective transfer'
    print('All family counts and reported metrics match.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    recount()
