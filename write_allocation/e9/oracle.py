"""Independent dictionary reader and split reconstruction. Never imports the generator."""
from hashlib import sha256
import numpy as np

def check(v,what):
    if not v: raise ValueError(what)

def rank(name,*v):
    return sha256(('e9-week1/'+name).encode()+bytearray(v)).hexdigest()

def audit(train,test):
    order = sorted([(a,b,c) for c in range(32) for b in range(c) for a in range(b)],
                   key=lambda t:rank('split',*t))
    order=[t for t in order if not (t[0]<8 and t[2]-t[0]==2)]
    held=set(order[:512])
    perms = [(a,b,c) for a in range(32) for b in range(32) for c in range(32)
             if a!=b and a!=c and b!=c]
    train_order = sorted([t for t in perms if tuple(sorted(t)) not in held and not (min(t)<8 and max(t)-min(t)==2)],
                         key=lambda t:rank('train',*t))[:6144]
    best={}
    for t in sorted(perms,key=lambda t:rank('test',*t)):
        best.setdefault(tuple(sorted(t)),t)
    test_order=[best[t] for t in order[:512]]
    result=[]
    for (x,y,z), triples in zip((train,test),(train_order,test_order),strict=True):
        n=len(triples)
        check(x.shape==(8*n,32) and y.shape==(8*n,) and z.shape==(n,4),'size')
        check(all(a.dtype==np.int32 for a in (x,y,z)),'dtype')
        for i,trip in enumerate(triples):
            noise=bytes.fromhex(rank('noise',*trip))
            alt=[a for a in sorted(range(32),key=lambda a:rank('alt',*trip,a)) if a not in trip][:4]
            check(z[i].tolist()==alt,'alternate content')
            for row in range(8*i,8*i+8):
                seq=x[row].tolist()
                end=next(j for j,a in enumerate(seq) if a in (36,37))
                check(end==[15,31][i%2] and seq[end:]==[36+row%2]+[38]*(31-end),'query')
                check(all(seq[j]==40+(noise[j]&31) for j in [0,3,4,*range(11,end)]),'distractors')
                check(seq[1:3]==([32,33] if row%8<4 else [33,32]),'dictionary')
                check(seq[5]==[32,32,33,33][row%4] and (seq[6],seq[9])==(34,35),'cue')
                check((seq[7],seq[8],seq[10])==trip,'arguments')
                expected=seq[10] if seq[end]==37 else seq[7+seq[1:3].index(seq[5])]
                check(y[row]==expected,'answer')
        for b in range(0,len(x),64):
            check(sum(x[b:b+64,15]==38)==0 and sum(x[b:b+64,31]==38)==32,'balanced delays')
        h=sha256()
        for a in (x,y,z):h.update(a.astype('<i4').tobytes(order='C'))
        result.append(h.hexdigest())
    return result
