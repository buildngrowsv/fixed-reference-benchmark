"""Run the complete matched schedule once in each physical row order."""
import numpy as np

from control57.decoder import array,gates,messages,predict,Module
from control57.effects import compare,paths,plan,scalar
from control57.panel import check


def norm(a):
    return np.linalg.norm(a.astype('d').reshape(2,-1),axis=1)


def one(reader,pairs,labels,order,guard):
    # All edits are prepared from activations before any recipient score is read.
    guard()
    perm = [0,1] if order==0 else [1,0]
    def capture(i):
        s = reader.capture(pairs[i,perm])
        check(s.n==pairs.shape[-1] and s.incoming.shape==(2,8,32,256),'site alignment')
        g = gates(s)[perm]
        check((g>=reader.limits[0]).all() and (g<=reader.limits[1]).all(),'native range')
        return s,g
    donors = np.stack([capture(i)[1] for i in range(1,5)])
    contrasts = donors[:,0]-donors[:,1]
    site,native = capture(0)
    raw = array(site.incoming[:,:,site.n-1])[perm]
    msg = messages(site)[perm]
    energy = (msg**2).sum(axis=-1)
    algorithm = plan if isinstance(reader,Module) else scalar
    target,signed = algorithm(native,contrasts,energy,reader.limits)
    mid = np.broadcast_to(native.mean(axis=0),native.shape)
    edits = np.stack([native,native,native[::-1],mid,*signed.transpose(1,0,2),native],axis=1)
    edits = edits.astype('f')
    lo,hi = reader.limits
    check((edits>=lo-1e-7).all() and (edits<=hi+1e-7).all(),'gate delivery')
    guard()
    delivered,updates,post,logits = [],[],[],[]
    for i in range(13):
        if i==12:
            site,restored = capture(0)
            check(np.array_equal(restored,native),'capture restoration')
        override = None if i in (0,12) else edits[perm,i]
        y,u,z = [a[perm] for a in predict(reader,site,override)]
        if i==0:
            original = y,u,z
        if i in (1,12):
            check(all(np.array_equal(b,a) for b,a in zip(original,(y,u,z))),'own or restore')
        check(np.allclose(u,msg*edits[:,i,:,None],atol=2e-7,rtol=2e-6)
              and np.array_equal(raw+u,z),'delivered message')
        updates.append(norm(u))
        post.append(norm(z))
        delivered.append(z.astype('d'))
        logits.append(y[:,labels].astype('d'))
    sep = np.stack([norm(delivered[j]-delivered[j+1]) for j in (4,6,8,10)],axis=1)
    expected = np.sqrt(target)[:,None]
    check((np.abs(sep-expected)<=.002*expected+2e-6*np.maximum(1,norm(raw))[:,None]).all(),
          'distance after rounding')
    scores = np.stack(logits,axis=1)
    f = scores[:,:,0]-scores[:,:,1]
    guard()
    return dict(F=f,logits=scores,paths=paths(f),donors=donors,contrasts=contrasts,
                applied=edits,energy=energy,T=target,distance=sep,incoming=norm(raw),
                state=np.stack(post,axis=1),update=np.stack(updates,axis=1))


def stack(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def family(reader,pairs,labels,guard):
    pieces = [one(reader,pairs,labels,i,guard) for i in range(2)]
    compare(*pieces)
    return stack(pieces)
