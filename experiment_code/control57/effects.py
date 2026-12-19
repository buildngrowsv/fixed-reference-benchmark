"""Predeclared effects, independent edit arithmetic and whole-family decisions."""
import math
import numpy as np

from control57.panel import check, draws

# Fields of each [query, condition] array. Each donor provides + and -.
NATIVE, OWN, SWAP, MID = range(4)
RESTORE = 12


def plan(native, contrasts, energy, limits):
    center = native.mean(axis=0)
    room = 2*np.minimum(center-limits[0],limits[1]-center)
    check(room.min()>=0,'invalid range')
    abs_d = np.abs(contrasts)
    scales = np.divide(room,abs_d,out=np.ones_like(abs_d),where=abs_d>0)
    allowed = np.minimum(1,scales.min(axis=1))
    squared = energy @ (contrasts**2).T
    target = np.minimum(energy @ ((native[0]-native[1])**2),
                        np.min(squared*allowed**2,axis=1))
    factor = np.sqrt(np.divide(target[:,None],squared,out=np.zeros_like(squared),where=squared>0))
    check((factor<=1+1e-12).all(),'amplification')
    step = .5*factor[:,:,None]*contrasts[None]
    edits = np.stack((center+step,center-step),axis=2).reshape(2,8,8)
    return target,edits


def scalar(native, contrasts, energy, limits):
    # Alternate computation in distance units via scalar Euclidean lengths.
    center = [(x+y)/2 for x,y in zip(*native)]
    edits,targets = [],[]
    for row in energy:
        def length(diff):
            return math.hypot(*(math.sqrt(e)*v for e,v in zip(row,diff)))
        maximum = length(native[0]-native[1])
        for diff in contrasts:
            length_d = length(diff)
            maximum = min(maximum,length_d)
            for x,c,lo,hi in zip(diff,center,*limits):
                if x:
                    maximum = min(maximum,length_d*2*(c-lo)/abs(x),length_d*2*(hi-c)/abs(x))
        check(maximum>=0,'invalid room')
        targets.append(maximum**2)
        pair = []
        for diff in contrasts:
            half = 0 if maximum==0 else .5*maximum/length(diff)
            pair.extend([[c+s*half*x for c,x in zip(center,diff)] for s in (1,-1)])
        edits.append(pair)
    return np.array(targets),np.array(edits)


def paths(f):
    # Input ends in [query, condition]. Output D,G1,G2,Ba,Bb,interaction.
    one,two = f[...,0,:],f[...,1,:]
    d = one[...,0]-two[...,0]
    g1,g2 = one[...,0]-one[...,2],two[...,2]-two[...,0]
    a,b = one[...,0]-two[...,2],one[...,2]-two[...,0]
    check(np.allclose(g1+b,d,atol=1e-12,rtol=0) and
          np.allclose(g2+a,d,atol=1e-12,rtol=0),'path decomposition')
    return np.stack([d,g1,g2,a,b,g1-g2],axis=-1)


def flags(data):
    f = data['F']
    intact = f[...,0]*[1,-1]>0
    flip = intact & (f[...,2]*[1,-1]<0)
    d,g1,g2,*_ = np.moveaxis(paths(f),-1,0)
    recipient = intact.all(axis=-1) & (np.minimum(g1,g2)>=np.maximum(.01,.1*d))
    ok = (data['T']>0) & (data['distance']>0).all(axis=-1)
    signed = []
    for j in (4,8):
        hi,lo,abs_hi,abs_lo = np.moveaxis(f[...,j:j+4],-1,0)
        signed.append(np.stack([hi>f[...,3],lo<f[...,3],hi-lo-np.abs(abs_hi-abs_lo)>=.01],-1))
        ok &= signed[-1].all(axis=-1)
    return dict(intact=intact,flip=flip,recipient=recipient,transfer=ok.all(axis=-1),
                usable=(data['T']>0) & (data['distance']>0).all(axis=-1),
                signs=np.stack(signed,-1),preference=np.sign(f))


def compare(a,b):
    check(set(a)==set(b),'fields')
    for key in a:
        x,y = a[key],b[key]
        check(x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
              and np.allclose(x,y,atol=2e-5,rtol=0 if key=='F' else 2e-5), 'drift '+key)
    left,right = flags(a),flags(b)
    for k in left:
        check(np.array_equal(left[k],right[k]),'decision drift '+k)


def summarize(data,independent=False):
    # Data start with [family, row order, logical query].
    f = data['F']
    check(f.shape==(256,2,2,13) and np.array_equal(f[...,0],f[...,1]) and
          np.array_equal(f[...,0],f[...,12]),'incomplete or inexact')
    decision = flags(data)
    r,t = (decision[k].all(axis=1) for k in ('recipient','transfer'))
    if independent:
        for i in range(256):
            rec = transfer = True
            for order in range(2):
                x,y = f[i,order]
                margin = (x[0]-y[0])/10
                moves = (x[0]-x[2],y[2]-y[0])
                rec &= x[0]>0>y[0] and all(z>=.01 and z>=margin for z in moves)
                for q,row in enumerate((x,y)):
                    transfer &= data['T'][i,order,q]>0 and min(data['distance'][i,order,q])>0
                    for n in (4,8):
                        diff = row[n]-row[n+1]
                        blank = abs(row[n+3]-row[n+2])
                        transfer &= row[n]>row[3]>row[n+1] and diff-blank>=.01
            check(rec==r[i] and transfer==t[i],'scalar decision')
    def counts(x):
        return x.reshape(2,128,*x.shape[1:]).sum(axis=1).tolist()
    joint = (r&t).reshape(2,128)
    ix = draws()
    if independent:
        order = np.sort(np.minimum(joint[0][ix[:,0]].sum(axis=1),joint[1][ix[:,1]].sum(axis=1)))
        lower = (int(order[249])+39*int(order[250]))/5120
    else:
        samples = np.take_along_axis(joint[None],ix,axis=2).mean(axis=2)
        lower = float(np.percentile(np.min(samples,axis=1),2.5,method='linear'))
    intact = counts(decision['intact'])
    passed = min(np.ravel(intact))>=96 and min(joint.sum(axis=1))>=26 and lower>.10
    return dict(native_correct=intact,recipient=counts(r),transfer=counts(t),joint=counts(r&t),
                recipient_alone=counts(r&~t),transfer_alone=counts(~r&t),
                failed_delivery=counts(~decision['usable']),answer_reversals=counts(decision['flip']),
                swap_ties=counts(f[...,2]==0),lower=round(float(lower),12),passed=bool(passed))
