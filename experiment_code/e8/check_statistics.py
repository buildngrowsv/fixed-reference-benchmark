"""Cross-check the E8 window estimator using independently resampled arm means.

Uses synthetic windows by default. The compare() routine can check a recorded
panel and its corresponding estimate without loading any model or training data.
"""
import json
import numpy as np


def compare(scores,mask,estimate):
    rng=np.random.default_rng(808)
    domain_names=('english','code','welsh')
    means={}
    draws={}
    for i,d in enumerate(domain_names):
        valid=[j for j in range(48) if mask[i,j]]
        if estimate['windows'][d]!=len(valid) or len(valid)<2:
            raise ValueError('windows')
        # The primary code indexes per-window contrasts by sampled row IDs.
        # Here count the multiplicity of each row, then combine arms after
        # calculating their bootstrapped means separately.
        samples=rng.integers(len(valid),size=(10000,len(valid)))
        trials=np.arange(10000)[:,None]*len(valid)+samples
        weights=np.bincount(trials.ravel(),minlength=10000*len(valid)).reshape(10000,-1)
        for arm,cases in scores.items():
            for case,array in cases.items():
                x=array[i,valid]
                key=(arm,case)
                means.setdefault(key,[]).append(float(x.mean()))
                draws[key]=draws.get(key,0.)+(weights@x)/(3*len(valid))
    errors=[]
    def check(row,positive,negative=()):
        def total(source):
            return sum(np.asarray(source[key]) for key in positive)-sum(np.asarray(source[key]) for key in negative)
        v=total(means)
        expected=[*v,v.mean(),*np.percentile(total(draws),[2.5,97.5])]
        actual=[*(row['domains'][d] for d in domain_names),row['nats'],*row['interval95']]
        errors.extend(abs(np.array(expected)-actual))
    for arm,cases in scores.items():
        native=(arm,'native')
        check(estimate['native'][arm],[native])
        for mode in cases:
            if mode!='native':
                check(estimate['interventions'][arm][mode],[(arm,mode)],[native])
    def key(s):
        return [(arm,'native') for arm in s.split()]
    for name,a,b in (
        ('interaction','varied-random uniform-search','uniform-random varied-search'),
        ('varied_gain','varied-random','varied-search'),
        ('uniform_gain','uniform-random','uniform-search'),
        ('varied_timing','varied-fixed','varied-random'),
        ('uniform_timing','uniform-fixed','uniform-random'),
        ('varied_fixed_gap','varied-fixed','varied-search'),
        ('dense_gap','dense','varied-search')):
        check(estimate['contrasts'][name],key(a),key(b))
    if len(errors)!=228 or not np.isfinite(errors).all() or max(errors)>1e-12:
        raise ValueError('numerical disagreement')
    return dict(values=len(errors),max_abs=float(max(errors)))


def synthetic():
    from e8.analyze import estimate
    rng=np.random.default_rng(2208)
    data={'dense':{'native':rng.uniform(1,5,(3,48))}}
    for kind in ('uniform','varied'):
        cases=['native','off','original','reassign']
        if kind=='varied':
            cases+=['uniform','shift_rates']
        for policy in ('fixed','random','search'):
            data[kind+'-'+policy]={k:rng.uniform(1,5,(3,48)) for k in cases}
    out={'fixture':True}
    for label,mask in [('complete',np.ones((3,48),bool)),('unequal',rng.random((3,48))>.15)]:
        out[label]=compare(data,mask,estimate(data,mask))
    return out


if __name__=='__main__':
    print(json.dumps(synthetic(),indent=2,allow_nan=False))
