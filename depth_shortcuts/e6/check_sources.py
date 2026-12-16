"""Independent CPU check of E6 source controls using saved per-window values.

Use the separately checked overlap row indices. No models or training data are
read. A single checkpoint can support an arithmetic check of deltas only.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

DOMAINS = ('english','code','welsh')
BASE = ('native','off','equal','rotate','reverse')
NAMES = BASE + ('attenuate','magnitude_only','direction_only','zero_input',
                'zero_middle','zero_prior','swap_input','restored')
SCOPES = {'primary':None,'exclude64':'64','exclude32':'32'}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def bounds(draws):
    ordered = sorted(draws)
    need(len(ordered)==10000,'draw count')
    # Linear interpolation at the two registered quantiles.
    def at(x):
        i = int(x)
        return float((i+1-x)*ordered[i]+(x-i)*ordered[i+1])
    return [at(.025*9999),at(.975*9999)]


def estimate(values, blocked):
    need(set(values)==set(NAMES) and set(blocked)==set(DOMAINS),'cases or domains')
    raw = np.asarray([values[k] for k in NAMES],dtype=np.float64)
    need(raw.shape==(13,3,48) and np.isfinite(raw).all() and raw.min()>=0,'scores')
    need(np.array_equal(raw[0],raw[-1]),'restoration')
    rng = np.random.default_rng(61044)
    sizes = []
    by_domain = []
    draws = np.zeros((10000,len(NAMES)))
    for i,d in enumerate(DOMAINS):
        excluded = blocked[d]
        need(all(type(j) is int and 0<=j<64 for j in excluded) and
             len(set(excluded))==len(excluded),'excluded rows')
        rows = [j for j in range(48) if j+16 not in excluded]
        n = len(rows)
        need(n>=2,'insufficient data')
        sizes.append(n)
        x = raw[:,i,:][:,rows]
        by_domain.append([fmean(a)-fmean(x[0]) for a in x])
        # One matrix of bootstrap frequencies per domain, shared by all cases.
        ix = rng.integers(0,n,(10000,n)) + n*np.arange(10000)[:,None]
        weights = np.bincount(ix.ravel(),minlength=10000*n).reshape(10000,n)
        means = (weights@x.T)/n
        draws += (means-means[:,[0]])/3
    delta = {}
    for k,v,samples in zip(NAMES,zip(*by_domain),draws.T,strict=True):
        delta[k] = dict(domain=dict(zip(DOMAINS,v)),mean=fmean(v),interval=bounds(samples))
    off = delta['off']
    eligible = off['mean']>=.01 and min(off['interval'])>0
    point = limits = None
    if eligible:
        point = 1-delta['attenuate']['mean']/off['mean']
        den = draws[:,NAMES.index('off')]
        if den.min()>0:
            limits = bounds((den-draws[:,NAMES.index('attenuate')])/den)
    return dict(windows=sizes,delta=delta,eligible=eligible,ratio=point,ratio_interval=limits)


def compare(actual, expected, *, single=False):
    need(actual['windows']==expected['windows'],'row counts')
    need(set(expected['delta'])==set(NAMES),'incomplete summary')
    errors = []
    def check(x,y):
        if x is None or y is None:
            need(x is None and y is None,'ratio suppression')
        elif isinstance(x,list):
            need(isinstance(y,list) and len(x)==len(y)==2,'interval shape')
            for u,v in zip(x,y):
                check(u,v)
        else:
            need(math.isfinite(x) and math.isfinite(y),'nonfinite statistic')
            errors.append(abs(x-y))
    for name in NAMES:
        a,b = actual['delta'][name],expected['delta'][name]
        check(a['mean'],b['mean'])
        check(a['interval'],b['interval'])
        for d in DOMAINS:
            check(a['domain'][d],b['domain'][d])
    if not single:
        need(actual['eligible'] is expected['eligible'],'eligibility')
        for key in ('ratio','ratio_interval'):
            check(actual[key],expected[key])
    need(max(errors)<1e-12,'arithmetic disagreement')
    return errors


def verify(reports, split, summary):
    single = len(reports)==1
    seeds = (61,) if single else (61,62)
    need(len(reports)==len(seeds) and len({r['model_sha256'] for r in reports})==len(seeds),
         'missing or duplicate model')
    for seed,r in zip(seeds,reports):
        need(r['fixture'] is False and r['verified'] is True and r['seed']==seed and
             r['run']==f'e6-1b-learned-{seed}' and r['data']==split['data'] and
             r['tolerance']==2e-5 and set(r['cases'])==set(BASE),'replay identity')
        need(all(v['n']==144 and v['outside']==0 and 0<=v['max_abs']<=2e-5
                 for v in r['cases'].values()),'replay drift')
    if single:
        need(summary['seed']==61 and summary['model_sha256']==reports[0]['model_sha256']
             and summary['endpoint_sha256']==reports[0]['endpoint_sha256']
             and summary['rng']==61044 and summary['paired_draws']==10000,'archive identity')
    errors = []
    for scope,cut in SCOPES.items():
        blocked = split['matched_rows'][cut] if cut else {d:[] for d in DOMAINS}
        stats = [estimate(r['windows'],blocked) for r in reports]
        if single:
            errors.extend(compare(stats[0],summary['all' if not cut else scope],single=True))
            continue
        if not all(x['eligible'] for x in stats):
            for x in stats:
                x.update(ratio=None,ratio_interval=None)
        verdict = 'unresolved'
        if all(x['ratio_interval'] is not None for x in stats):
            if min(x['ratio'] for x in stats)>=.75 and min(x['ratio_interval'][0] for x in stats)>.5:
                verdict = 'predominantly scalar recovery'
            elif max(x['ratio_interval'][1] for x in stats)<.5:
                verdict = 'less than half recovered'
        need(summary[scope]['decision']==verdict,'decision disagreement')
        for seed,item in zip(seeds,stats):
            errors.extend(compare(item,summary[scope]['seeds'][str(seed)]))
    return dict(seeds=seeds,quantities=len(errors),max_abs_error=max(errors),
                scope='single seed deltas only' if single else 'both seeds and decisions')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split',type=Path)
    parser.add_argument('summary',type=Path)
    parser.add_argument('replays',type=Path,nargs='+')
    args = parser.parse_args()
    def load(path):
        return json.loads(path.read_bytes())
    print(json.dumps(verify(list(map(load,args.replays)),load(args.split),load(args.summary)),
                     indent=2,allow_nan=False))
