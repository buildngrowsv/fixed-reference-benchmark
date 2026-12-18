"""Standalone numerical reconstruction for a complete, reviewed E8 packet.

Python 3.12 and NumPy 2.5.5. No training libraries, repository or network needed.
The input digest must come from a separately trusted source. This checks the
numbers in that file. It cannot attest to the underlying model executions.
"""
import argparse
import hashlib
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

SEEDS = ('71', '72')
DOMAINS = ('english', 'code', 'welsh')
ARMS = ('dense', 'uniform-fixed', 'uniform-random', 'uniform-search',
        'varied-fixed', 'varied-random', 'varied-search')
LABELS = ('native', 'original', 'reassign', 'off', 'uniform', 'shift_rates')
SCOPES = ('primary', 'exclude64', 'exclude32')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, names):
    require(type(obj) is dict and set(obj) == set(names), 'unexpected or missing fields')


def integer(x, lo, hi):
    require(type(x) is int and lo <= x <= hi, 'invalid integer')
    return x


def numeric(x):
    require(type(x) in (float, int) and math.isfinite(x), 'expected finite number')
    return x


def vector(values, size, *, route=False):
    require(type(values) is list and len(values) == size, 'invalid vector length')
    for x in values:
        if route:
            integer(x, -1, 7)
        else:
            require(numeric(x) >= 0, 'negative measurement')
    return values


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
            + '\n').encode('ascii')


def load(path, expected):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20,
            'expected one regular file of at most one MiB')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, 'input digest mismatch')
    packet = json.loads(raw)
    require(canonical(packet) == raw, 'noncanonical or duplicate fields')
    fields(packet, ('arms', 'exclude32', 'exclude64'))
    fields(packet['arms'], SEEDS)
    for seed in SEEDS:
        fields(packet['arms'][seed], ARMS)
    masks = {'primary': [list(range(48)) for _ in DOMAINS]}
    for scope, counts in [('exclude64', (0, 2, 0)), ('exclude32', (0, 4, 3))]:
        fields(packet[scope], DOMAINS)
        masks[scope] = []
        for domain, count in zip(DOMAINS, counts, strict=True):
            skip = vector(packet[scope][domain], count)
            require(skip == sorted(set(integer(i, 0, 47) for i in skip)), 'bad excluded rows')
            masks[scope].append([j for j in range(48) if j not in skip])
    for small, large in zip(masks['exclude32'], masks['exclude64'], strict=True):
        require(set(small) <= set(large), 'exclusions must nest')
    return packet['arms'], masks


def partitions():
    """Derive both groups from full legal matchings, in registered key order."""
    groups = {}
    indices = tuple(range(8))
    legal = 0
    for route in permutations(indices):
        gaps = [min((i-j) % 8, (j-i) % 8) for i,j in enumerate(route)]
        if sorted(gaps) != [2,2,3,3,3,3,4,4]:
            continue
        legal += 1
        for left in combinations(indices, 4):
            x = tuple(route[i] for i in left)
            y = tuple(route[i] for i in indices if i not in left)
            key = left, tuple(sorted(x)), tuple(sorted(gaps[i] for i in left))
            groups.setdefault(key, set()).add((x,y))
    out = []
    for key in sorted(groups):
        x,y = (sorted(set(col)) for col in zip(*groups[key]))
        if len(x) == len(y) == 4:
            require(len(groups[key]) == 16, 'missing combination')
            out.append((key[0],x,y))
    require(legal == 160 and len(out) == 8, 'graph design')
    return out


def menus(seed, bank):
    rng = np.random.default_rng([int(seed), 8013])
    first, a, b = bank[int(rng.integers(8))]
    second = tuple(i for i in range(8) if i not in first)
    return [(sites, [choices[i] for i in rng.permutation(4)])
            for sites,choices in ((first,a),(second,b))]


def install(route, group, choice):
    sites, options = group
    result = route.copy()
    for site, sender in zip(sites, options[choice], strict=True):
        result[site] = sender
    return result


def validate(row, seed, arm, groups):
    fields(row, ('format','seed','arm','initial','rates','events',
                 'training_seconds','replay_seconds','cases'))
    integer(row['format'], 1, 1)
    integer(row['seed'], int(seed), int(seed))
    require(arm == row['arm'], 'arm identity')
    varied = arm.startswith('varied-')
    rates = [.5]*8
    if varied:
        rng = np.random.default_rng(int(seed)+7103)
        rates = rng.permutation([1/16,1/4,3/4,15/16]*2).tolist()
    require(vector(row['rates'], 8) == rates, 'rate order')
    dense = arm == 'dense'
    empty = [-1]*8
    preset = install(install(empty, groups[0], 0), groups[1], 0)
    initial = preset if dense or arm.endswith('-fixed') else empty
    require(vector(row['initial'], 8, route=True) == initial, 'initial route')
    events = row['events']
    require(type(events) is list and len(events) == (0 if dense else 2), 'event count')
    current, alternative = initial, empty
    indices, diagnostics = [], []
    for k, event in enumerate(events):
        fields(event, ('step','candidates','losses','blind','selected','blind_delta'))
        step = (k+1)*1024
        integer(event['step'], step, step)
        offers = [install(current, groups[k], i) for i in range(4)]
        require(event['candidates'] == offers, 'offer or retained sender')
        for assignment in event['candidates']:
            vector(assignment, 8, route=True)
        losses = vector(event['losses'], 4)
        choice = min(range(4), key=losses.__getitem__) if arm.endswith('-search') else 0
        integer(event['selected'], choice, choice)
        held = vector(event['blind'], 4)
        diff = held[choice]-held[0]
        require(numeric(event['blind_delta']) == diff, 'held diagnostic')
        indices.append(choice)
        diagnostics.append(diff)
        current = offers[choice]
        alternative = install(alternative, groups[k], (choice+1) % 4)
    labels = LABELS[:1 if dense else 6 if varied else 4]
    fields(row['cases'], labels)
    aliases, prior, windows = {}, {}, {}
    for name in labels:
        case = row['cases'][name]
        fields(case, ('route','windows','replay'))
        expected = {'original':preset, 'reassign':alternative}.get(name, current)
        require(vector(case['route'],8,route=True) == expected, 'intervention route')
        err = case['replay']
        fields(err, ('n','outside','mean_abs','max_abs'))
        integer(err['n'],144,144)
        integer(err['outside'],0,0)
        require(0 <= numeric(err['mean_abs']) <= numeric(err['max_abs']) <= 2e-5,
                'replay tolerance')
        fields(case['windows'], DOMAINS)
        windows[name] = np.array([vector(case['windows'][d],48) for d in DOMAINS],
                                 dtype=np.float64)
        key = tuple(expected), name if name in ('off','uniform','shift_rates') else None
        if key in prior:
            first = prior[key]
            require(np.array_equal(windows[name],windows[first]), 'alias changed scores')
            aliases[name] = first
        else:
            prior[key] = name
    train = integer(row['training_seconds'],1,129600)
    replay = integer(row['replay_seconds'],1,3600)
    targets = 4096*24*512
    summary = dict(choices=indices,blind_deltas=diagnostics,aliases=aliases,
                   training_attempt_seconds=train,replay_seconds=replay,
                   gradient_targets=targets,proposal_forward_targets=len(events)*4*24*512,
                   gradient_targets_per_charged_second=targets/train)
    if not dense:
        summary.update(initial=initial,final=current,preset=preset,
                       different_senders=sum(i!=j for i,j in zip(current,preset,strict=True)))
    return windows, summary

def contributions(arms):
    """Construct paired differences before sampling. All arms share window order."""
    yield from ((('native',a), arms[a]['native']) for a in ARMS)
    for a, conditions in arms.items():
        for label, score in conditions.items():
            if label != 'native':
                yield ('interventions',a,label), score-conditions['native']

    def difference(x,y):
        return arms[x]['native']-arms[y]['native']

    gain = {}
    for kind in ('varied','uniform'):
        gain[kind] = difference(kind+'-random',kind+'-search')
        yield ('contrasts',kind+'_gain'), gain[kind]
        yield ('contrasts',kind+'_timing'), difference(kind+'-fixed',kind+'-random')
    yield ('contrasts','interaction'), gain['varied']-gain['uniform']
    yield ('contrasts','dense_gap'), difference('dense','varied-search')
    yield ('contrasts','varied_fixed_gap'), difference('varied-fixed','varied-search')


def estimate(arms, keep):
    """Each row of multiplicities represents one draw from one domain."""
    rng = np.random.default_rng(808)
    weights = []
    for positions in keep:
        size = len(positions)
        ids = rng.integers(size, size=(10000,size))
        counts = np.zeros((10000,size), dtype=np.int32)
        np.add.at(counts,(np.arange(10000)[:,None], ids),1)
        require((counts.sum(axis=1)==size).all(), 'draw sizes')
        weights.append(counts.astype(np.float64)/size)

    out = dict(windows={d:len(ids) for d,ids in zip(DOMAINS,keep,strict=True)},
               native={}, contrasts={}, interventions={a:{} for a in ARMS})
    count = 0
    for path, values in contributions(arms):
        means = {}
        replicated = np.zeros(10000)
        for i, domain in enumerate(DOMAINS):
            v = values[i,keep[i]]
            means[domain] = math.fsum(v)/len(v)
            replicated += weights[i] @ v
        replicated.sort()

        def percentile(q):
            index = 9999*q
            k = int(index)
            return float((replicated[k] + (replicated[k+1]-replicated[k])*(index-k))/3)

        parent = out
        for name in path[:-1]:
            parent = parent[name]
        require(path[-1] not in parent, 'duplicate estimate')
        parent[path[-1]] = dict(nats=math.fsum(means.values())/3, domains=means,
                                interval95=[percentile(.025),percentile(.975)])
        count += 1
    require(count == 38, 'incomplete statistics')
    return out


def verdict(results):
    labels = []
    practical = True
    for seed in SEEDS:
        rows = results[seed]['contrasts']

        def positive(name, margin=.005):
            return rows[name]['nats'] >= margin and rows[name]['interval95'][0] > 0

        x = rows['interaction']
        if positive('interaction') and positive('varied_gain'):
            labels.append('varied')
        elif x['nats'] <= -.005 and x['interval95'][1] < 0 and positive('uniform_gain'):
            labels.append('uniform')
        else:
            labels.append(None)
        practical &= positive('dense_gap',.01) and positive('varied_fixed_gap',.01)
    answer = 'unresolved'
    if labels[0] and labels[0] == labels[1]:
        answer = f'greater benefit with {labels[0]} memory'
    return dict(interaction=answer, practical=practical)


def reconstruct(path, expected):
    require(np.__version__ == '2.5.5', 'use the registered NumPy version')
    records, masks = load(path, expected)
    options = partitions()
    scores, design = {}, {}
    named, distinct = 0, 0
    # Complete all structural checks before the first estimate.
    for seed in SEEDS:
        groups = menus(seed, options)
        scores[seed], design[seed] = {}, {}
        for arm in ARMS:
            w, meta = validate(records[seed][arm], seed, arm, groups)
            scores[seed][arm] = w
            design[seed][arm] = meta
            named += len(w)
            distinct += len(w)-len(meta['aliases'])
    require(named == 62, 'case count')
    out = dict(input_sha256=expected, design=design, named_conditions=named,
               distinct_within_checkpoints=distinct, replay_comparisons=144*named)
    for scope in SCOPES:
        result = {seed:estimate(scores[seed],masks[scope]) for seed in SEEDS}
        out[scope] = dict(seeds=result,decision=verdict(result))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.packet, args.sha256), indent=2, allow_nan=False))
