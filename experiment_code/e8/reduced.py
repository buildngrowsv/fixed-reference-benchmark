"""Pure projection of one E8 record to an explicit numerical schema.

This code opens no files. The caller must authenticate the private inputs
separately and verify the full study before considering any real export.
The output cannot establish that training, scoring or replay occurred.
"""
import json
import math

ARMS = ('dense', 'uniform-fixed', 'uniform-random', 'uniform-search',
        'varied-fixed', 'varied-random', 'varied-search')
DOMAINS = ('english', 'code', 'welsh')
CASES = ('native', 'off', 'original', 'reassign', 'uniform', 'shift_rates')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    need(type(x) in (int, float) and math.isfinite(x) and x >= 0, 'nonnegative finite value')
    return x


def count(x, low, high):
    need(type(x) is int and low <= x <= high, 'integer outside range')
    return x


def row(xs, size, fn=number):
    need(type(xs) is list and len(xs) == size, 'row length')
    return [fn(x) for x in xs]


def assignment(xs, partial=False):
    ids = row(xs, 8, lambda x: count(x, -1 if partial else 0, 7))
    active = [i for i in ids if i >= 0]
    need(len(active) == len(set(active)), 'sender repeated')
    return ids


def opening(event, step, search):
    need(count(event['step'], step, step) == step, 'step')
    values = row(event['losses'], 4)
    held = row(event['blind'], 4)
    idx = count(event['selected'], 0, 3)
    need(idx == (values.index(min(values)) if search else 0), 'selection')
    diff = held[idx]-held[0]
    need(type(event['blind_delta']) in (int,float) and math.isfinite(diff)
         and event['blind_delta'] == diff, 'blind diagnostic')
    proposals = row(event['candidates'], 4, lambda x: assignment(x, partial=True))
    return dict(step=step, candidates=proposals, losses=values, blind=held,
                selected=idx, blind_delta=diff)


def project(*, spec, events, windows, cases, errors, training_seconds, replay_seconds):
    """Map fields to fresh containers. Never copy a whole nested input object."""
    seed = count(spec['seed'], 71, 72)
    need(type(spec['arm']) is str and spec['arm'] in ARMS, 'unknown arm')
    arm = ARMS[ARMS.index(spec['arm'])]
    dense = arm == 'dense'
    varied = arm.startswith('varied-')
    names = CASES[:1 if dense else 6 if varied else 4]
    rates = row(spec['rates'], 8)
    expected = [.0625, .25, .75, .9375]*2 if varied else [.5]*8
    need(sorted(rates) == sorted(expected), 'unregistered rates')
    initial = assignment(spec['initial'], partial=True)
    if dense or arm.endswith('-fixed'):
        need(-1 not in initial, 'initially connected')
    else:
        need(initial == [-1]*8, 'initially disconnected')
    steps = [] if dense else [1024,2048]
    need(type(events) is list and len(events) == len(steps), 'opening count')
    history = [opening(e, t, arm.endswith('-search')) for e,t in zip(events, steps, strict=True)]
    need(set(cases) == set(windows) == set(errors) == set(names), 'case coverage')
    clean = {}
    for name in names:
        mode = name if name in ('off','uniform','shift_rates') else None
        pair = cases[name]
        need(type(pair) is list and len(pair) == 2 and pair[1] == mode, 'operation')
        senders = assignment(pair[0])
        need(set(windows[name]) == set(DOMAINS), 'domain coverage')
        scores = {d:row(windows[name][d], 48) for d in DOMAINS}
        check = errors[name]
        n = count(check['n'], 144, 144)
        outside = count(check['outside'], 0, 0)
        peak, mean = number(check['max_abs']), number(check['mean_abs'])
        need(mean <= peak <= .00002, 'replay discrepancy')
        clean[name] = dict(route=senders, windows=scores,
                           replay=dict(n=n, outside=outside, max_abs=peak, mean_abs=mean))
    return dict(format=1, seed=seed, arm=arm, initial=initial, rates=rates, events=history,
                training_seconds=count(training_seconds,1,129600),
                replay_seconds=count(replay_seconds,1,3600), cases=clean)


def encode(record):
    return (json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def unpack(record):
    """Rebuild the projected evidence and reject unrecognized fields at any depth."""
    table = record['cases']
    cases = {k:[v['route'], k if k in ('off','uniform','shift_rates') else None]
             for k,v in table.items()}
    fields = dict(spec={k:record[k] for k in ('seed','arm','initial','rates')},
                  events=record['events'], cases=cases,
                  windows={k:v['windows'] for k,v in table.items()},
                  errors={k:v['replay'] for k,v in table.items()},
                  training_seconds=record['training_seconds'], replay_seconds=record['replay_seconds'])
    need(encode(project(**fields)) == encode(record), 'unknown or changed fields')
    return fields
