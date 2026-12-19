"""Independent safeguards for reporting E8. No file access or model imports."""
import math

DOMAINS = ('english', 'code', 'welsh')
SEEDS = (71, 72)
ARMS = ('dense', 'uniform-fixed', 'uniform-random', 'uniform-search',
        'varied-fixed', 'varied-random', 'varied-search')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def coverage(records):
    """Reject incomplete manifests before any analysis. Authenticate receipts separately."""
    jobs = {f'e8-main-{arm}-s{seed}': 1 if arm == 'dense' else 6 if arm.startswith('varied') else 4
            for arm in ARMS for seed in SEEDS}
    require(set(records) == set(jobs), 'fourteen registered arms required')
    for name, count in jobs.items():
        row = records[name]
        require((row['cases'], row['windows'], row['exact_restorations']) ==
                (count, 144*count, 144), 'replay coverage')


def endpoint_masks(audit):
    """Rows refer to positions in the 48-window panel, after the 16 monitors."""
    masks = {'primary': {d: [True]*48 for d in DOMAINS}}
    for width in (64, 32):
        key = str(width)
        by_domain = audit['matches'][key]
        require(set(by_domain) == set(DOMAINS), 'languages')
        masks['exclude'+key] = mask = {}
        for d in DOMAINS:
            rows = by_domain[d]
            require(len(rows) == 64, 'row count')
            keep = []
            for i, row in enumerate(rows):
                hits, peak = row['matched'], row['max_count']
                require(row['total'] == 514-width and type(hits) is int and type(peak) is int
                        and 0 <= hits <= row['total'] and peak >= 0 and (hits == 0) == (peak == 0),
                        'invalid overlap record')
                if i >= 16:
                    keep.append(peak == 0)
            require(keep.count(False) == audit['endpoint_rows_with_match'][key][d]
                    and sum(keep) >= 2, 'endpoint exclusion count')
            mask[d] = keep
    for d in DOMAINS:
        require(all(not a or b for a,b in zip(masks['exclude32'][d], masks['exclude64'][d])),
                'overlap nesting')
    return masks


def aliases(cases, windows):
    """One call per checkpoint. Preserve case names even when interventions coincide."""
    require('native' in cases and set(cases) == set(windows), 'case coverage')
    seen, shared = {}, {}
    for name in ('native', 'original', 'reassign', 'off', 'uniform', 'shift_rates'):
        if name not in cases:
            continue
        route, mode = cases[name]
        require(len(route) == 8 and all(type(j) is int for j in route)
                and sorted(route) == list(range(8)), 'assignment')
        require(mode == (name if name in ('off', 'uniform', 'shift_rates') else None), 'mode')
        key = tuple(route), mode
        if key in seen:
            first = seen[key]
            require(windows[name] == windows[first], 'same treatment with different windows')
            shared[name] = first
        else:
            seen[key] = name
    require(len(cases) == len(shared)+len(seen), 'unexpected case')
    return shared


def verdict(seeds):
    """Evaluate each seed separately. No pooling or rounding before a decision."""
    require(set(seeds) == set(SEEDS), 'both seeds required')
    labels, practical = [], []
    for seed in SEEDS:
        def sign(name, margin):
            row = seeds[seed]['contrasts'][name]
            point = row['nats']
            lo, hi = row['interval95']
            require(all(type(v) in (float, int) and math.isfinite(v) for v in (point, lo, hi))
                    and lo <= hi, 'invalid contrast')
            if point >= margin and lo > 0:
                return 1
            if point <= -margin and hi < 0:
                return -1
            return 0

        interaction = sign('interaction', .005)
        varied = sign('varied_gain', .005)
        uniform = sign('uniform_gain', .005)
        labels.append(1 if interaction == varied == 1 else
                      -1 if interaction == -1 and uniform == 1 else 0)
        practical.append((sign('dense_gap', .01), sign('varied_fixed_gap', .01)) == (1, 1))
    decision = {(1,1): 'greater benefit with varied memory',
                (-1,-1): 'greater benefit with uniform memory'}.get(tuple(labels), 'unresolved')
    return dict(interaction=decision, practical=all(practical))
