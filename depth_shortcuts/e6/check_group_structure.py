"""Independently check E6 coefficient partitions using pairwise distances.

Takes the private --include-routes JSON on stdin. No training or MLX imports.
Verifies the coefficient decomposition only, without access to hidden states.
"""
from itertools import combinations
import json
from math import dist, fsum, isfinite
import struct
import sys

UNIFORM = [struct.unpack('<f',struct.pack('<f',1/3))[0]]*3


def spread(vectors):
    return fsum(dist(a,b)**2 for a,b in combinations(vectors,2))/len(vectors)


def check(record):
    errors=[]
    for r in record['rows']:
        junctions=r['routes']
        all_rows=[row for j in junctions for row in j]
        if not all(len(row)==3 and abs(fsum(row)-1)<3e-7 and min(row)>=0 for row in all_rows):
            raise ValueError('route')
        total=fsum(dist(row,UNIFORM)**2 for row in all_rows)
        errors.append(abs(r['squared_change']-total))
        for k,x in enumerate(r['mean_weights']):
            errors.append(abs(x-fsum(row[k] for row in all_rows)/len(all_rows)))
        if not total:
            if r['step']!=0 or r['fractions'] is not None:
                raise ValueError('no movement')
            continue
        within=fsum(spread(j) for j in junctions)
        pooled=spread(all_rows)
        for key,s in [('group',within),('junction',pooled-within),('shared',total-pooled)]:
            errors.append(abs(r['fractions'][key]-s/total))
    if len(record['rows'])!=10 or not all(isfinite(x) and x<1e-11 for x in errors):
        raise ValueError('coefficient decomposition')
    return dict(run=record['run'],probes=len(record['rows']),max_abs_error=max(errors))


if __name__=='__main__':
    print(json.dumps([check(r) for r in json.load(sys.stdin)]))
