"""A persistent graph built in two groups of four connections."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import mlx.core as mx
import numpy as np
from e7.model import Routed, bank

EMPTY=(-1,)*8
ARMS=('uniform-search','varied-search','uniform-random','varied-random')


@lru_cache(maxsize=1)
def choices():
    groups=defaultdict(lambda: [set(),set()])
    for p in bank():
        for left in combinations(range(8),4):
            right=tuple(i for i in range(8) if i not in left)
            senders=tuple(sorted(p[i] for i in left))
            spans=tuple(sorted(min(abs(p[i]-i),8-abs(p[i]-i)) for i in left))
            for side,idx in enumerate((left,right)):
                groups[left,senders,spans][side].add(tuple(p[i] for i in idx))
    keys=sorted(k for k,menus in groups.items() if all(len(m)==4 for m in menus))
    if len(keys)!=8:
        raise ValueError('unexpected number of partitions')
    return tuple((key[0],*(tuple(sorted(m)) for m in groups[key])) for key in keys)


def menus(seed):
    rng=np.random.default_rng([seed,8013])
    left,*parts=choices()[int(rng.integers(8))]
    sides=(left,tuple(i for i in range(8) if i not in left))
    return tuple((side,tuple(part[j] for j in rng.permutation(4)))
                 for side,part in zip(sides,parts,strict=True))


def offers(seed,phase,route):
    idx,options=menus(seed)[phase]
    out=[]
    for assignment in options:
        new=list(route)
        for i,j in zip(idx,assignment,strict=True):
            new[i]=j
        out.append(tuple(new))
    return tuple(out)


def predetermined(seed):
    return offers(seed,1,offers(seed,0,EMPTY)[0])[0]


def decide(seed,phase,route,policy,rows,evaluate):
    options=offers(seed,phase,route)
    if policy not in ('fixed','random','search') or len(rows)%6:
        raise ValueError('policy or rows')
    def measure(block):
        losses=[float(evaluate(block,candidate)) for candidate in options]
        if not np.isfinite(losses).all() or min(losses)<0:
            raise ValueError('invalid candidate loss')
        return losses
    first,second=np.split(rows,2)
    losses=measure(first)
    index=int(np.argmin(losses)) if policy=='search' else 0
    chosen=options[index]
    blind=measure(second)
    return chosen,dict(candidates=[list(p) for p in options],losses=losses,
                       selected=index,blind=blind,blind_delta=blind[index]-blind[0])


class Growing(Routed):
    def __init__(self,cfg,arm,seed):
        super().__init__(cfg,arm,seed)
        self._start=predetermined(seed) if arm.endswith('-fixed') else EMPTY

    def branch(self,x,route,mode):
        # -1 denotes no extra input. Only valid sender indices reach take().
        branch=super().branch(x,mx.maximum(route,0),mode)
        view=(*x.shape[:2],8,-1)
        return mx.where((route>=0)[None,None,:,None],
                        branch.reshape(view),x.reshape(view)).reshape(x.shape)

    def install(self,route):
        self._start=tuple(route)
