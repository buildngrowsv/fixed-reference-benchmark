"""Reconstruct an E8 main graph without MLX or training imports."""
from e7.audit_search import require
from e8.audit import reference,reconstruct

ARMS=('dense',)+tuple(k+'-'+p for k in ('uniform','varied') for p in ('fixed','random','search'))
SEEDS=(71,72)
DOMAINS=('english','code','welsh')


def resolve(seed,arm,steps,events,through):
    require(seed in SEEDS and arm in ARMS and steps in (8,4096),'main design')
    require(type(through) is int and 0<=through<=steps,'through')
    timetable=[] if arm=='dense' else [s for s in (steps//4,steps//2) if s<=through]
    require([e['step'] for e in events]==timetable,'event times')
    menus=reference(seed)
    def assemble(indices):
        result=[-1]*8
        for (sites,options),idx in zip(menus,indices,strict=True):
            for site,source in zip(sites,options[idx],strict=True):
                result[site]=source
        return result
    baseline=assemble([0,0])
    if arm=='dense':
        # This is a placeholder for the decoder argument. No branch is constructed.
        return baseline,baseline,{'native':[baseline,None]}
    fixed=arm.endswith('-fixed')
    if fixed:
        # The prewired arm scores replacements temporarily. Remove the still
        # connected second group only for the shared growing-policy audit.
        normalized=[]
        for i,e in enumerate(events):
            expected=[]
            for j in range(4):
                pick=[0,0]
                pick[i]=j
                expected.append(assemble(pick))
            require(e['candidates']==expected,'fixed counterfactuals')
            if i==0:
                for p in expected:
                    for k in menus[1][0]:
                        p[k]=-1
            normalized.append(dict(e,candidates=expected))
        reconstruct(normalized,arm.replace('fixed','random'),steps,through,seed)
        start=route=baseline
    else:
        routes,_=reconstruct(events,arm,steps,through,seed)
        start,route=routes[0],routes[max(routes)]
    if through<steps:
        return start,route,{}
    alt=assemble([(e['selected']+1)%4 for e in events])
    require(sorted(route)==list(range(8)) and route!=alt,'final or alternative graph')
    cases={'native':[route,None],'off':[route,'off'],'original':[baseline,None],
           'reassign':[alt,None]}
    if arm.startswith('varied'):
        cases.update(uniform=[route,'uniform'],shift_rates=[route,'shift_rates'])
    return start,route,cases
