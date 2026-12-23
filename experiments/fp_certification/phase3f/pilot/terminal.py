"""Labelled audit only. Exact semantic capacity bounds on residual full-rank roots.

Never loaded in the procedure for a new weight. No order derived from the
reference is charged to the proposer as an algorithmic gain.
"""
from .base import PANEL,OUT,cohort,oldfile,h,need,np
from ...phase3e2.analysis.review_timing import evidence
from math import comb
import csv,gzip,json


def bits(mask):
    while mask:
        least=mask&-mask
        yield least
        mask-=least


def witness(m,n,edges,order):
    """Recompute every rejected rank directly from its last occupied symbol."""
    need(sorted(order)==list(range(m)),"permutation")
    pos=[0]*m
    for j,a in enumerate(order,1):pos[a]=j
    refused={max(pos[z.bit_length()-1] for z in bits(edge)) for edge in edges}
    return m**n-sum(i**n-(i-1)**n for i in refused),refused


def blocks(e,ref):
    shape,seed=e["shape"],e["seed"]
    k=int(shape[0])
    data=(OUT/"bracket"/"models"/f"{seed}.json").read_bytes()
    panel=json.loads(data)
    profiles=json.loads(gzip.decompress((OUT/"profiles"/f"{seed}.gz").read_bytes()))
    requests=profiles["roots"]
    need(profiles["sha"]==h(data) and profiles["n0"]==0 and panel["n0_open"]==0 and
         len(requests)==panel["roots"]-panel["roots_yes"],"unresolved set")
    if not requests:return
    path=PANEL/"proof"/shape/str(seed)
    meta=json.loads(oldfile(path/"audit.json"))
    need(meta["weights"]==panel["weights"]==ref["weights"] and meta["entry"]==e,"identity")
    ids,_=evidence.member_ids(path,k,meta)
    need(h(ids)==ref["labels_sha"],"reference")
    digits=np.column_stack([(ids>>j)&63 for j in range(6*(k-1),-1,-6)])
    top=np.max(digits,axis=1)
    low=digits[:,:-1]<top[:,None]
    code=(digits[:,-1]*64+top)*k+np.sum(low,axis=1)
    del low
    target=set()
    for q,m,n,flag,outer,*candidates in requests:
        need((q,m,n) not in target,"duplicate residual")
        target.add((q,m,n))
        subset=digits[code==(q*64+m)*k+n,:-1]
        obstacles=np.zeros(len(subset),np.uint64)
        for column in subset.T:
            obstacles|=(column<m).astype(np.uint64)<<column
        edges=set(np.unique(obstacles).tolist())
        need(0 not in edges and all(z>>m==0 and z.bit_count()<=n for z in edges),"edge")
        buf=gzip.decompress(oldfile(path/"orders"/f"q{q}.gz"))
        a=np.frombuffer(buf,"<i2").reshape(64,k,64,7)[m,n,:m]
        orders=[list(range(m)),a[:,3].tolist(),a[:,5].tolist()]
        def total(p):return sum(i**n-(i-1)**n for i in p)
        values=[total(p) for p in candidates]
        actual=[witness(m,n,edges,order) for order in orders]
        for j,(_,refused) in enumerate(actual):
            verified=[i+1 for i,flag in enumerate(a[:,2*j+2]) if flag]
            need(verified==candidates[j] and not refused.intersection(verified),"positive rank")
        winner=max(range(len(values)),key=values.__getitem__)
        best=max(range(3),key=lambda i:actual[i][0])
        scale=comb(k-1,n)
        need(len(subset)<=scale*(m**n-actual[best][0]),"whole mass")
        yield dict(seed=seed,shape=shape,q=q,m=m,n=n,mult=scale,nonpositive=len(subset),
                   signed_upper=total(outer),deployed=values[winner],
                   true_deployed_order=actual[winner][0],best_of_three=actual[best][0],
                   best_order=orders[best],edges=sorted(edges))


def groups():
    with (OUT/"short_audit"/"models.csv").open(encoding="utf-8") as f:
        ref={int(r["seed"]):r for r in csv.DictReader(f)}
    cases=[e for e in cohort() if e["seed"] in ref]
    need(len(cases)==len(ref)==128,"coverage")
    for e in cases:
        yield ref[e["seed"]],list(blocks(e,ref[e["seed"]]))
