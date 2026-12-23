"""Direct support tests for C1-C3 and arbitrary input witness mutations."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product,combinations
from hashlib import sha256
from collections import Counter
from time import perf_counter
import argparse
import numpy as np
from .scale_small import local,synthetic,coefficients
from ..scale import choice as c,engine as e,rankdp
from ..pipeline import require,wire,write,ROOT
from ...phase3c.arithmetic import forward


def special():
    total=0
    for m in range(1,11):
        for n in (1,2,3,7,19):
            prefixes=[x**n for x in range(m+1)]
            weights=[prefixes[i]-prefixes[i-1] for i in range(1,m+1)]
            for bits in range(1<<m):
                p=[r for r in range(1,m+1) if bits>>(r-1)&1]
                by_dp=rankdp.curve(p,weights,2)
                values=c.ends(p,m,prefixes)
                require(values[:3]==[z[0] for z in by_dp] and values[-1]==sum(weights[z-1] for z in p),
                        "cut shortcut")
                total+=1
    return total


def run_case(lib,cfg):
    v,k=cfg[:2]
    w,raw=synthetic(*cfg)
    t=e.prepare(lib,w)
    tables=coefficients(w)
    summary=Counter()
    tests=Counter()
    for q in range(v):
        h=e.enclosure(lib,t,q)
        a,counters=c.choose(lib,t,q,h)
        c.verify(lib,t,q,h,a)
        summary.update(c.census(k,v,q,a))
        for m in range(q,v):
            rows={(i,t0):local(tables,h,q,m,i,t0,k)[:,0] for i in range(k)
                  for t0 in ([q] if i==k-1 else range(m+1))}
            limit=k-1-int(q!=m) if m else 0
            for n in range(limit+1):
                last=a[m,n,:m].T.tolist()
                _,_,nat,alt1,claim1,alt2,claim2=last
                orders=[list(range(m)),alt1,alt2] if n else [[],[],[]]
                fail=set()
                tally=[set(),set(),set()]
                for slots in combinations(range(k-1),n):
                    for tokens in product(range(m),repeat=n):
                        x=[m]*(k-1)+[q]
                        for index,token in zip(slots,tokens,strict=True):x[index]=token
                        costs=sum(rows[i,t0] for i,t0 in enumerate(x))
                        strict=all(j==m or value>=16 for j,value in enumerate(costs))
                        if strict:
                            y=forward(w,tuple(x))
                            require(y[m]>max(z for j,z in enumerate(y) if m!=j),"incorrect direct sign")
                            tests["passed_support"]+=1
                        else:
                            fail.add(frozenset(tokens))
                            for j,order in enumerate(orders):
                                tally[j].add(max((order.index(t) for t in tokens),default=0))
                        tests["members"]+=1
                if n==0:
                    require(int(a[m,0,0,2])==int(not fail),"unary")
                    continue
                for blocked,claims in zip(tally,(nat,claim1,claim2),strict=True):
                    require(claims==[int(r not in blocked) for r in range(m)],"rank witness")
                B={t0 for t0 in range(m) if frozenset([t0]) in fail}
                deg=[-1 if x in B else sum(frozenset([x,b]) not in fail for b in B) for x in range(m)]
                caps=[i+z for i,z in enumerate(sorted(d for d in deg if d>=0),1)]
                require(last[0]==deg and [z for z in last[1] if z>0]==caps,"compatibility")
                tests["pairs"]+=len(B)*(m-len(B))
                tests["verified_ranks"]+=3*m
            if m>q and limit>=1:
                for idx in [0,1,2,3,4,5,6]:
                    damaged=a.copy()
                    damaged[m,1,0,idx]+=1
                    try:c.verify(lib,t,q,h,damaged)
                    except ValueError:tests["mutations"]+=1
                    else:raise AssertionError("modified item was accepted")
    require(summary["inputs"]==tests["members"]==v**k,"coverage")
    return dict(config=cfg,weights=sha256(raw).hexdigest(),summary=dict(summary),tests=dict(tests))


def batch(configs):
    with c.kernel() as lib:return [run_case(lib,cfg) for cfg in configs]


def main(workers,save):
    t=perf_counter()
    configs=list(product((3,5,8),(2,3,4,5),(1,4),range(10)))
    configs.sort(key=lambda f:-f[0]**f[1]*f[2])
    shortcuts=special()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=sorted([r for items in pool.map(batch,[configs[i::workers] for i in range(workers)]) for r in items],
                    key=lambda r:r["config"])
    totals=Counter()
    checks=Counter()
    for r in rows:
        totals.update(r["summary"])
        checks.update(r["tests"])
    obj=dict(seconds=perf_counter()-t,data=rows,shortcuts=shortcuts,summary=dict(totals),tests=dict(checks))
    if save:write(ROOT/"results/choice_small.json",wire(obj))
    print(obj["seconds"],obj["shortcuts"],obj["summary"],obj["tests"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    opt=p.parse_args()
    main(opt.workers,opt.save)
