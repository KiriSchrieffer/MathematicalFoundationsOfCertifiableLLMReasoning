"""Raw-model independent small domains. No pilot eligibility selection, no saved F0 inputs."""
import json
from itertools import product
from collections import Counter
from hashlib import sha256
from time import perf_counter
import argparse
import numpy as np

from ...phase3c.small import synthetic
from ...phase3c.checker import require
from ...phase3c import arithmetic as fp
from ...phase3d.coeff import coefficients
from ...phase3d2.test_half import all_cells
from ...phase3d2.half import Bound
from ..cover import Search
from ..pipeline import write, wire, ROOT
from .cover import verify
from .census import _pieces


def reference_cell(w):
    bound=Bound(w)
    c=coefficients(w)
    v,k=len(bound.U),bound.k
    edges=[]
    back=[]
    initial=[]
    for axes in all_cells(bound):
        q=axes[-1][0]
        m=max(map(max,axes))
        M=max(max(bound.s[q][i][a] for a in axis) for i,axis in enumerate(axes))
        ids=[]
        for i,axis in enumerate(axes):
            pos=[]
            p=k-max(i+1,2)+1
            dl=((2**24-1)**p<<44)>> (24*p)
            dh=-((-((2**24+1)**p<<44))>>(24*p))
            for token in axis:
                h=fp.exp_neg(fp.rn(bound.s[q][i][token]-M))
                hl,hh=h>>105,-((-h)>>105)
                def edge(target,j):
                    if j==target:return 0
                    a=int(c["a"][q,target,j])-int(c["C"][q,target,j])
                    b=int(c["b"][target,i,token,j])-int(c["E"][target,i,token,j])
                    numerator=b+min(a*dl,a*dh)//(1<<44)
                    return min(numerator*hl,numerator*hh)//(1<<44)
                pos.append(len(edges))
                edges.append([edge(m,j) for j in range(v)])
                back.append([edge(j,m) for j in range(v)])
            ids.append(pos)
        initial.append((len(initial),axes,ids,m))
    return initial,np.asarray(edges,np.int64),np.asarray(back,np.int64)


def evaluate(config):
    w,raw=synthetic(*config)
    initial,edge,back=reference_cell(w)
    solver=Search(w,edge)
    claims=solver.solve(initial,back)
    result=verify(w,initial,edge,back,claims)
    v,k=len(w["E"]),len(w["P"])
    seen=set()
    counts=Counter()
    for cell,tag in zip(initial,claims,strict=True):
        _,sets,ids,m=cell
        mapping=[dict(zip(a,x,strict=True)) for a,x in zip(sets,ids,strict=True)]
        for axes,kind in _pieces(cell,tag):
            for x in product(*axes):
                require(x not in seen and max(x)==m,"loose coverage membership")
                seen.add(x)
                y=fp.forward(w,x)
                rival=max(vv for j,vv in enumerate(y) if j!=m)
                strict=y[m]>rival
                counts["strict"]+=int(strict)
                counts["top_ties"]+=int(y[m]==rival)
                if kind in (0,"H","N"): require(strict,"positive unsound")
                elif kind!="?": require(y[m]<rival,"opposite unsound")
                addr=[row[t] for row,t in zip(mapping,x,strict=True)]
                asc=sum(edge[r] for r in addr)
                desc=sum(back[r] for r in addr)
                f=all(j==m or val>=16 for j,val in enumerate(asc))
                r=any(j!=m and val>=16 for j,val in enumerate(desc))
                require(f==(kind==0) and r==(type(kind) is int and kind<0),"F4 classification mismatch")
                counts["F4"]+=int(f)
                counts["F4_negative"]+=int(r)
    require(result["inputs"]==len(seen)==v**k and result["proved"]<=counts["strict"]<=v**k-result["refuted"],
            "capacity bracket mismatch")
    return dict(config=config,weights=sha256(raw).hexdigest(),cells=len(initial),**result,**dict(counts))


def run(full,workers):
    from concurrent.futures import ProcessPoolExecutor
    t=perf_counter()
    configs=list(product((3,5,8),(2,3,4,5),(1,4),range(10 if full else 1)))
    if not full:configs=[cfg for cfg in configs if cfg[0]**cfg[1]<=4096]
    configs.sort(key=lambda c:-(c[0]**c[1]*c[2]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=sorted(pool.map(evaluate,configs),key=lambda row:row["config"])
    totals={key:sum(x.get(key,0) for x in results) for key in
            ("cells","strict","top_ties","F4","F4_negative","proved","refuted","inputs")}
    return dict(configurations=len(results),elapsed=perf_counter()-t,totals=totals,results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    result=run(a.full,a.workers)
    if a.save:
        write(ROOT/"results"/("small.json" if a.full else "smoke.json"),wire(result))
    print(result["totals"],result["elapsed"])
