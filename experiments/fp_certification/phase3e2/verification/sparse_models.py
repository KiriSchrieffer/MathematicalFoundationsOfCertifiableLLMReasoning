"""Separate integer checks of all sparse mask claims and FP32 terminal boxes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter
import os
import numpy as np

from ..fast import packet as p,engine as f
from ..scripts.restore import ROOT,digest
from ..pipeline import require,wire,write
from ..numerics import terminal
from ...phase3c.small import synthetic
from ...phase3c import arithmetic as fp
from ..scripts.pilot import source
from .census import history


def check_tail(model,proof,expected=None,expand=False):
    k,v=model.t.k,model.t.v
    seen={}
    counts=Counter()
    ids=[]
    for q,(rows,labels) in enumerate(proof):
        pos=0
        checked=rows if expand else rows[rows[:,3]!=0]
        for row in checked.tolist():
            axes=p.axes(row,k,q)
            key,a,b,rival=row
            m=max(map(max,axes))
            size=prod(map(len,axes))
            require(max(map(min,axes))==m and m==(key&0xffffffff)//(64*64*5),"variable target")
            if rival:
                available=list(p.bits(rival))
                actual=terminal.decide(model.w,model.front,axes,available)
                require(actual is not None and actual==int(labels[pos]),"integer interval disagreement")
                pos+=1
                tag="tie" if actual>0 else ("positive" if actual==0 else "negative")
                counts[tag+"_groups"]+=1
                counts[tag+"_single"]+=int(size==1)
                counts[tag+"_mass"]+=size
            else:
                actual=-int(key>>32)
                counts["reverse"]+=size
            if expand:
                for x in product(*axes):
                    code=0
                    for t in x:code=code*v+t
                    require(code not in seen,"duplicated items")
                    seen[code]=actual
                    if actual:ids.append(code)
        require(pos==len(labels),"terminal count")
    if expand:
        require(np.array_equal(np.array(sorted(ids),np.uint32),expected),"wrong ID payload")
    return counts,seen


def audit(lib,config,kind="normal"):
    w,raw=synthetic(*config)
    v,k,d,_=config
    if kind=="all-tie":
        w["U"]=[[0]*v for _ in range(d)]
    if kind=="plateau":
        w["U"]=[[r[0] if j%2==0 else r[1] for j in range(v)] for r in w["U"]]
        w["Q"]=[[0]*d for _ in range(d)]
    if kind=="tiny":
        w["U"]=[[x>>(149-4) for x in r] for r in w["U"]]
    model=f.prepare(lib,w,compare=True)
    header=p.meta(model,sha256(raw).hexdigest())
    proposal,summary=p.producer(model)
    binary=p.encode(header,proposal)
    proof=p.decode(binary,header)
    check=p.replay(model,proof)
    bad=p.materialize(model,proof,check)
    terms,known=check_tail(model,proof,bad,True)
    counts=Counter()
    for key,x in enumerate(product(range(v),repeat=k)):
        y=fp.forward(w,x)
        target=max(x)
        gap=y[target]-max(val for j,val in enumerate(y) if j!=target)
        reason=known.get(key,0)
        if reason==0:
            require(gap>0,"positive error")
            counts["proved"]+=1
        elif reason<0:
            require(gap<0 and y[-reason-1]>y[target],"wrong negative witness")
            counts["refuted"]+=1
        else:
            require(gap==0 and y[reason-1]==y[target] and reason-1!=target,"wrong tie")
            counts["ties"]+=1
    for name in ("proved","refuted","ties"):
        require(counts[name]==summary[name]==check[name],"outcome disagreement")
    counts["domain"]=v**k
    counts.update(terms)
    return dict(config=config,kind=kind,weights=header["weights"],evidence=sha256(binary).hexdigest(),
                counts=dict(counts))


def batch(job):
    specs,mode=job
    with f.build(columns=(mode!="pair"),gate=mode in ("gate","standalone"),standalone=mode=="standalone") as lib:
        return [audit(lib,cfg,kind) for cfg,kind in specs]


def small(workers,mode):
    start=perf_counter()
    specs=[(c,"normal") for c in product((3,5,8),(3,4,5),(2,4,7),range(10))]
    specs+=[((v,k,d,i),mode) for v,k,d,i,mode in product((3,5),(3,4,5),(2,5),range(2),
                                                       ("all-tie","tiny","plateau"))]
    specs.sort(key=lambda row:-(row[0][0]**row[0][1]*row[0][2]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records=sorted([r for x in pool.map(batch,[(specs[i::workers],mode) for i in range(workers)]) for r in x],
                       key=lambda r:(r["config"],r["kind"]))
    totals=Counter()
    for r in records:totals.update(r["counts"])
    return dict(n=len(records),seconds=perf_counter()-start,counts=dict(totals),data=records)


def pilot(folder,mode):
    from ..exhaustive.binding import verified_ids
    rows=[]
    with f.build(columns=(mode!="pair"),gate=mode in ("gate","standalone"),
                 parallel=mode!="standalone",standalone=mode=="standalone") as lib:
        for shape,seed in (("4-64",50),("4-64",123),("4-64",1951),("4-64",17194),
                           ("5-64",50),("5-64",123),("5-64",104)):
            loader=lambda:f.sc.weights(shape,seed)
            r,m,proof,ids=p.cycle(lib,loader,folder/f"{shape}-{seed}.gz",extra=True,extract=p.materialize)
            counts,_=check_tail(m,proof,ids,True)
            if shape=="4-64":failed=history("official",seed)[0]
            else:failed=verified_ids(m.w,seed)
            require(np.array_equal(failed,ids),"independent scan mismatch")
            r.update(seed=seed,shape=shape,counts=dict(counts),negative_sha256=sha256(ids).hexdigest())
            rows.append(r)
            print(shape,seed,len(failed),r["verified"]["ties"],r["bytes"],r["seconds"]["total"],flush=True)
    return dict(meta=lib.meta,sources={x.name:digest(x) for x in (ROOT/"fast").iterdir()
                if x.suffix in (".py",".cpp")},rows=rows)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--workers",type=int,default=6)
    a.add_argument("--pilot",action="store_true")
    a.add_argument("--mode",choices=("pair","column","gate","standalone"),default="standalone")
    a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args()
    output=pilot(opt.out.parent,opt.mode) if opt.pilot else small(opt.workers,opt.mode)
    write(opt.out,wire(output))
    if not opt.pilot:print(output["n"],output["counts"],output["seconds"])
