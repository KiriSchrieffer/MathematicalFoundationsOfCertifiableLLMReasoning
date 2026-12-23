"""Sealed access traces, independent mask verification and post-hoc set checks."""
from collections import Counter
from hashlib import sha256
from math import prod
from time import perf_counter
from pathlib import Path
import numpy as np
import gzip,json
import psutil
import sys,argparse
from . import deploy as d,replay as r
from ..fast import packet
from ..scripts import paired
from ..scripts.restore import ROOT,digest
from ..pipeline import write,wire,require,signature
from ..verification.census import history,ids
from ..scripts.pilot import source

OUT=d.HERE/"historical"
FILES=("DEPLOY.md","THEORY.md","HALVING.md","tiles.cpp","strategy.py","deploy.py","replay.py","study.py")


def historical_packet(panel,seed,w):
    old=paired.OUT/panel/str(seed)
    receipt=json.loads((old/"seal.json").read_bytes())
    proof,key=packet.read_file(old/"initial.gz",receipt["header"])
    require(key==receipt["identity"] and receipt["header"]["weights"]==signature(w),"stored proof")
    return proof,history(panel,seed)[0]


def scope(shape,values):
    a,b=shape
    (x,y,z,q),m=r.array_ids(values)
    f=np.where(q==m,3,np.where(x==m,0,np.where(y==m,1,2)))
    u=np.where((f==0)|(f==3),y,x)
    v=np.where(f==2,y,z)
    nx=m+((f==0)|(f==3))
    ny=m+(f!=2)
    return (u<nx//a*a)&(v<ny//b*b)


def explicit(proof):
    # Union of reverse and all local obligations, even ones which
    # the stronger numerical verifier eventually succeeds in proving.
    elements=[]
    for q,(rows,labels) in enumerate(proof):
        for row in rows.tolist():elements.extend(ids(packet.axes(row,4,q)))
    result=np.asarray(sorted(elements),np.uint32)
    require((result[1:]>result[:-1]).all(),"non-disjoint")
    return result


def create(lib,kernel,loader,path):
    t0=perf_counter()
    w,archive=loader()
    model=d.f.prepare(kernel,w)
    tic=perf_counter()
    tr={}
    for shape in d.SHAPES:
        name="%dx%d"%shape
        report=d.create(model,lib,path/name,shape)
        tr[name]=digest(path/name/"seal.json")
    record=dict(archive=archive,weights=signature(w),seals=tr,prepare=tic-t0,generate=perf_counter()-tic)
    write(path/"seal.json",wire(record))
    return record


def check(lib,kernel,loader,path,proof,failed):
    start=perf_counter()
    w,archive=loader()
    model=d.f.prepare(kernel,w)
    pre=perf_counter()
    implicit=explicit(proof)
    require(np.isin(failed,implicit,assume_unique=True).all(),"graph reference mismatch")
    data=json.loads((path/"seal.json").read_bytes())
    require(signature(w)==data["weights"] and data["archive"]==archive,"record changed")
    require(len(proof)==64,"missing query")
    counts={}
    for shape in d.SHAPES:
        name="%dx%d"%shape
        here=path/name
        require(digest(here/"seal.json")==data["seals"][name],"policy changes")
        report=r.check(lib,model,shape,here,failed)
        expected=implicit[scope(shape,implicit)]
        require(sha256(expected).hexdigest()==report["outcomes"]["omitted"]
                and len(expected)==report["s"],"S1 support disagreement")
        write(here/"audit.json",wire(report))
        counts[name]=dict(audit=digest(here/"audit.json"),nonpositive=report["outcomes"]["nonpositive_in_scope"],
                          formal_obstacles=report["s"])
    result=dict(cases=counts,prepare=pre-start,seconds=perf_counter()-start,source=archive,
                full_nonpositive=sha256(failed).hexdigest(),full_obstacles=sha256(implicit).hexdigest(),
                seal=digest(path/"seal.json"),outstanding=len(implicit),strict=d.N-len(failed))
    write(path/"complete.json",wire(result))
    return result


def design():
    return dict(initial=digest(ROOT/"configs"/"PROSPECTIVE.lock.json"),
                known=digest(paired.OUT/"summary.json"),budget=d.BUDGETS,methods=d.METHODS,
                sources={x:digest(d.HERE/x) for x in FILES},queue=paired.paths())


def run():
    psutil.Process().cpu_affinity([14])
    sched=design()
    state=OUT/"design.json"
    if not state.is_file():write(state,wire(sched))
    require(state.read_bytes()==wire(sched),"information study version drift")
    receipts=[]
    with d.build() as (lib,kernel,meta):
        if not (OUT/"build.json").exists():write(OUT/"build.json",wire(meta))
        for i,(panel,seed) in enumerate(sched["queue"]):
            path=OUT/panel/str(seed)
            if not (path/"complete.json").exists():
                require(not path.exists(),"partial model in "+str(path))
                load=source(panel,seed)
                create(lib,kernel,load,path)
                # No reference, roots, or exact cardinality provided until here.
                proof,failed=historical_packet(panel,seed,load()[0])
                stats=check(lib,kernel,load,path,proof,failed)
                print(panel,seed,i+1,stats["outstanding"],round(stats["seconds"],2),flush=True)
            receipts.append([panel,seed,digest(path/"complete.json")])
    require(state.read_bytes()==wire(design()),"source drift")
    if not (OUT/"closed.json").is_file():write(OUT/"closed.json",wire(receipts))
    else:require(wire(receipts)==(OUT/"closed.json").read_bytes(),"receipts")


if __name__=="__main__":run()
