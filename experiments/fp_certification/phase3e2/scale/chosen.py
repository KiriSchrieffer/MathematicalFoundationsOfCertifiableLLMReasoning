"""Exploratory same-domain search with a computational upper certificate."""
import os
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import gzip
import gc
import json
import psutil
import time
import subprocess
import sys
from time import perf_counter
from collections import Counter
from hashlib import sha256
import numpy as np
from . import bench,choice as solver,engine as e,certificate
from ..scripts.restore import ROOT,digest
from ..pipeline import wire,require,write

OUT=ROOT/"results"/"choice_v1"


def design():
    plan=bench.design()
    require(wire(plan)==(bench.OUT/"design.json").read_bytes(),"prior version drift")
    src=("scale/choice.cpp","scale/choice.py","verification/choice.cpp","scale/rankdp.py",
         "scale/chosen.py","scale/CHAIN.md","configs/CHOICE.md","verification/choice_small.py")
    return dict(ordered=plan["ordered"],prior=digest(bench.OUT/"design.json"),
                added={k:digest(ROOT/k) for k in src},seconds=1800,ram=4*2**30)


def header(w,key):
    d=certificate.metadata(w,key)
    d.update(rule="choice-S1-C3-max-rank-v1",format="int16-le-m,n,r,7")
    return d


def solve(lib,loader,dest):
    start=perf_counter()
    w,key=loader()
    h=header(w,key)
    t=e.prepare(lib,w)
    initial=t.timing
    prep=perf_counter()
    k,v=t.k,t.v
    times=Counter()
    counts=np.zeros(5,np.int64)
    shape=(v,k,v,7)
    scores=sha256()
    for q in range(v):
        a=perf_counter()
        z=e.enclosure(lib,t,q)
        b=perf_counter()
        items,local=solver.choose(lib,t,q,z)
        c=perf_counter()
        scores.update(items)
        counts+=local
        write(dest/f"q{q}.gz",gzip.compress(items.tobytes(),compresslevel=3,mtime=0))
        d=perf_counter()
        times.update(bounds=b-a,search=c-b,writing=d-c)
    write(dest/"claimed.json",wire(dict(header=h,data=scores.hexdigest(),counts=counts.tolist())))
    produced=perf_counter()
    del items,z,t,w
    gc.collect()
    w,key=loader()
    require(h==header(w,key),"source mismatch")
    old=json.loads((dest/"claimed.json").read_bytes())
    require(h==old["header"],"header")
    t=e.prepare(lib,w)
    rebuilt=perf_counter()
    total=Counter()
    pay=sha256()
    raw_size=stored_size=0
    for q in range(v):
        a=perf_counter()
        p=dest/f"q{q}.gz"
        length=2*v*k*v*7
        with gzip.open(p,"rb") as f:r=f.read(length+1)
        require(len(r)==length,"wrong payload")
        pay.update(r)
        items=np.frombuffer(r,"<i2").reshape(shape)
        raw_size+=length
        stored_size+=p.stat().st_size
        b=perf_counter()
        z=e.enclosure(lib,t,q)
        solver.verify(lib,t,q,z,items)
        c=perf_counter()
        total.update(solver.census(k,v,q,items))
        d=perf_counter()
        times.update(read=b-a,dynamic=c-b,accounting=d-c)
    require(total["inputs"]==v**k and pay.hexdigest()==old["data"],"incomplete cover")
    checked=perf_counter()
    meta_len=(dest/"claimed.json").stat().st_size
    times.update(load_prepare=prep-start,generate=produced-start,rebuild=rebuilt-produced,
                 independent=checked-produced,total=checked-start,compile_separate=lib.meta["compile_s"])
    return dict(header=h,query=counts.tolist(),results=dict(total),times=dict(times),initial=initial,
                recheck=t.timing,content=old["data"],bytes_archive=stored_size+meta_len,
                raw_size=raw_size+meta_len,compiler=lib.meta)


def row(folder,q,k,v):
    r=gzip.decompress((folder/f"q{q}.gz").read_bytes())
    return np.frombuffer(r,"<i2").reshape((v,k,v,7))


def compare(folder,shape,seed,record):
    old=bench.OUT/shape/str(seed)
    source=json.loads((old/"seal.json").read_bytes())["header"]
    require(all(source[k0]==record["header"][k0] for k0 in ("source","graph","shape","weights")),"model")
    prev={key:value for key,value in source.items() if key!="scores"}
    _,_,flags=certificate.unpack((old/"certificate.gz").read_bytes(),prev)
    k,v=record["header"]["shape"][:2]
    samples=json.loads((old/"samples.json").read_bytes())["rows"]
    by_q=[[] for _ in range(v)]
    for group,x,_,_,_,gap in samples:by_q[x[-1]].append((x,gap))
    counts=Counter()
    sha=sha256()
    for q in range(v):
        current=row(folder,q,k,v)
        sha.update(current)
        known=flags[0,q]
        require(np.array_equal(current[:,0,0,2]>0,known[:,0,0]>=3) and
                np.array_equal(current[:,1:,:-1,2]>0,known[:,1:,1:]>=3),"natural order changed")
        for x,gap in by_q[q]:
            m=max(x)
            low=[a for a in x[:-1] if a<m]
            n=len(low)
            for col in (2,4,6):
                if not n:r=0
                elif col==2:r=max(low)
                else:
                    inv=current[m,n,:m,col-1].tolist()
                    r=max(inv.index(a) for a in low)
                status=int(current[m,n,r,col])
                require(status in (0,1) and (not status or gap>0),"bad sample")
                counts["checks"]+=1
                counts["positive"]+=status
    require(sha.hexdigest()==record["content"],"status drift")
    return dict(counts)


def job(shape,seed):
    plan=design()
    require((OUT/"design.json").read_bytes()==wire(plan),"plan")
    path=OUT/shape/str(seed)
    t0=perf_counter()
    with solver.kernel() as lib:
        report=solve(lib,lambda:e.weights(shape,seed),path)
    require([shape,seed,report["header"]["source"]] in plan["ordered"],"seed")
    write(path/"seal.json",wire(report))
    verification=compare(path,shape,seed,report)
    mem=psutil.Process().memory_info()
    status=dict(verification=verification,wall_s=perf_counter()-t0,
                peak_bytes=getattr(mem,"peak_wset",mem.rss),seal=digest(path/"seal.json"))
    write(path/"audit.json",wire(status))
    x=report["results"]
    print(shape,seed,report["query"],[x[method+"_full"] for method in ("natural","chain","peel","adaptive","upper")],
          report["times"],flush=True)


def run(workers):
    plan=design()
    path=OUT/"design.json"
    if not path.exists():write(path,wire(plan))
    require(wire(plan)==path.read_bytes(),"queue drift")
    remaining=[]
    pending={}
    for shape,seed,_ in plan["ordered"]:
        f=OUT/shape/str(seed)
        if (f/"status.json").exists():
            require(json.loads((f/"status.json").read_bytes())["passed"],"earlier error")
            continue
        require(not (f/"stdout.log").exists(),"open attempt")
        remaining.append((shape,seed))
    stop=None
    while remaining or pending:
        for f,(p,out,start) in list(pending.items()):
            code=p.poll()
            elapsed=perf_counter()-start
            trouble=""
            if code is None:
                try:
                    tree=[psutil.Process(p.pid),*psutil.Process(p.pid).children(recursive=True)]
                    rss=sum(q.memory_info().rss for q in tree)
                except psutil.Error:continue
                if elapsed<plan["seconds"] and rss<plan["ram"]:continue
                trouble="budget"
                for q in reversed(tree):
                    try:q.terminate()
                    except psutil.Error:pass
                code=p.wait()
            out.close()
            del pending[f]
            passed=not code and not trouble and (f/"audit.json").exists()
            if not passed:stop=f;remaining.clear()
            write(f/"status.json",wire(dict(passed=passed,exit=code,reason=trouble,seconds=elapsed,
                         audit=digest(f/"audit.json") if passed else None)))
            print(f.parent.name,f.name,passed,round(elapsed,1),flush=True)
        if remaining and len(pending)<workers and psutil.virtual_memory().available>=3*2**30:
            name,seed=remaining.pop(0)
            f=OUT/name/str(seed)
            f.mkdir(parents=True,exist_ok=True)
            log=(f/"stdout.log").open("xb")
            flags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
            args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.scale.chosen",
                  "--job",name,str(seed)]
            pending[f]=(subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=flags),log,perf_counter())
        time.sleep(.23)
    require(not stop,f"stopped {stop}")
    require(wire(design())==path.read_bytes(),"sources changed during batch")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--job",nargs=2)
    a=parser.parse_args()
    if a.job:job(a.job[0],int(a.job[1]))
    else:run(a.workers)
