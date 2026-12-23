"""Archive each official weight once. The solver is finished before validation inputs exist."""
import os
for var in ["OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[var]="1"
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import psutil
from ..pipeline import wire,write,require
from ..scripts.restore import ROOT,digest,OLD
from ...phase3c import arithmetic as fp
from . import engine as e,certificate as c


OUT=ROOT/"results"/"scale_v1"
PROGRAMS=("configs/SCALE.md","scale/scale.cpp","scale/engine.py","scale/certificate.py",
    "scale/bench.py","scale/budget.py","scale/__init__.py","scale/THEORY.md","verification/scale.cpp",
    "verification/scale_small.py","native.cpp","accelerated.py","pipeline.py","../phase3c/checker.py",
    "../phase3c/arithmetic.py","../phase3d/coeff.py","../phase3d/compare.cpp","../phase3d2/windows.cpp",
    "../phase3e/release.json","../phase3d2/freeze.json")


def design():
    models=[]
    for shape in e.SHAPES:
        metadata=e.manifest(shape)
        require(len(metadata)==151,"missing gross archive")
        for seed in sorted(map(int,metadata))[:10]:
            models.append([shape,seed,metadata[str(seed)]["sha256"]])
    return dict(ordered=models,sources={p:digest(ROOT/p) for p in PROGRAMS},
                seconds_per_model=1800,max_rss=4*2**30,random_count=256,flips_per_sign=32,
                sample_pcg64=[20261222,318],runner_version=1)


def inverse(orders):
    v=orders.shape[-1]
    rev=np.zeros_like(orders)
    for q in range(v):
        for m in range(q,v):
            for p in (0,1):
                rev[p,q,m,orders[p,q,m,:m]]=np.arange(1,m+1)
    return rev


def classify(rev,flags,x):
    q,m=x[-1],max(x)
    n=sum(t!=m for t in x[:-1])
    z=[]
    for p in (0,1):
        r=max(int(rev[p,q,m,t]) for t in x[:-1])
        z.append(int(flags[p,q,m,n,r]))
    return z


def ids_audit(flags,orders,failed):
    # Check two policies and their common coarse cover for every archived nonpositive input.
    rev=inverse(orders)
    v,_,k,_=flags[0].shape
    n=0
    require(failed.ndim==1 and failed.dtype==np.uint32 and
            (len(failed)==0 or (int(failed[-1])<v**k and (failed[:-1]<failed[1:]).all())),"wrong IDs")
    for start in range(0,len(failed),100000):
        part=failed[start:start+100000]
        vals=np.array([(part//v**i)%v for i in reversed(range(k))],np.int64)
        q=vals[-1]
        m=vals.max(axis=0)
        cnt=(vals[:-1]<m).sum(axis=0)
        for p in range(2):
            r=rev[p,q,m,vals[:-1]].max(axis=0)
            z=flags[p,q,m,cnt,r]
            require(np.all((z>=1)&(z<3)) and np.all(flags[p,q,m,cnt,0]<3),"false accepted member")
        n+=len(part)
    return {"domain":v**k,"strict":v**k-n,"failed":n,"false_accept":0}


def sample_audit(w,seed,flags,orders,config):
    k,v,d=e.validate(w)
    generator=np.random.Generator(np.random.PCG64([*config["sample_pcg64"],k,v,seed]))
    rev=inverse(orders)
    data=[]
    counts=Counter()
    started=time.perf_counter()
    def check(x,group):
        y=fp.forward(w,x)
        m=max(x)
        j=max((a for a in range(v) if a!=m),key=y.__getitem__)
        delta=y[m]-y[j]
        a,b=classify(rev,flags,x)
        require(min(a,b)>0 and (max(a,b)<3 or delta>0),"sample false accept")
        data.append([group,list(x),a,b,j,delta])
        counts[group]+=1
        if group=="uniform":
            counts["strict"]+=int(delta>0)
            counts["tie"]+=int(delta==0)
            counts["natural"]+=int(a>=3)
            counts["mechanism"]+=int(b>=3)
    for x in generator.integers(0,v,(config["random_count"],k)).tolist():check(x,"uniform")
    for p in (0,1):
        # Sample joint-only successes as a numerical stress probe. They do
        # not enter the uniform frequency or any coverage estimate.
        flip=np.argwhere(flags[p]==3)
        for idx in generator.permutation(len(flip))[:config["flips_per_sign"]]:
            q,m,n,r=flip[idx].tolist()
            choices=[m]*(k-1)
            if n:
                order=orders[p,q,m]
                places=generator.permutation(k-1)[:n]
                if r:
                    choices[places[0]]=int(order[r-1])
                    for i in places[1:]:choices[i]=int(order[generator.integers(r)])
                else:
                    for i in places:choices[i]=int(generator.integers(m))
            check(choices+[q],"stress"+str(p))
    return dict(counts=dict(counts),seconds=time.perf_counter()-started,rows=data)


def job(shape,seed):
    plan=json.loads((OUT/"design.json").read_bytes())
    require(plan==design(),"scale version")
    folder=OUT/shape/str(seed)
    start=time.perf_counter()
    loader=lambda:e.weights(shape,seed)
    with e.build() as lib:
        report,curves,orders,flags=c.experiment(lib,loader,folder/"certificate.gz")
        report["build"]=lib.meta
        require([shape,seed,report["header"]["source"]] in plan["ordered"],"wrong queue")
    write(folder/"budget.gz",gzip.compress(wire(curves),compresslevel=3,mtime=0))
    write(folder/"seal.json",wire(report))
    w,archive=loader()
    require(archive==report["header"]["source"],"wrong audit model")
    # No labels or verification inputs are opened before the preceding seal.
    sample=sample_audit(w,seed,flags,orders,plan)
    write(folder/"samples.json",wire(sample))
    if shape=="4-64":
        old=OLD/"results"/"official"/str(seed)
        require(digest(old/"fail.npy")==json.loads((old/"complete.json").read_bytes())["files"]["fail.npy"],
                "old truth drift")
        report["full"]=ids_audit(flags,orders,np.load(old/"fail.npy",allow_pickle=False))
    report.update(sample=sample["counts"],sample_s=sample["seconds"],shape=shape,seed=seed)
    rss=psutil.Process().memory_info()
    report.update(peaks_bytes=int(getattr(rss,"peak_wset",rss.rss)),wall_s=time.perf_counter()-start,
                  digests={p.name:digest(p) for p in folder.iterdir() if p.suffix in (".gz",".json")})
    write(folder/"audit.json",wire(report))
    print(shape,seed,report["natural"]["counts"],report["mechanism"]["counts"],report["times"],flush=True)


def run(workers):
    plan=design()
    path=OUT/"design.json"
    if not path.exists():write(path,wire(plan))
    require(path.read_bytes()==wire(plan),"design changed")
    queue=[]
    for name,seed,_ in plan["ordered"]:
        f=OUT/name/str(seed)
        if (f/"status.json").exists():
            require(json.loads((f/"status.json").read_bytes())["status"]=="passed","prior isolation")
            continue
        require(not (f/"stdout.log").exists(),"open attempt")
        queue.append((name,seed))
    pending={}
    failure=None
    while queue or pending:
        for f,(p,log,t0) in list(pending.items()):
            rc=p.poll()
            elapsed=time.perf_counter()-t0
            reason=""
            if rc is None:
                try:
                    tree=[psutil.Process(p.pid),*psutil.Process(p.pid).children(recursive=True)]
                    rss=sum(x.memory_info().rss for x in tree)
                except psutil.Error:
                    continue
                if elapsed<plan["seconds_per_model"] and rss<plan["max_rss"]:continue
                reason="timeout or rss limit"
                for process in reversed(tree):
                    try:process.terminate()
                    except psutil.Error:pass
                rc=p.wait()
            del pending[f]
            log.close()
            ok=not rc and not reason and (f/"audit.json").is_file()
            if not ok:
                queue.clear()
                failure=f
            status=dict(status="passed" if ok else "isolated",reason=reason,exit=rc,wall_s=elapsed,
                        audit=digest(f/"audit.json") if ok else None)
            write(f/"status.json",wire(status))
            print(f.parent.name,f.name,status["status"],round(elapsed,2),flush=True)
        if queue and not failure and len(pending)<workers and psutil.virtual_memory().available>3*2**30:
            name,seed=queue.pop(0)
            f=OUT/name/str(seed)
            f.mkdir(exist_ok=True,parents=True)
            log=(f/"stdout.log").open("xb")
            flags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
            cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.scale.bench",
                 "--job",name,str(seed)]
            pending[f]=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=flags),log,time.perf_counter()
        time.sleep(.12)
    require(failure is None,f"isolated {failure}")
    require(wire(design())==path.read_bytes(),"scale changed during execution")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--job",nargs=2)
    a=p.parse_args()
    if a.job:job(a.job[0],int(a.job[1]))
    else:run(a.workers)
