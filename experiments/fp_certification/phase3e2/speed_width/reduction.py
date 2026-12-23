"""Post-hoc same-graph check: both methods pay to eliminate verified zero coordinates."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

from hashlib import sha256
from math import isqrt
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import gc
import json
import numpy as np
import psutil

from ...phase3c.checker import validate,require
from ..pipeline import signature
from ..fast import packet,engine
from ..exhaustive import engine as fixed
from ..exhaustive.calibration import write
from . import audit,model,run,oracle


HERE=Path(__file__).resolve().parent
PARENT="64460d15452ea77d38f8058186a1366f72816a7f4df71a8ee6983d70e606ab47"
OUT=HERE/"results"/"reduction_v1"


def proposal(w):
    """Infer the smallest admissible leading block using only the new weights."""
    k,v,d=validate(w)
    require(k==4 and v==64,"post-hoc scope")
    live=2
    for name,mat in w.items():
        for i,row in enumerate(mat):
            for j,x in enumerate(row):
                if x:
                    if name not in ("E","P"):
                        live=max(live,i+1)
                    if name!="U":
                        live=max(live,j+1)
    thin=d
    while thin%4==0 and thin//4>=live:
        thin//=4
    scale=isqrt(d//thin)
    require(scale>1 and thin*scale*scale==d and scale&(scale-1)==0,"not a reducible width")
    reduced={}
    for key,mat in w.items():
        height=len(mat) if key in ("E","P") else thin
        width=v if key=="U" else thin
        core=[row[:width] for row in mat[:height]]
        if key=="Q":
            require(all(x%scale==0 for row in core for x in row),"query inverse not integral")
            core=[[x//scale for x in row] for row in core]
        reduced[key]=core
    require(validate(reduced)==(k,v,thin),"query inverse not a finite representable binary32")
    return reduced,thin,scale


def fast_front(lib,w):
    k,v,d=len(w["P"]),len(w["E"]),len(w["O"])
    arr=[fixed.as_float(w[n]) for n in "EPQKV"]
    r=np.empty((v,d),np.float32)
    s=np.empty((v,k,v),np.float32)
    x=np.empty((k,v,d),np.float32)
    require(lib.front_eval(k,v,d,*arr,r,s,x)==0,"front check failed")
    return r,s,x


def verify(lib,w,source,kind):
    """No narrow source artifact is visible here. Compare all front-end bit patterns."""
    narrow,n,scale=proposal(w)
    retrieve=(lambda z:fast_front(lib,z)) if kind=="proof" else (lambda z:oracle.front(lib,z)[0])
    r,s,x=retrieve(w)
    a,b,c=retrieve(narrow)
    require(run.bits_equal(r[:,:n],a) and run.bits_equal(s,b) and run.bits_equal(x[:,:,:n],c),
            "non-equivalent leading block")
    require(not r[:,n:].view(np.uint32).any() and not x[:,:,n:].view(np.uint32).any(),
            "nonzero discarded state")
    link=dict(rule="drop-structural-zero-suffix-after-bit-exact-front-v1",
              wide_source=source,wide_weights=signature(w),effective_width=n,query_factor=scale,
              front=[sha256(z).hexdigest() for z in (r,s,x)])
    return narrow,signature(link),link


def measure(task,lib,ref,folder,narrower_first):
    # The generator and verifier call this loader independently. The two
    # routes have different ordered front ends. No cached narrow model.
    seed=task["seed"]
    folder.mkdir()
    trace=[]
    def load(kind):
        t=perf_counter()
        w,src=model.loader(task)
        a=perf_counter()
        core,key,link=verify(lib if kind=="proof" else ref,w,src,kind)
        b=perf_counter()
        trace.append(dict(kind=kind,load=a-t,equivalence=b-a,link=link))
        return core,key
    def prove(path):
        capture={}
        def submit(model,records,checked):
            result=packet.materialize(model,records,checked)
            capture["ids"]=result
            return result
        result=packet.cycle(lib,lambda:load("proof"),path,extract=submit)
        return result,capture["ids"]
    def scan():
        t=perf_counter()
        w,key=load("scan")
        out=fixed.scan(ref,w,strict_only=True)
        ids=out.pop("failed")
        out.pop("low")
        out.update(total=perf_counter()-t,link=key,ids=sha256(ids).hexdigest())
        return out,ids
    warm,prior=prove(folder/"sealed.gz")
    write(folder/"seal.json",dict(report=warm,ids=sha256(prior).hexdigest(),mapping=trace.copy()))
    del prior
    gc.collect()
    if narrower_first:
        real,ids=scan()
        result,cert=prove(folder/"timed.gz")
    else:
        result,cert=prove(folder/"timed.gz")
        real,ids=scan()
    require(len(trace)==5 and all(x["link"]==trace[0]["link"] for x in trace),"mapping disagreement")
    require(warm["identity"]==result["identity"] and result["header"]["archive"]==real["link"]
            and np.array_equal(cert,ids) and result["verified"]["proved"]==real["strict"]
            and result["verified"]["ties"]==real["target_ties"],"reduced result mismatch")
    output=dict(seed=seed,oracle_first=narrower_first,mapping=trace[0]["link"],trace=trace,
                measured=result,oracle=real,proof_s=result["seconds"]["total"],oracle_s=real["total"],
                raw=sha256(ids).hexdigest(),count=len(ids),ratio=result["seconds"]["total"]/real["total"])
    write(folder/"measured.json",output)
    # Only now open prior outcomes. Verify both the reconstructed narrow
    # model and the wide function's true ID set against the previous sweep.
    old=json.loads(audit.bound(run.OUT/"complete.json",PARENT))
    measured={}
    for d in (32,128):
        prev=next(j for j in old["jobs"] if j["task"]==f"{seed}-64-{d}")
        _,paired,_,historical=audit.post_inputs(prev)
        measured[d]=paired["measured"]
        require(np.array_equal(ids,historical),"prior interface mismatch")
    require(measured[32]["header"]["weights"]==result["header"]["weights"] and
            measured[128]["header"]["weights"]==output["mapping"]["wide_weights"],"wrong source")
    for k in ("active_total","band","slices","all_rival_inputs","box_calls","box_splits","reverse",
              "proved","refuted","ties"):
        require(measured[32]["produced"].get(k,0)==result["produced"].get(k,0),"geometry changed")
    info=dict(seed=seed,seal=run.digest(folder/"seal.json"),measure=run.digest(folder/"measured.json"),
              packet=run.digest(folder/"timed.gz"),proof_s=output["proof_s"],oracle_s=real["total"],
              ratio=output["ratio"],equivalent_width=result["header"]["d"],
              proof_reduction=sum(x["equivalence"] for x in trace[2:] if x["kind"]=="proof"),
              oracle_reduction=sum(x["equivalence"] for x in trace[2:] if x["kind"]=="scan"),
              exact_set=True)
    print(seed,info["proof_s"],info["oracle_s"],info["ratio"],flush=True)
    return info


def execute():
    psutil.Process().cpu_affinity([6])
    require(psutil.Process().cpu_affinity()==[6],"pin")
    old=json.loads(audit.bound(run.OUT/"complete.json",PARENT))
    manifest=json.loads(audit.bound(run.OUT/"plan.json",old["plan"]))
    require(manifest==run.design(),"parent drift")
    tasks=[r for r in manifest["jobs"] if r["d"]==128]
    require(len(tasks)==10,"scope")
    OUT.mkdir()
    write(OUT/"plan.json",dict(scope="post-hoc structural reduction control only",jobs=tasks,
          first="F0 first for even zero-based model positions after certification seal",
          cpu=6,program=run.digest(__file__),parent=PARENT))
    with engine.build(columns=True,gate=True,standalone=True) as lib,oracle.build() as ref:
        write(OUT/"build.json",dict(fast=lib.meta,oracle=ref.build_info))
        results=[measure(task,lib,ref,OUT/str(task["seed"]),i%2==0) for i,task in enumerate(tasks)]
    write(OUT/"complete.json",dict(plan=run.digest(OUT/"plan.json"),build=run.digest(OUT/"build.json"),
        results=results,wins=sum(x["ratio"]<1 for x in results),medians={k:median(x[k] for x in results)
                 for k in ("proof_s","oracle_s","ratio","proof_reduction","oracle_reduction")}))


if __name__=="__main__":
    execute()
