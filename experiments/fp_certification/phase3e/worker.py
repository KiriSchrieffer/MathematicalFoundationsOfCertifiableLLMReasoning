"""Run one frozen paired experiment. The sealed tree is materialized before F0."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"

import argparse
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import gc
import gzip
import json
import sys
import traceback
from time import perf_counter, process_time, sleep, time
import numpy as np
import psutil

from ..phase3d2 import lock, fresh, experiment, rebuild
from ..phase3c.arithmetic import exp_neg
from ..phase3c.checker import load_official, require, OLD
from ..phase3d2.experiment import wire

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
EXPECTED="07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb"
POLICIES=("middle","signal")
DOMAIN=64**4


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def save(path,content):
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_name(path.name+".part")
    with tmp.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def log(path,obj):
    save(path,(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())


def frozen():
    require(lock.digest(lock.LOCK)==EXPECTED,"wrong freeze")
    rec=read(lock.LOCK)
    require(rec["sources"]==lock.inventory() and rec["config"]==lock.config(),"v1 source mismatch")
    return rec["config"]["cohorts"]


def load(cohort,seed,out):
    if cohort=="official":
        path=OLD/"models"/f"4-64-{seed}.npz"
        w=load_official(seed)
    else:
        path=out/"model.npz"
        training=read(out/"training.json")
        require(training["status"]=="success" and training["sha256"]==lock.digest(path),"training provenance")
        w=fresh.external(path)
    return w,lock.digest(path)


def state(cohort,seed,out,produce):
    tic=perf_counter()
    exp_neg.cache_clear()
    w,original=load(cohort,seed,out)
    normalized=sha256(wire(w)).hexdigest()
    roots,c,common=rebuild.fresh(w)
    args=fresh.bundle(roots,c,w)
    del c
    common_s=perf_counter()-tic
    prior=common["certified"]
    body=dict(version=EXPECTED,seed=seed,cohort=cohort,weights=original,
              normalized=normalized,prior=prior,roots=roots,
              mask=common["mask_sha256"],table=common["initial_sha256"])
    def transfer(name,data):
        tick=perf_counter()
        raw=wire(data)
        dest=out/(name+".json.gz")
        if produce:
            save(dest,gzip.compress(raw,compresslevel=3,mtime=0))
        require(gzip.decompress(dest.read_bytes())==raw,"evidence replay mismatch "+name)
        return dict(sha256=sha256(raw).hexdigest(),bytes=dest.stat().st_size,io_s=perf_counter()-tick)
    core=transfer("root",body)
    start_time=perf_counter()-tic
    detail={}
    for policy in POLICIES if produce else reversed(POLICIES):
        start=perf_counter()
        rows,times=experiment.evaluate(*args,policy)
        levels=fresh.count(rows["records"],prior)
        rows.update(seed=seed,policy=policy,model_sha256=normalized)
        item=transfer(policy,rows)
        item.update(levels=levels,timing=times,own_s=perf_counter()-start)
        detail[policy]=item
        del rows
    return (dict(archive=original,weights=normalized,prior=prior,common=common,root=core,policies=detail,
                 common_s=common_s,shared_s=start_time,wall_s=perf_counter()-tic),args)


def generate(cohort,seed,out):
    clock=perf_counter()
    cpu=process_time()
    log(out/"started.json",dict(seed=seed,cohort=cohort,utc=stamp(),clock=clock,pid=os.getpid(),
                                version=EXPECTED,worker=lock.digest(Path(__file__))))
    first,args=state(cohort,seed,out,True)
    del args
    gc.collect()
    second,args=state(cohort,seed,out,False)
    require(first["weights"]==second["weights"] and first["archive"]==second["archive"],"weight change")
    require(first["root"]["sha256"]==second["root"]["sha256"],"root seal")
    for p in POLICIES:
        for k in ("sha256","levels"):
            require(first["policies"][p][k]==second["policies"][p][k],"changed tree")
    evidence=dict(seed=seed,cohort=cohort,version=EXPECTED,production=first,replay=second,
                  peak_bytes=experiment.peak(),utc=stamp())
    log(out/"seal.json",evidence)
    require(read(out/"seal.json")==evidence,"seal verification")
    elapsed=perf_counter()-clock
    stats=dict(process_s=process_time()-cpu,wall_s=elapsed,peak_bytes=experiment.peak(),
               sha256=lock.digest(out/"seal.json"),utc=stamp())
    require(elapsed<=300 and stats["peak_bytes"]<=4*1024**3,"budget exceeded")
    log(out/"sealed.json",stats)
    print("sealed",seed,round(elapsed,2),flush=True)
    return args


def warm(seed,out,args):
    seal=read(out/"seal.json")
    tests={p:[] for p in POLICIES}
    rng=np.random.Generator(np.random.PCG64([20261222,seed]))
    orders=[]
    for repeat in range(6):
        order=rng.permutation(POLICIES).tolist()
        orders.append(order)
        for policy in order:
            t=perf_counter()
            decision,per_depth=experiment.evaluate(*args,policy)
            wall=perf_counter()-t
            decision.update(seed=seed,policy=policy,model_sha256=seal["production"]["weights"])
            require(sha256(wire(decision)).hexdigest()==seal["production"]["policies"][policy]["sha256"],
                    "hot outputs changed")
            tests[policy].append(dict(wall_s=wall,half_s=sum(x["half_s"] for x in per_depth)))
            del decision
    log(out/"warm.json",dict(seed=seed,orders=orders,tests=tests,utc=stamp()))
    print("hot",seed,flush=True)


def audit(cohort,seed,out):
    # The probe and assessment code is loaded only after certificate generation.
    while not (ROOT/"audit-ready.json").exists():
        sleep(2)
    for name,h in read(ROOT/"audit-ready.json").items():
        require(lock.digest(HERE/name)==h,"changed audit driver "+name)
    from . import truth, assess
    w,archive=load(cohort,seed,out)
    seal=read(out/"seal.json")["production"]
    require(archive==seal["archive"],"wrong truth model")
    census=truth.scan(w,out)
    log(out/"truth.json",census)
    def fetch(name,expected):
        raw=gzip.decompress((out/f"{name}.json.gz").read_bytes())
        require(sha256(raw).hexdigest()==expected,"evidence changed")
        return json.loads(raw)
    roots=fetch("root",seal["root"]["sha256"])["roots"]
    decisions={p:fetch(p,seal["policies"][p]["sha256"]) for p in POLICIES}
    t=perf_counter()
    result=assess.assess(w,roots,decisions,np.load(out/"fail.npy",allow_pickle=False),
                         np.load(out/"low.npy",allow_pickle=False))
    require(result["strict"]==census["strict"] and result["low"]==census["low"] and
            result["false_accepted"]==0 and result["prior"]==seal["prior"],"audit discrepancy")
    for p in POLICIES:
        for row,expected in zip(result["policies"][p]["levels"],seal["policies"][p]["levels"],strict=True):
            require([row["base_total"],row["half_total"]]==expected[-2:],"frontier mismatch")
    result.update(seed=seed,cohort=cohort,assessment_s=perf_counter()-t,utc=stamp())
    log(out/"assessment.json",result)
    frozen()
    if experiment.peak()>4*1024**3:
        raise MemoryError("audit memory limit")
    files=["seal.json","sealed.json","warm.json","truth.json","assessment.json","low.npy","fail.npy",
           "root.json.gz","middle.json.gz","signal.json.gz"]
    log(out/"complete.json",dict(utc=stamp(),seed=seed,cohort=cohort,peak_bytes=experiment.peak(),
                                files={name:lock.digest(out/name) for name in files}))
    print("completed",seed,flush=True)


def main(cohort,seed):
    out=ROOT/cohort/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    stage="lock"
    try:
        require(seed in frozen()[cohort],"seed outside plan")
        stage="certification"
        bundle=generate(cohort,seed,out)
        stage="warm"
        warm(seed,out,bundle)
        del bundle
        gc.collect()
        stage="audit"
        audit(cohort,seed,out)
    except Exception as exc:
        traceback.print_exc()
        log(out/"quarantine.json",dict(utc=stamp(),stage=stage,seed=seed,cohort=cohort,
            kind=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort",choices=("official","prospective"))
    parser.add_argument("seed",type=int)
    a=parser.parse_args()
    main(a.cohort,a.seed)
