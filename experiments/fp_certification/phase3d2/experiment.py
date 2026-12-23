"""Paired group study on the blind residual forest; F0 enters only in post-audit."""
import argparse
from hashlib import sha256
from math import prod
from pathlib import Path
import gzip
import json
from time import perf_counter
import platform

import numpy as np
import psutil

from ..phase3c.arithmetic import exp_neg
from ..phase3c.checker import load_official, require
from . import cells
from .half import Bound

ROOT=Path(__file__).resolve().parent
SEEDS=(123,17194,1951)
POLICIES=("middle","signal")
FILES=("experiment.py","cells.py","half.py","forest.py","audit.py","../phase3c/checker.py",
       "../phase3c/arithmetic.py","../phase3d/coeff.py","../phase3d/layout.py",
       "../phase3d/domains.py","../phase3c/propose.py")


def digest(files=FILES):
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in files}


def wire(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def evaluate(start, edge, no_loss, bound, policy):
    batch=start
    records=[]
    proofs=[]
    costs=[]
    for depth in range(cells.DEPTH+1):
        clock=perf_counter()
        base=cells.bounds(batch,edge)
        gate=cells.bounds(batch,no_loss)
        following=[]
        deep_time=0.
        visits=cases=directions=mass=0
        for cell,row,relax in zip(batch,base,gate,strict=True):
            number,axes,ids,target=cell
            size=prod(map(len,axes))
            mass+=size
            low=int(row.min())
            accepted=int(low>=cells.THRESHOLD)
            passed=accepted
            weakest=int(relax.min())
            if not accepted and weakest>=cells.GATE:
                tick=perf_counter()
                # Retain all positive F4 directions. Check only the unresolved directions.
                rivals=np.flatnonzero(row<cells.THRESHOLD).tolist()
                evidence=bound.prove(axes,rivals)
                passed=int(all(r["weighted"]>0 for r in evidence))
                deep_time+=perf_counter()-tick
                cases+=1
                directions+=len(rivals)
                visits+=size
                proofs.append([len(records),evidence])
            # Both arms share the same partition, independent of the half-ULP outcome.
            if not accepted and size>1 and depth<cells.DEPTH:
                following.extend(cells.bisect(cell,row,edge,policy))
            records.append([number,depth,axes,accepted,passed,size,low,weakest])
        costs.append(dict(depth=depth,cells=len(batch),population=mass,half_calls=cases,
                          half_population=visits,half_rivals=directions,
                          elapsed=perf_counter()-clock,half_s=deep_time))
        batch=following
    return dict(records=records,proofs=proofs),costs


def workspace(seed):
    exp_neg.cache_clear()
    w=load_official(seed)
    initial,edge,signal,stats=cells.prepare(seed,w)
    tick=perf_counter()
    bound=Bound(w)
    stats["bound_s"]=perf_counter()-tick
    return (initial,edge,signal,bound),stats


def peak():
    info=psutil.Process().memory_info()
    return int(getattr(info,"peak_wset",info.rss))


def save(path,raw):
    with path.open("xb") as f:
        f.write(raw)


def run(seed,out):
    from .audit import audit
    out.mkdir(exist_ok=True,parents=True)
    if any((out/f"{p}-{seed}.json.gz").exists() for p in POLICIES):
        raise FileExistsError("choose a fresh output directory")
    sources=digest()
    report=dict(seed=seed,python=platform.python_version(),numpy=np.__version__,sources=sources,
                model_sha256=sha256(wire(load_official(seed))).hexdigest(),policies={})
    time0=perf_counter()
    bundle,report["prepare"]=workspace(seed)
    for policy in POLICIES:
        tick=perf_counter()
        data,times=evaluate(*bundle,policy)
        data.update(seed=seed,policy=policy,model_sha256=report["model_sha256"])
        raw=wire(data)
        archive=gzip.compress(raw,compresslevel=5,mtime=0)
        save(out/f"{policy}-{seed}.json.gz",archive)
        rec=dict(timings=times,elapsed_with_write=perf_counter()-tick,raw_digest=sha256(raw).hexdigest(),
                 gzip_bytes=len(archive),rows=len(data["records"]))
        report["policies"][policy]=rec
        del raw,data,archive
    del bundle
    report["produce_s"]=perf_counter()-time0
    # Cold reconstruction with a fresh table and the order reversed.
    tick=perf_counter()
    bundle,report["second_prepare"]=workspace(seed)
    for policy in reversed(POLICIES):
        stamp=perf_counter()
        data,times=evaluate(*bundle,policy)
        data.update(seed=seed,policy=policy,model_sha256=report["model_sha256"])
        raw=gzip.decompress((out/f"{policy}-{seed}.json.gz").read_bytes())
        require(wire(data)==raw,"ledger replay mismatch")
        rec=report["policies"][policy]
        rec.update(second_timings=times,elapsed_with_read=perf_counter()-stamp)
        del raw,data
    del bundle
    report["replay_s"]=perf_counter()-tick
    for policy in POLICIES:
        # Truth is consulted only after both complete searches and byte-for-byte replay.
        data=json.loads(gzip.decompress((out/f"{policy}-{seed}.json.gz").read_bytes()))
        summary=audit(seed,[row[:6] for row in data["records"]])
        report["policies"][policy]["audit"]=summary
        print(seed,policy,[(r["depth"],r["base_total"],r["gain"],r["gain_multi"],r["gain_single"])
                           for r in summary["levels"]],flush=True)
        del data
    report["peak_bytes"]=peak()
    require(report["produce_s"]+report["replay_s"]<=300 and report["peak_bytes"]<=4*1024**3,"budget")
    require(sources==digest(),"source changed")
    save(out/f"pilot-{seed}.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    run(args.seed,args.out)
