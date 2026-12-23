"""Peak working sets in method-isolated processes, read-only on preexisting weights."""
import os
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
import gc
from contextlib import nullcontext
from time import perf_counter
from pathlib import Path
import sys
import subprocess
import argparse
import psutil
from hashlib import sha256
from ..trial.config import ROOT,read,put,digest,require
from ..scripts import paired
from ..pipeline import cold
from ..fast import engine as fast,packet
from ..exhaustive import engine as scan
from ..scale import engine as raw

OUT=ROOT/"analysis"/"resources"
JOBS=[("5-64","scan"),("5-64","fast"),*[
    ("4-64",name) for name in ("fast","scan","frontier","optimized","reference")]]


def task(shape,method,core):
    proc=psutil.Process()
    proc.cpu_affinity([core])
    directory=OUT/(shape+"-"+method)
    four=shape=="4-64"
    meta=read(ROOT/"results"/"paired_v1"/"design.json")
    require(meta==paired.design(),"wrong version")
    # Measure high-water marks for exactly ten seeds in each process.
    seeds=sorted(map(int,raw.manifest(shape)))[:10]
    before=proc.memory_info().peak_wset
    rows=[]
    ctx=fast.build(standalone=True,columns=True,gate=True) if method=="fast" else (
        scan.build() if method=="scan" else nullcontext())
    with ctx as lib:
        for seed in seeds:
            loader=lambda:(paired.source("official",seed)() if four else raw.weights(shape,seed))
            t=perf_counter()
            if method=="fast":
                receipt,ids,_=paired.measure_proof(lib,loader,directory/(str(seed)+".gz"))
                key=sha256(ids).hexdigest()
                del ids
            elif method=="scan":
                receipt,ids,_=paired.measure_scan(lib,loader)
                key=sha256(ids).hexdigest()
                del ids
            else:
                receipt=cold(loader,directory/(str(seed)+".gz"),method)
                key=receipt["raw_sha256"]
            after=proc.memory_info().peak_wset
            if method in ("fast","scan"):
                prev=read(paired.OUT/("official" if four else "five")/str(seed)/"audit.json")["pair"]["ids"]
            else:
                prev=read(ROOT/"results"/"historical_v2"/"official"/str(seed)/"audit.json")["methods"][method]["raw_sha256"]
            require(key==prev,"different answer")
            rows.append(dict(seed=seed,digest=key,through_peak=after,elapsed=perf_counter()-t))
            print(shape,method,seed,after,flush=True)
            del receipt
            gc.collect()
    report=dict(shape=shape,method=method,affinity=core,rows=rows,before=before,through=proc.memory_info().peak_wset,
                script=digest(Path(__file__)),assumptions="full method Python host working set peak; separate C++ compiler not included")
    put(directory/"closed.json",report)


def main():
    OUT.mkdir(exist_ok=True)
    active=[]
    for shape,name in JOBS:
        target=OUT/(shape+"-"+name)
        if (target/"closed.json").exists():continue
        require(not target.exists(),"open peak run")
        target.mkdir()
        cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.analysis.peaks","--run",
             shape,name,("22" if name=="scan" and shape=="5-64" else "23")]
        with (target/"stdout.log").open("xb") as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,
                 creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        if shape=="5-64" and name=="scan":
            active.append(proc)
        else:require(proc.wait()==0,"isolated method failure "+name)
    for p in active:require(p.wait()==0,"isolated scan failure")
    summary=[]
    for shape,name in JOBS:
        f=OUT/(shape+"-"+name)/"closed.json"
        rec=read(f)
        require(rec["script"]==digest(Path(__file__)) and len(rec["rows"])==10,"record mismatch")
        summary.append(dict(shape=shape,method=name,bytes=rec["through"],before=rec["before"],sha=digest(f)))
    if (OUT/"summary.json").exists():require(read(OUT/"summary.json")==summary,"changed report")
    else:put(OUT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",nargs=3)
    x=p.parse_args()
    if x.run:task(*x.run[:2],int(x.run[-1]))
    else:main()
