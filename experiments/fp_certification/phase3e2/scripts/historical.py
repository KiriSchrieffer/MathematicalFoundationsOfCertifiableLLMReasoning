"""Run reference, equivalent accelerated solver, and a distinct two-sided proof on all old models."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import json
import psutil
import subprocess
import sys
import time
from pathlib import Path

from .restore import ROOT,OLD,FP,verify,digest
from ..pipeline import write,wire
from ...phase3d2.lock import seeds
import numpy as np

OUT=ROOT/"results"/"historical_v2"
sources=["native.cpp","accelerated.py","pipeline.py","cover.py","__init__.py",
         "verification/cover.py","verification/census.py","scripts/historical.py","scripts/pilot.py",
         "scripts/restore.py","configs/HISTORICAL.md","diagnostics/prefix.py","diagnostics/__init__.py",
         "numerics/__init__.py","numerics/numeric.py","numerics/dual.py","numerics/prefix.py","numerics/signed.py",
         "numerics/verify.py","../phase3d2/freeze.json","../phase3e/release.json"]


def paths():
    cfg=seeds()
    return [(panel,s) for panel in ("official","prospective") for s in cfg[panel]]


def methods(seed):
    rng=np.random.Generator(np.random.PCG64([20261222,2,seed]))
    return rng.permutation(["reference","optimized","frontier"]).tolist()


def configuration():
    return dict(sources={p:digest(ROOT/p) for p in sources},budget=300,max_bytes=4*1024**3,
                order=[[panel,seed,methods(seed)] for panel,seed in paths()])


def main(limit):
    state=OUT/"design.json"
    config=configuration()
    if not state.exists():write(state,wire(config))
    verify(state.read_bytes()==wire(config),"changed design")
    queue=[]
    for panel,s in paths():
        p=OUT/panel/str(s)
        if (p/"resource.json").exists():
            continue
        verify(not (p/"stdout.log").exists(),"unfinished attempt in "+str(p))
        queue.append((panel,s))
    live={}
    done=0
    error=None
    while queue or live:
        for p,(proc,log,t) in list(live.items()):
            code=proc.poll()
            elapsed=time.perf_counter()-t
            reason=None
            if code is None:
                try:
                    tree=[psutil.Process(proc.pid),*psutil.Process(proc.pid).children(recursive=True)]
                    rss=sum(x.memory_info().rss for x in tree)
                except psutil.Error:
                    continue
                if elapsed<config["budget"] and rss<config["max_bytes"]:
                    continue
                reason="time" if elapsed>=300 else "memory"
                for x in reversed(tree):
                    try:x.terminate()
                    except psutil.Error:pass
                code=proc.wait()
            log.close()
            del live[p]
            ok=not code and (p/"audit.json").is_file() and elapsed<300
            result=dict(status="passed" if ok else "isolated",exit=code,wall_s=elapsed,reason=reason)
            if ok:
                result["digest"]=digest(p/"audit.json")
                done+=1
            else:
                error=p
                queue.clear()  # do not expand an unexamined discrepancy
            write(p/"resource.json",wire(result))
            print(p.parent.name,p.name,done,result["status"],round(elapsed,2),flush=True)
        if queue and not error and len(live)<limit and psutil.virtual_memory().available>=3*1024**3:
            panel,s=queue.pop(0)
            path=OUT/panel/str(s)
            path.mkdir(exist_ok=True,parents=True)
            log=(path/"stdout.log").open("xb")
            flags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
            cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.scripts.pilot",
                 str(s),"--panel",panel,"--methods",*methods(s),"--out",str(OUT)]
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
            live[path]=(proc,log,time.perf_counter())
        time.sleep(.20)
    verify(error is None,str(error))
    verify(state.read_bytes()==wire(configuration()),"changed code during batch")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12)
    main(parser.parse_args().workers)
