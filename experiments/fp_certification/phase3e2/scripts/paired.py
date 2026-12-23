"""Full cost for two independently rebuilt certificates vs one optimized direct scan."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
from time import perf_counter,process_time
import traceback
import gc
import json
import platform
import sys
import psutil
import numpy as np

from ..fast import engine as fast,packet
from ..exhaustive import engine as direct
from ..pipeline import wire,write,require
from ..verification.sparse_models import check_tail
from ..verification.census import history
from ..exhaustive.binding import verified_ids
from ..scale import engine
from .historical import paths
from .pilot import source
from .restore import ROOT,digest

OUT=ROOT/"results"/"paired_v1"
CORE=2
ALGORITHM=("fast/__init__.py","fast/engine.py","fast/box.py","fast/columns.py",
           "fast/standalone.py","fast/packet.py","fast/columns.cpp","fast/interval.cpp",
           "fast/propose.cpp","fast/ids.cpp","fast/gate.hpp","fast/local.hpp","verification/scale.cpp",
           "verification/sparse.cpp","verification/gate.hpp","verification/sparse_models.py",
           "numerics/terminal.py","exhaustive/engine.py","exhaustive/strict.cpp","exhaustive/binding.py",
           "exhaustive/results/agreement.json","scale/engine.py","scale/scale.cpp","native.cpp","accelerated.py",
           "scripts/paired.py","scripts/pilot.py","scripts/historical.py","scripts/restore.py",
           "verification/census.py","pipeline.py","configs/SPEED.md","../phase3d2/freeze.json",
           "../phase3e/release.json","../phase3c/arithmetic.py","../phase3c/checker.py","../phase3d/compare.cpp",
           "results/sparse_small_gate.json","results/sparse_small_standalone.json")


def utc():return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def bind_core():
    p=psutil.Process()
    p.cpu_affinity([CORE])
    require(p.cpu_affinity()==[CORE],"affinity")


def trial_order(k,seed,replicate=0,trial=41):
    rng=np.random.Generator(np.random.PCG64([20261222,trial,k,seed]))
    first=rng.permutation(["proof","scan"]).tolist()
    return first[::-1] if replicate%2 else first


def design():
    require(sys.flags.dont_write_bytecode and __debug__,"run python -B")
    small=[json.loads((ROOT/"results"/f"sparse_small_{mode}.json").read_bytes())
           for mode in ("gate","standalone")]
    require(small[0]["data"]==small[1]["data"] and small[0]["n"]==342,"unit changed")
    names=paths()+[("five",s) for s in sorted(map(int,engine.manifest("5-64")))[:10]]
    return dict(agenda=[[panel,seed,trial_order(5 if panel=="five" else 4,seed)] for panel,seed in names],
                programs={p:digest(ROOT/p) for p in ALGORITHM},cpu=CORE,variant=direct.VARIANT,
                processor=platform.processor(),python=platform.python_version(),numpy=np.__version__)


@contextmanager
def programs(folder=None):
    with fast.build(columns=True,gate=True,standalone=True) as lib:
        with direct.build() as f0:
            info=dict(proof=lib.meta,scan=f0.build_info,utc=utc())
            if folder is not None:write(folder/"build.json",wire(info))
            yield lib,f0,info


def measure_proof(lib,loader,path):
    start=perf_counter()
    tick=process_time()
    report,model,proof,ids=packet.cycle(lib,loader,path,extra=True,extract=packet.materialize)
    del model,proof
    cpu=process_time()-tick
    elapsed=perf_counter()-start
    return report,ids,dict(wall=elapsed,cpu=cpu)


def measure_scan(lib,loader):
    start=perf_counter()
    tick=process_time()
    w,source=loader()
    result=direct.scan(lib,w,strict_only=True)
    ids=result.pop("failed")
    require(result.pop("low") is None,"wrong scan")
    del w
    cpu=process_time()-tick
    elapsed=perf_counter()-start
    result["source"]=source
    return result,ids,dict(wall=elapsed,cpu=cpu)


def agree(r,ids,direct_result,truth):
    a=r["verified"]
    require(r["header"]["archive"]==direct_result["source"] and
            direct_result["domain"]==a["inputs"] and direct_result["strict"]==a["proved"] and
            direct_result["target_ties"]==a["ties"] and direct_result["strict_wrong"]==a["refuted"]
            and np.array_equal(truth,ids),"proof and F0 disagree")
    return sha256(ids).hexdigest()


def repeat(lib,f0,loader,folder,order,number,identity):
    results={}
    for key in order:
        gc.collect()
        if key=="proof":
            named=folder/f"repeat{number}.gz"
            proof,left,timing=measure_proof(lib,loader,named)
            require(identity==proof["identity"],"proof changed")
            results["proof"]=proof
        else:
            scan,right,timing=measure_scan(f0,loader)
            results["scan"]=scan
        results[key+"_timing"]=timing
    results["order"]=order
    results["ids"]=agree(proof,left,scan,right)
    return results


def first_proof(lib,loader,path):
    report,m,proof,ids=packet.cycle(lib,loader,path,extra=True,extract=packet.materialize)
    a=perf_counter()
    terms,_=check_tail(m,proof,expected=None,expand=False)
    report.update(integer_boxes=dict(terms),integer_s=perf_counter()-a,negative_digest=sha256(ids).hexdigest())
    return report,ids


def model_job(lib,f0,panel,seed,order,path):
    start=perf_counter()
    loader=(lambda:engine.weights("5-64",seed)) if panel=="five" else source(panel,seed)
    before,ids=first_proof(lib,loader,path/"initial.gz")
    write(path/"seal.json",wire(before))
    pair=repeat(lib,f0,loader,path,order,0,before["identity"])
    post=perf_counter()
    require(pair["ids"]==before["negative_digest"],"replayed nonpositive set changed")
    if panel=="five":prior=verified_ids(loader()[0],seed)
    else:prior=history(panel,seed)[0]
    require(np.array_equal(prior,ids),"not the same acceptance set")
    memory=psutil.Process().memory_info()
    return dict(cohort=panel,seed=seed,pair=pair,seal=digest(path/"seal.json"),
        archive_audit=perf_counter()-post,job_s=perf_counter()-start,verified_ids=len(ids),
        batch_peak_bytes=int(getattr(memory,"peak_wset",memory.rss)),utc=utc())


def run():
    bind_core()
    cfg=design()
    state=OUT/"design.json"
    if not state.exists():write(state,wire(cfg))
    require(wire(cfg)==state.read_bytes(),"version drift")
    name="session_"+utc().replace(":","").replace("+","_")
    place=OUT/name
    with programs(place) as (lib,f0,metadata):
        for panel,seed,order in cfg["agenda"]:
            folder=OUT/panel/str(seed)
            target=folder/"audit.json"
            if target.exists():continue
            require(not (folder/"attempt.json").exists(),"unfinished or failed first attempt")
            write(folder/"attempt.json",wire(dict(panel=panel,seed=seed,order=order,session=name,
                                                 build=digest(place/"build.json"),start=utc())))
            try:
                rec=model_job(lib,f0,panel,seed,order,folder)
            except Exception:
                write(folder/"isolated.json",wire(dict(reason=traceback.format_exc(),time=utc())))
                raise
            write(target,wire(rec))
            p=rec["pair"]
            print(panel,seed,p["proof"]["verified"]["proved"],round(p["proof_timing"]["wall"],4),
                  round(p["scan_timing"]["wall"],4),round(rec["job_s"],3),flush=True)
    require(wire(design())==state.read_bytes(),"source changed")


if __name__=="__main__":run()
