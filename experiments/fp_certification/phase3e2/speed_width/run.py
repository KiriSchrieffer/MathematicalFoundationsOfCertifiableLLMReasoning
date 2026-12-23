"""Single-core paired measurements. The sealed packet precedes both timed runs."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from datetime import datetime,timezone
from hashlib import sha256
import gc
import json
from pathlib import Path
from time import perf_counter,process_time
import platform
import subprocess
import sys
import traceback

import numpy as np
import psutil

from ..exhaustive import engine as fixed
from ..exhaustive.calibration import write
from ..fast import engine,packet
from ..pipeline import require
from ..verification.sparse_models import check_tail
from . import model,oracle

HERE=model.HERE
OUT=HERE/"results"/"v2"
CPU=6


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def memory():
    mem=psutil.Process().memory_info()
    return int(getattr(mem,"peak_wset",mem.rss))


def design():
    code=["PROTOCOL.md","__init__.py","model.py","run.py","oracle.py","width.cpp",
        "../exhaustive/strict.cpp","../exhaustive/engine.py","../exhaustive/calibration.py",
        "../verification/sparse_models.py","../verification/sparse.cpp","../verification/scale.cpp",
        "../verification/gate.hpp","../pipeline.py","../numerics/terminal.py",
        "../scale/engine.py","../scale/scale.cpp","../accelerated.py","../native.cpp",
        "../../phase3d/compare.cpp","../../phase3c/arithmetic.py","../../phase3c/checker.py"]
    code+=["../fast/"+x.name for x in sorted((HERE.parent/"fast").iterdir())
           if x.suffix in (".cpp",".py",".hpp")]
    return dict(version=2,cpu=CPU,jobs=model.tasklist(),scale=model.DESIGN,
        rule=packet.RULE+"-column",graph=packet.GRAPH,sources={f:digest(HERE/f) for f in code},
        sample=[20261222,941],sample_count=64,memory=4*2**30)


def bits_equal(a,b):
    return a.shape==b.shape and np.array_equal(a.view("<u4"),b.view("<u4"))


def compare_front(lib,ref,task):
    w,_=model.loader(task)
    original,_=model.sc.weights("4-64",task["seed"])
    v,d=task["v"],task["d"]
    def actual(data):
        (r,s,x),weights=oracle.front(ref,data)
        k,n,m=4,len(r),r.shape[1]
        rr,ss,xx=[np.empty_like(z) for z in (r,s,x)]
        require(lib.front_eval(k,n,m,*(weights[u] for u in "EPQKV"),rr,ss,xx)==0,"candidate front")
        require(all(bits_equal(a,b) for a,b in ((r,rr),(s,ss),(x,xx))),"two native front ends differ")
        return r,s,x
    a,b,c=actual(original)
    r,s,x=actual(w)
    require(bits_equal(r[:,:32],a[:v]) and bits_equal(s,b[:v,:,:v])
            and bits_equal(x[:,:,:32],c[:,:v,:]),"transformation changed the front")
    require(not r[:,32:].view("u4").any() and not x[:,:,32:].view("u4").any(),"padding not zero")
    for key,arr in w.items():
        for i,line in enumerate(arr):
            for j,z in enumerate(line):
                source=original[key][i][j] if i<len(original[key]) and j<len(original[key][i]) else 0
                require(z==source*(2 if d==128 and key=="Q" else 1),"weight mapping")
    return dict(residual=r.size,scores=s.size,values=x.size,
        positive_zero_checks=int(r[:,32:].size+x[:,:,32:].size),r_sha=sha256(r).hexdigest(),
        s_sha=sha256(s).hexdigest(),v_sha=sha256(x).hexdigest())


def run_one(task,lib,ref,root):
    loader=lambda:model.loader(task)
    cpu=process_time()
    initial,terms,proof,first=packet.cycle(lib,loader,root/"sealed.gz",extra=True,extract=packet.materialize)
    first_cpu=process_time()-cpu
    first_peak=memory()
    checkpoint=dict(task=task,packet=initial,ids=sha256(first).hexdigest(),compile=lib.meta,
                    completed=now(),cpu_s=first_cpu,peak_bytes=first_peak)
    write(root/"seal.json",checkpoint)
    del terms,proof
    gc.collect()
    def proof_run():
        t=process_time()
        result=packet.cycle(lib,loader,root/"timed.gz",extra=True,extract=packet.materialize)
        return result,process_time()-t
    if task["oracle_first"]:
        baseline,expected=oracle.scan(ref,loader)
        (report,tables,records,ids),proof_cpu=proof_run()
    else:
        (report,tables,records,ids),proof_cpu=proof_run()
        baseline,expected=oracle.scan(ref,loader)
    measured_peak=memory()
    decisions=report["verified"]
    require(report["header"]==initial["header"] and report["header"]["archive"]==baseline["source"] and
            initial["identity"]==report["identity"] and np.array_equal(first,ids)
            and report["bytes"]==initial["bytes"],"evidence changed")
    require(np.array_equal(expected,ids) and baseline["strict"]==decisions["proved"] and
            baseline["target_ties"]==decisions["ties"] and baseline["strict_wrong"]==decisions["refuted"]
            and decisions["inputs"]==task["v"]**4,"different classification")
    require(sha256(ids).hexdigest()==baseline["raw_ids"],"digest mismatch")
    # All ID output, proofs and timing are now fixed. Independent diagnostics
    # below are never passed to the timed routines.
    with (root/"failed.npy").open("xb") as stream:
        np.save(stream,ids,allow_pickle=False)
    sealed=dict(task=task,measured=report,peak_bytes=measured_peak,proof_cpu=proof_cpu,oracle=baseline,
                ids_file=digest(root/"failed.npy"),sealed=digest(root/"seal.json"),completed=now())
    write(root/"measured.json",sealed)
    t=perf_counter()
    counts,_=check_tail(tables,records,expected=ids,expand=True)
    check_front=compare_front(lib,ref,task)
    extra=perf_counter()-t
    return dict(label=task["label"],seal=sealed["sealed"],measure=digest(root/"measured.json"),
                certificate=digest(root/"timed.gz"),primary=digest(root/"sealed.gz"),
                first_peak=first_peak,measured_peak=measured_peak,entire_peak=memory(),
                proof_s=report["seconds"]["total"],direct_s=baseline["total_s"],
                front=check_front,independent_terminal=dict(counts),audit_s=extra,
                started_before_labels=True,ids_equal=True)


def worker(index,path):
    proc=psutil.Process()
    proc.cpu_affinity([CPU])
    require(proc.cpu_affinity()==[CPU],"wrong core")
    planned=json.loads((OUT/"plan.json").read_bytes())
    require(planned==design(),"source drift")
    job=planned["jobs"][index]
    directory=OUT/job["label"]
    try:
        info=json.loads((OUT/"oracle_build.json").read_bytes())
        ref=oracle.attach(path,info)
        try:
            with engine.build(columns=True,gate=True,standalone=True) as lib:
                result=run_one(job,lib,ref,directory)
                require(result["entire_peak"]<planned["memory"],"worker memory")
                write(directory/"checked.json",result)
        finally:
            fixed.close(ref)
    except Exception:
        write(directory/"failure.json",dict(task=job,when=now(),error=traceback.format_exc()))
        raise


def execute():
    p=psutil.Process()
    p.cpu_affinity([CPU])
    require(p.cpu_affinity()==[CPU] and CPU!=2,"timing affinity")
    init=perf_counter()
    planned=design()
    OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/"plan.json",planned)
    write(OUT/"machine.json",dict(cpu=CPU,name=os.environ.get("PROCESSOR_IDENTIFIER"),
          platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
          start=now(),available=psutil.virtual_memory().available))
    with oracle.build() as ref:
        write(OUT/"oracle_build.json",ref.build_info)
        items=[]
        for i,job in enumerate(planned["jobs"]):
            require(psutil.virtual_memory().available>2*2**30,"workstation memory pressure")
            folder=OUT/job["label"]
            folder.mkdir()
            t=perf_counter()
            args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.speed_width.run",
                  "--worker",str(i),ref._name]
            with (folder/"stdout.log").open("xb") as log:
                subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
            row=json.loads((folder/"checked.json").read_bytes())
            require(row["label"]==job["label"] and row["ids_equal"],"job attribution")
            items.append(dict(task=job["label"],sha256=digest(folder/"checked.json"),job_s=perf_counter()-t))
            print(i+1,job["label"],round(row["proof_s"],4),round(row["direct_s"],4),row["entire_peak"],flush=True)
    require(design()==planned,"version changed")
    write(OUT/"complete.json",dict(plan=digest(OUT/"plan.json"),machine=digest(OUT/"machine.json"),
          baseline=digest(OUT/"oracle_build.json"),jobs=items,seconds=perf_counter()-init,end=now()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",nargs=2)
    opts=ap.parse_args()
    if opts.worker:
        worker(int(opts.worker[0]),opts.worker[1])
    else:
        execute()
