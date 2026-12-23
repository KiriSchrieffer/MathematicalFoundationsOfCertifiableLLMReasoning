"""Model-bound archives for the finite readout variation test."""
import os
for name in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
from collections import Counter
from itertools import product
from time import perf_counter
from io import BytesIO
from hashlib import sha256
import gzip,json
import subprocess,sys
import psutil
import traceback
import argparse
import numpy as np
from ..trial.config import (ROOT,read,put,write,wire,signature,require,digest,now,decode_weight,
                            seed_streams,LOCK as MAIN,lock as legacy_lock)
from ..trial import training
from ..rounding.study import LOCK as NUMERICAL
from ..information.supplement import LOCK as ACCESS
from ..scripts import paired
from ..scripts.rollup import csv_bytes
from ..scale import engine as sc
from ..fast import engine as core
from ..exhaustive import engine as direct
from ..exhaustive.summary import load_failed
from . import cover,check as verifier

HERE=Path(__file__).resolve().parent
LOCK=HERE/"frozen.json"
RADII=(0,1,8)
FILES=("__init__.py","check.py","cover.py","rows.py","THEORY.md","tests.py","tests.json","study.py",
       "PROTOCOL.md","report.py")
SEEDS5=sorted(map(int,sc.manifest("5-64")))[:10]


def enrollment():
    used=set(legacy_lock.seeds()["prospective"])|{124,125}
    for name in sc.SHAPES:used.update(map(int,sc.manifest(name)))
    for data in (read(MAIN)["protocol"]["enrollment"],read(ACCESS)["protocol"]["queue"],
                 read(NUMERICAL)["program"]["allocation"]):
        used.update(x["seed"] for x in data["ordered"])
    streams=set(y for seed in used for y in seed_streams(seed).values())
    entries=[]
    unassigned=[]
    for start,shape in ((73000,"4-64"),(74000,"5-64")):
        j=start
        for i in range(16):
            while True:
                j+=1
                derived=seed_streams(j)
                if j not in used and len(set(derived.values()))==4 and not streams.intersection(derived.values()):
                    break
                unassigned.append(j)
            streams.update(derived.values())
            used.add(j)
            entries.append(dict(shape=shape,seed=j,derived=derived))
    return dict(seeds=entries,skipped=unassigned)


def protocol():
    require(digest(MAIN)=="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47",
            "different training lock")
    seeds=read(MAIN)["protocol"]
    require(all(digest(ROOT/name)==sha for name,sha in seeds["sources"].items()),"primary sources")
    return dict(primary=digest(MAIN),numerical=digest(NUMERICAL),access=digest(ACCESS),
           files={n:digest(HERE/n) for n in FILES},radii=list(RADII),extra=enrollment(),
           history=[dict(panel=q,seed=t,shape="4-64") for q,t in paired.paths()]+[
                    dict(panel="five",seed=t,shape="5-64") for t in SEEDS5])


def verify():
    raw=read(LOCK)
    require(raw["protocol"]==protocol(),"study changed")
    return raw["protocol"]


def make():
    require(not LOCK.is_file() and not (HERE/"extra").exists(),"prior enrollment")
    put(LOCK,dict(utc=now(),protocol=protocol()))
    print("lock",digest(LOCK),verify()["extra"]["skipped"])


def train(tr,e,path):
    a,b=training.draw(tr,e)
    z=BytesIO()
    np.savez_compressed(z,train=a.astype(np.uint8),test=b.astype(np.uint8))
    write(path/"inputs.npz",z.getvalue())
    info,weights,log=tr.train_one(e["seed"])
    w=decode_weight(weights,e["shape"])
    write(path/"model.npz",weights)
    write(path/"train.csv",log)
    put(path/"training.json",dict(record=info,setting=training.specification(tr),entry=e,
        archive=sha256(weights).hexdigest(),signature=signature(w),inputs=digest(path/"inputs.npz"),
        table=digest(path/"train.csv"),end=now()))


def audit_model(tr,e,path):
    meta=read(path/"training.json")
    require(meta["setting"]==training.specification(tr) and meta["entry"]==e and
        meta["inputs"]==digest(path/"inputs.npz") and meta["table"]==digest(path/"train.csv"),"record identity")
    require(all(meta["record"][name+"_seed"]==v for name,v in e["derived"].items()),"stream identity")
    require(len((path/"train.csv").read_text("ascii").splitlines())==3001,"training log")
    with np.load(path/"inputs.npz",allow_pickle=False) as inputs:
        for name,x in zip(("train","test"),training.draw(tr,e),strict=True):
            require(np.array_equal(inputs[name],x) and tr.sha(x.tobytes())==meta["record"][name+"_tensor_sha256"],
                    "input archive")
    w=decode_weight((path/"model.npz").read_bytes(),e["shape"])
    require(signature(w)==meta["signature"] and digest(path/"model.npz")==meta["archive"],"matrix identity")
    return w,meta["archive"]


def initial(lib,w,h,path):
    start=perf_counter()
    summary,matrix,labels=cover.generate(lib,w,h)
    built=perf_counter()
    raw=cover.serialize(summary,matrix,labels)
    data=gzip.compress(raw,compresslevel=3,mtime=0)
    write(path/f"rad{h}.gz",data)
    return dict(info=summary,raw=sha256(raw).hexdigest(),bytes=len(data),uncompressed=len(raw),
                generating=built-start,committing=perf_counter()-built)


def review(lib,w,h,path,seal,scalar=False):
    start=perf_counter()
    blob=gzip.decompress((path/f"rad{h}.gz").read_bytes())
    require(sha256(blob).hexdigest()==seal["raw"],"archive drift")
    begin=perf_counter()
    result,ids=verifier.verify(lib,w,h,blob,scalar=scalar,check_examples=True)
    costs={}
    for r in result["witnesses"]:
        for x in product(*r["axes"]):
            require(x not in costs,"not disjoint")
            costs[x]=r["fee"]
    hist=result["hist"]
    require(sum(hist[1:-1])==len(costs) and len(ids)==hist[0] and
            sum(hist)==64**len(w["P"]),"threshold count")
    return dict(data=result,changed=signature(sorted(costs.items())),load_s=begin-start),costs,ids


def evaluate(lib,directlib,w,key,entry,path):
    t0=perf_counter()
    stamped={str(h):initial(lib,w,h,path) for h in RADII}
    put(path/"sealed.json",dict(initial=stamped,weights=signature(w),archive=key,utc=now(),entry=entry))
    seal=read(path/"sealed.json")
    previous={}
    outcome={}
    failure=None
    for h in RADII:
        record,costs,ids=review(lib,w,h,path,seal["initial"][str(h)])
        if failure is None:failure=ids
        else:require(np.array_equal(failure,ids),"unperturbed ID disagreement")
        if not h:require(not costs,"unperturbed sensitivity")
        require(previous.keys()<=costs.keys() and all(costs[x]<=previous[x] for x in previous),
                "sensitivity monotonicity")
        previous=costs
        outcome[str(h)]=record
    put(path/"evidence.json",dict(archive=key,radii=outcome,utc=now(),seal=digest(path/"sealed.json")))
    if directlib is None:
        truth=load_failed(entry["panel"],entry["seed"])
        actual=dict(method="previously sealed audit")
    else:
        actual=direct.scan(directlib,w,strict_only=True)
        truth=actual.pop("failed")
        actual.pop("low")
    require(np.array_equal(truth,failure),"F0 disagreement")
    put(path/"full.json",dict(summary=actual,signature=sha256(truth).hexdigest(),errors=len(truth)))
    mem=psutil.Process().memory_info()
    done=dict(entry=entry,elapsed=perf_counter()-t0,peak=getattr(mem,"peak_wset",mem.rss),closed=now(),
        files={f.name:digest(f) for f in path.iterdir() if f.is_file()})
    put(path/"closed.json",done)


def repeat(lib,w,key,path):
    sealed=read(path/"sealed.json")
    require(sealed["archive"]==key and sealed["weights"]==signature(w),"binding")
    expected=read(path/"evidence.json")["radii"]
    for h in RADII:
        saved=sealed["initial"][str(h)]
        result,costs,ids=review(lib,w,h,path,saved,scalar=(h==1))
        ref=expected[str(h)]
        require(wire(result["data"]["hist"])==wire(ref["data"]["hist"]) and
                result["changed"]==ref["changed"] and sha256(ids).hexdigest()==ref["data"]["id_sha256"] and
                wire(result["data"]["witnesses"])==wire(ref["data"]["witnesses"]),"different readout witness")


def worker(label,n,i,audit):
    psutil.Process().cpu_affinity([[3,12,19,23][i] if label=="extra" else [14,15,18,22][i]])
    plan=verify()
    isnew=label=="extra"
    cases=plan["extra"]["seeds"] if isnew else plan["history"]
    trainer=training.original() if isnew else None
    base=HERE/label
    from contextlib import nullcontext
    with core.build(columns=True,gate=True,standalone=True) as lib,(direct.build() if isnew else nullcontext()) as scanner:
        setup=base/("build"+str(i)+".json")
        if not setup.exists():put(setup,dict(engine=lib.meta,direct=scanner.build_info if isnew else None))
        for entry in cases[i::n]:
            seed=entry["seed"]
            name=entry.get("panel",entry["shape"])
            path=base/name/str(seed)
            closed=path/"closed.json"
            fresh=not closed.is_file()
            if fresh:
                require(not path.exists() and not audit,"unfinished original attempt")
                put(path/"attempt.json",dict(started=now(),lock=digest(LOCK),entry=entry,attempt=1))
            else:
                done=read(closed)
                require(done["entry"]==entry and all(digest(path/f)==key for f,key in done["files"].items()),
                        "changed evidence")
            try:
                if isnew:
                    tr=training.shaped(trainer,entry["shape"])
                    if fresh:train(tr,entry,path)
                    w,key=audit_model(tr,entry,path)
                else:
                    w,key=sc.weights("5-64",seed) if name=="five" else paired.source(name,seed)()
                if fresh:evaluate(lib,scanner,w,key,entry,path)
                elif audit:repeat(lib,w,key,path)
            except Exception:
                if fresh:put(path/"failed.json",dict(utc=now(),reason=traceback.format_exc()))
                raise
            print(entry["shape"],seed,"done",flush=True)
    verify()


def group(label,n,audit):
    plan=verify()
    log=HERE/label/"logs"
    log.mkdir(parents=True,exist_ok=True)
    pending=[]
    for i in range(n):
        f=log/f"{os.getpid()}_{i}.log"
        cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.perturb.study",
             "--scope",label,"--worker",str(i),"--workers",str(n)]
        if audit:cmd.append("--audit")
        with f.open("xb") as output:
            proc=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,
                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        pending.append((proc,f))
    errors=[]
    for proc,f in pending:
        if proc.wait()!=0:errors.append(f.name)
    require(not errors,"check failures "+str(errors))
    rows=plan["extra"]["seeds"] if label=="extra" else plan["history"]
    ids=[digest(HERE/label/r.get("panel",r["shape"])/str(r["seed"])/"closed.json") for r in rows]
    done=HERE/label/"list.json"
    if not done.exists():put(done,ids)
    else:require(read(done)==ids,"ledger drift")
    print(label,len(ids),audit)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--scope",choices=("history","extra"))
    p.add_argument("--worker",type=int)
    p.add_argument("--workers",type=int,choices=range(1,5),default=4)
    v=p.parse_args()
    if v.create:make()
    elif v.scope:
        if v.worker is None:group(v.scope,v.workers,v.audit)
        else:worker(v.scope,v.workers,v.worker,v.audit)
    else:print(len(verify()["history"]))
