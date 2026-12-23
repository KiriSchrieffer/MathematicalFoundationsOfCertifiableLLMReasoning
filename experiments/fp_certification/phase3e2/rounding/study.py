"""Separate post-main study of conditional numerical decisions on unresolved rectangles."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from collections import Counter
from io import BytesIO
from hashlib import sha256
from time import perf_counter
from itertools import product
from math import prod
import json,argparse,sys
import subprocess
import traceback
import numpy as np
import psutil
from . import verify,enhance,cells
from ..fast import engine as fast,packet
from ..scale import engine as scaling
from ..scripts import paired
from ..scripts.restore import ROOT,digest
from ..exhaustive import engine as oracle
from ..exhaustive.summary import load_failed
from ..trial import config,training
from ..trial.config import read,put,wire,require,signature,write,gzput,gzread
from ..information import supplement

HERE=Path(__file__).resolve().parent
OLD=HERE/"development_v2"
NEW=HERE/"test5"
LOCK=HERE/"registered.json"
SOURCES=["__init__.py","grid.py","transfer.py","stress.py","stress.json","cells.py","zproof.py",
         "polar.py","enhance.py","verify.py","small.json","study.py","report.py","PLAN.md","THEORY.md",
         "CONDITIONAL.md","review/__init__.py","review/product.py","review/product_check.py","review/product.json",
         "review/boost.json","review/polarities.json"]


def streams():
    used={124,125}
    for name in scaling.SHAPES:
        used.update(map(int,scaling.manifest(name)))
    used.update(config.lock.seeds()["prospective"])
    main=read(config.LOCK)["protocol"]
    used.update(x["seed"] for x in main["enrollment"]["ordered"])
    used.update(x["seed"] for x in read(supplement.LOCK)["protocol"]["queue"]["ordered"])
    marks={v for s in used for v in config.seed_streams(s).values()}
    new=[]
    skipped=[]
    seed=72000
    while len(new)<32:
        seed+=1
        names=config.seed_streams(seed)
        if seed in used or len(set(names.values()))!=4 or marks.intersection(names.values()):
            skipped.append(seed)
            continue
        new.append(dict(seed=seed,shape="5-64",derived=names))
        marks.update(names.values())
    return dict(ordered=new,excluded=skipped)


def spec():
    main=read(config.LOCK)["protocol"]
    require(digest(config.LOCK)=="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47" and
       digest(supplement.LOCK)=="c868504e136116a7a58076ddc065501a51182b59b603bd9d19c9cefe437b0325","cohort anchors")
    require(all(digest(ROOT/k)==h for k,h in main["sources"].items()),"baseline sources")
    return dict(version="conditioned-pair-v1",allocation=streams(),main=digest(config.LOCK),
                prior=digest(supplement.LOCK),files={name:digest(HERE/name) for name in SOURCES},
                order=[list(z) for z in enhance.CONFIGS],max_workers=4)


def check():
    doc=read(LOCK)
    require(doc["program"]==spec(),"registered study changed")
    return doc["program"]


def enroll():
    require(not LOCK.exists() and not NEW.exists(),"enrollment already active")
    put(LOCK,dict(utc=config.now(),program=spec()))
    doc=check()
    print(digest(LOCK),len(doc["allocation"]["ordered"]),doc["allocation"]["excluded"])


def train(tr,row,base):
    attempt=base/"start.json"
    require(not base.exists(),"existing training attempt")
    put(attempt,dict(entry=row,lock=digest(LOCK),time=config.now(),settings=training.specification(tr),attempt=1))
    a,b=training.draw(tr,row)
    f=BytesIO()
    np.savez_compressed(f,train=a.astype(np.uint8),test=b.astype(np.uint8))
    write(base/"inputs.npz",f.getvalue())
    record,raw,log=tr.train_one(row["seed"])
    write(base/"model.npz",raw)
    write(base/"steps.csv",log)
    w=config.decode_weight(raw,"5-64")
    put(base/"training.json",dict(**record,archive=sha256(raw).hexdigest(),training=digest(base/"inputs.npz"),
             ledger=digest(base/"steps.csv"),canonical=signature(w),start=digest(attempt),closed=config.now()))
    return verify_training(tr,row,base)


def verify_training(tr,row,base):
    before=read(base/"start.json")
    data=read(base/"training.json")
    require(before["entry"]==row and before["settings"]==training.specification(tr) and
             before["lock"]==digest(LOCK) and data["start"]==digest(base/"start.json"),"training closure")
    require(digest(base/"inputs.npz")==data["training"] and digest(base/"steps.csv")==data["ledger"] and
           len((base/"steps.csv").read_text("ascii").splitlines())==3001,"training payload")
    with np.load(base/"inputs.npz",allow_pickle=False) as source:
        for key,val in zip(("train","test"),training.draw(tr,row),strict=True):
            require(np.array_equal(source[key],val) and
                    data[key+"_tensor_sha256"]==tr.sha(val.tobytes()),"training stream")
    require(all(data[k+"_seed"]==v for k,v in row["derived"].items()),"random stream")
    def loader():
        raw=(base/"model.npz").read_bytes()
        require(sha256(raw).hexdigest()==data["archive"],"model changed")
        w=config.decode_weight(raw,"5-64")
        require(signature(w)==data["canonical"],"normalized weights")
        return w,data["archive"]
    return loader


def claim(lib,loader,base):
    start=perf_counter()
    w,source=loader()
    record,elapsed=verify.replay(lib,w,base)
    put(base/"seal.json",dict(archive=source,weights=record["source"],time=config.now(),
                   ready_s=perf_counter()-start,measurement=elapsed,stats=record["statistics"]))
    return record


def outcome(record,w,failed):
    tic=perf_counter()
    summary=enhance.audit(w,record,failed)
    counter=Counter()
    # A former rule strictly below zero at the stored grid could not
    # have succeeded just by dropping its reporting quantum.
    for group in record["groups"]:
        if not group["fixed"]:continue
        trial=group["votes"]
        require(not trial["prior"] or trial["aggregate0"],"missed included rule")
        require(not trial["aggregate0"] or trial["aggregate16"],"wrong sequence 16")
        require(not trial["aggregate16"] or trial["aggregate31"],"wrong sequence 31")
        if trial["aggregate31"] and not trial["prior"]:
            clear=any((d["old"]["H40"]<0 and d["old"]["N40"]<0 and d["old"]["endpoint"]<=0)
                      for d in group["obligations"])
            counter["strict_prior_failure"]+=int(clear)
            counter["potential_quantum_case"]+=int(not clear)
            counter["axis_options"]+=max(map(len,group["axes"]))
            counter["one_free"]+=int(group["free_axes"]==1)
    summary.update(thresholds=dict(counter),audit_s=perf_counter()-tic)
    return summary


def evaluate(lib,direct,loader,base):
    t0=perf_counter()
    claim_data=claim(lib,loader,base)
    report,model,proof,ids=packet.cycle(lib,loader,base/"sparse.gz",extra=True,extract=packet.materialize)
    put(base/"sparse.json",report)
    full=oracle.scan(direct,model.w,strict_only=True)
    failed=full.pop("failed")
    full.pop("low")
    require(np.array_equal(failed,ids) and report["verified"]["ties"]==full["target_ties"] and
            claim_data["statistics"].get("band",0)==report["verified"]["band"],"short-domain disagreement")
    put(base/"truth.json",dict(full,ids=sha256(failed).hexdigest()))
    audit=outcome(claim_data,model.w,failed)
    put(base/"audit.json",audit)
    mem=psutil.Process().memory_info()
    put(base/"closed.json",dict(files={f.name:digest(f) for f in base.iterdir() if f.is_file()},
            elapsed=perf_counter()-t0,peak_bytes=getattr(mem,"peak_wset",mem.rss),utc=config.now()))


def old(part,n):
    psutil.Process().cpu_affinity([[4,6,8,9][part]])
    frames=[("five",seed) for seed in sorted(map(int,scaling.manifest("5-64")))[:10]]+paired.paths()
    schedule={"programs":{p:digest(HERE/p) for p in SOURCES if p!="report.py"},"rows":[list(x) for x in frames]}
    if part==0 and not (OLD/"plan.json").exists():put(OLD/"plan.json",schedule)
    with fast.build(standalone=True,columns=True,gate=True) as lib:
        for panel,seed in frames[part::n]:
            f=OLD/panel/str(seed)
            if (f/"audit.json").exists():continue
            require(not f.exists(),"incomplete prior case")
            load=(lambda:scaling.weights("5-64",seed)) if panel=="five" else paired.source(panel,seed)
            rec=claim(lib,load,f)
            require(rec["statistics"]==read(HERE/"old_v1"/panel/str(seed)/"checked.json")["census"],"different population")
            result=outcome(rec,load()[0],load_failed(panel,seed))
            put(f/"audit.json",result)
            print(panel,seed,result["counts"].get("aggregate31_extra_groups",0),flush=True)
    require(schedule==read(OLD/"plan.json"),"old version drift")


def new(part,n,audit):
    doc=check()
    psutil.Process().cpu_affinity([[5,7,11,21][part]])
    tr=training.shaped(training.original(),"5-64")
    with fast.build(standalone=True,columns=True,gate=True) as lib,oracle.build() as direct:
        if not audit and not (NEW/f"build_{part}.json").exists():
            put(NEW/f"build_{part}.json",dict(phase=lib.meta,scan=direct.build_info))
        for row in doc["allocation"]["ordered"][part::n]:
            seed=row["seed"]
            base=NEW/str(seed)
            if (base/"closed.json").is_file():
                data=read(base/"closed.json")
                require(all(digest(base/k)==v for k,v in data["files"].items()),"damaged model")
                load=verify_training(tr,row,base)
                w,key=load()
                if audit:
                    sealed=gzread(base/"groups.json.gz")
                    require(wire(verify.strip(sealed))==wire(verify.strip(enhance.generate(lib,w))),"numeric receipt")
                    previous=read(base/"audit.json")
                    again=enhance.audit(w,sealed)
                    require(again["counts"]==previous["counts"] and
                        wire(again["examples"])==wire(previous["examples"]),"member review")
            else:
                require(not audit and not base.exists(),"unclosed attempt")
                try:
                    load=train(tr,row,base)
                    evaluate(lib,direct,load,base)
                except Exception:
                    put(base/"isolated.json",dict(time=config.now(),reason=traceback.format_exc()))
                    raise
            print("checked",seed,flush=True)
    check()


def start(workers,scope,audit):
    require(1<=workers<=4,"worker limit")
    root=(OLD if scope=="development" else NEW)
    if scope=="new":check()
    logs=root/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    pending={}
    for i in range(workers):
        path=logs/(str(os.getpid())+"_"+str(i)+".log")
        args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.rounding.study",
              "--scope",scope,"--worker",str(i),"--workers",str(workers)]
        if audit:args.append("--audit")
        with path.open("xb") as f:
            proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,
                  creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        pending[path]=proc
    errors=[]
    for path,proc in pending.items():
        code=proc.wait()
        if code:errors.append((str(path),code))
    require(not errors,str(errors))
    print(scope,"complete")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    p.add_argument("--scope",choices=("development","new"))
    p.add_argument("--audit",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--worker",type=int)
    options=p.parse_args()
    if options.create:enroll()
    elif options.scope:
        require(1<=options.workers<=4 and (options.worker is None or 0<=options.worker<options.workers),"arguments")
        if options.worker is None:start(options.workers,options.scope,options.audit)
        elif options.scope=="development":old(options.worker,options.workers)
        else:new(options.worker,options.workers,options.audit)
    else:print(check()["allocation"]["excluded"])
