"""One sealed model, with all searches completed before any outcome labels are requested."""
from .config import OUT,TRAIN,ROOT,now,folder,learner,digest,put,read,wire,require,signature,background
from . import oldmath,ranks,checks
from ..heterogeneity import model as predictor
from ..fast import engine as f
from ..scripts import paired
from ..scripts.pilot import source
from ..scale import engine as e
from time import perf_counter,process_time
from pathlib import Path
import argparse
import gc
import psutil
import os
import numpy as np


def sparse_order(seed):
    return np.random.Generator(np.random.PCG64([20261222,79,seed])).permutation(
        ["pair","column","gate"]).tolist()


def sparse(loader,seed,path):
    path.mkdir()
    sealed={}
    failed=None
    for name in sparse_order(seed):
        start=perf_counter()
        with f.build(columns=(name!="pair"),gate=(name=="gate"),standalone=(name!="pair")) as lib:
            report,ids=paired.first_proof(lib,loader,path/f"{name}.gz")
            if failed is None:failed=ids
            else:require(np.array_equal(failed,ids),"ablation sets differ")
            report.update(compile=lib.meta,elapsed_total=perf_counter()-start)
            put(path/(name+".json"),report)
            sealed[name]=report
        gc.collect()
    require(sealed["gate"]["identity"]==sealed["column"]["identity"],"shortcut changed a proof")
    require(len({(r["verified"]["proved"],r["verified"]["ties"]) for r in sealed.values()})==1,
            "ablation counts differ")
    return dict(order=sparse_order(seed),identity=sealed["gate"]["identity"],
                ids=sealed["gate"]["negative_digest"],verified=sealed["gate"]["verified"],
                files={p.name:digest(p) for p in path.iterdir()}),failed


def execute(row,path,loader,prediction,training_digest,dry):
    began=perf_counter()
    cpu=process_time()
    first=now()
    name,seed=row["shape"],row["seed"]
    w,archive=loader()
    identity=signature(w)
    if name=="4-64":
        require(identity==prediction["weights"] and wire(predictor.predict(w))==wire(prediction),
                "prediction must already be sealed before measurement")
    rec=dict(entry=row,training=training_digest,started=first,weights=identity,archive=archive,
             dry=dry,process=os.getpid())
    if prediction is not None:rec.update(prediction=signature(prediction))
    if name=="4-64":
        rec["old"]=oldmath.measure(loader,seed,path/"original")
        gc.collect()
    rec["rank"]=ranks.measure(loader,path)
    gc.collect()
    if name in ("4-64","5-64"):
        rec["sparse"],ids=sparse(loader,seed,path/"sparse")
    rec.update(sealed=now(),through_proof_s=perf_counter()-began)
    put(path/"evidence.json",rec)
    require(read(path/"evidence.json")==rec,"seal readback")
    # Only here are full labels, sample points or per-member references created.
    data=dict(entry=row,weights=identity,archive=archive,seal=digest(path/"evidence.json"),dry=dry)
    failed=None
    if name in ("4-64","5-64"):
        if name=="4-64":
            data["truth"],failed,low=checks.four(w,path,rec["sparse"]["verified"],ids)
            data["methods"]=oldmath.audit(loader,path/"original",rec["old"],failed,low)
        else:
            data["truth"],failed=checks.five(w,path,rec["sparse"]["verified"],ids)
        require(data["truth"]["domain"]==data["truth"]["strict"]+data["truth"]["failed"],
                "wrong denominator")
    data["ranks"]=ranks.audit(loader,seed,path,rec["rank"],failed)
    mem=psutil.Process().memory_info()
    data.update(completed=now(),seconds=perf_counter()-began,cpu=process_time()-cpu,
                peak_bytes=getattr(mem,"peak_wset",mem.rss))
    data["digests"]={f.relative_to(path).as_posix():digest(f) for f in path.rglob("*")
                     if f.is_file() and f.name!="stdout.log"}
    put(path/"audit.json",data)
    print("COMPLETE",name,seed,data["seconds"],data["peak_bytes"],flush=True)


def dry(shape,seed,root):
    place=root/shape/str(seed)
    place.mkdir(parents=True,exist_ok=False)
    if shape=="4-64":
        loader=source("prospective" if 50001<=seed<=50032 else "official",seed)
        p=predictor.predict(loader()[0])
        put(place/"exploration.json",p)
    else:
        loader=lambda:e.weights(shape,seed)
        p=None
    execute(dict(shape=shape,seed=seed),place,loader,p,"historical-dry",True)


def prospective(seed):
    from .freeze import verify
    doc=verify()
    row=next(x for x in doc["enrollment"]["ordered"] if x["seed"]==seed)
    path=folder(OUT/"proof",row)
    meta=read(path/"attempt.json")
    require(meta["entry"]==row and meta["attempt"]==1 and not (path/"evidence.json").exists(),
            "wrong model attempt")
    base=folder(TRAIN,row)
    signed=read(OUT/"training_summary.json")["records"]
    prior=next(x for x in signed if x["entry"]==row)
    require(prior["record"]==digest(base/"training.json") and prior["status"]=="success","invalid training")
    prediction=None
    if row["shape"]=="4-64":
        info=read(base/"training.json")
        require(digest(base/"prediction.json")==info["prediction_sha256"] and
                info["forecast_time"]<=info["ended"]<=meta["utc"],"prediction timestamp or payload")
        prediction=read(base/"prediction.json")
    execute(row,path,learner(row),prediction,prior["record"],False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int)
    parser.add_argument("--dry")
    parser.add_argument("--root",type=Path)
    args=parser.parse_args()
    background()
    if args.dry:
        require(args.root and args.root.resolve().is_relative_to((ROOT/"results").resolve()) and
                not args.root.resolve().is_relative_to(OUT.resolve()),"invalid historical area")
        dry(args.dry,args.seed,args.root)
    else:prospective(args.seed)
