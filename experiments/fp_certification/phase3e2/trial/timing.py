"""Serial blocked comparisons after every search has already been sealed."""
from .config import OUT,folder,now,digest,read,put,learner,require,wire
from .freeze import verify
from ..scripts import paired
from hashlib import sha256
from time import perf_counter
from statistics import median
from pathlib import Path
import os
import psutil


def observations(doc):
    measured=read(OUT/"measurement.json")
    require(measured["models"]==len(doc["enrollment"]["ordered"]),"measurement size")
    for r,x in zip(doc["enrollment"]["ordered"],measured["records"],strict=True):
        require(x["entry"]==r and x["status"] in ("passed","training_failed"),"outstanding evaluation")
        if x["status"]!="passed" or r["shape"] not in ("4-64","5-64"):continue
        p=folder(OUT/"proof",r)
        require(x["audit"]==digest(p/"audit.json") and
                read(p/"audit.json")["seal"]==digest(p/"evidence.json"),"audit binding")
        yield r,read(p/"evidence.json")["sparse"]


def run():
    doc=verify()
    paired.bind_core()
    where=OUT/"timing"
    stamp=now().replace(":","").replace("+","_")
    sub=where/("binary_"+stamp)
    results=[]
    with paired.programs(sub) as (lib,f0,meta):
        for row,expected in observations(doc):
            k=int(row["shape"].split("-")[0])
            seed=row["seed"]
            target=folder(where,row)
            if (target/"closed.json").is_file():
                record=read(target/"closed.json")
                require(record["entry"]==row and record["ids"]==expected["ids"],"reused wrong model")
            else:
                target.mkdir(exist_ok=True,parents=True)
                require(not any(target.iterdir()),"unfinished timing attempt")
                n=doc["settings"]["repeats"][row["shape"]]
                orders=[paired.trial_order(k,seed,j,93) for j in range(n)]
                put(target/"attempt.json",dict(entry=row,orders=orders,stamp=stamp,
                    programs=digest(sub/"build.json"),utc=now()))
                records=[]
                loader=learner(row)
                for j,order in enumerate(orders):
                    t=perf_counter()
                    pair=paired.repeat(lib,f0,loader,target,order,j,expected["identity"])
                    require(pair["ids"]==expected["ids"],"inconsistent complement")
                    require(pair["proof_timing"]["wall"]<doc["settings"]["model_s"] and
                            pair["scan_timing"]["wall"]<doc["settings"]["model_s"],"timing cap")
                    records.append(pair)
                    put(target/f"result{j}.json",pair)
                ratio=[r["proof_timing"]["wall"]/r["scan_timing"]["wall"] for r in records]
                proc=psutil.Process()
                rss=proc.memory_info()
                record=dict(entry=row,stamp=stamp,ids=expected["ids"],n=n,median_ratio=median(ratio),
                       attempt=digest(target/"attempt.json"),utc=now(),batch_peak=int(getattr(rss,"peak_wset",rss.rss)),
                       results=[digest(target/f"result{j}.json") for j in range(n)])
                require(record["batch_peak"]<doc["settings"]["memory_bytes"],"timing peak")
                put(target/"closed.json",record)
            results.append(dict(entry=row,record=digest(target/"closed.json")))
            print(row["shape"],seed,"all matched",record["n"],round(record["median_ratio"],5),flush=True)
    final=where/"complete.json"
    if final.exists():require(read(final)==results,"timings changed")
    else:put(final,results)
    verify()


if __name__=="__main__":run()
