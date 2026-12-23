"""Locked historical inputs are consulted for outcome comparison only after the two runs."""
import os
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter
import gc
import json
import psutil

from .. import pipeline as P
from ..scripts.restore import OLD,digest,ROOT
from ..verification.census import history,audit_cells
from ...phase3c.checker import load_official,OLD as GROSS
from ...phase3d2.fresh import external


def source(panel,seed):
    folder=OLD/"results"/panel/str(seed)
    if panel=="official":
        weights=GROSS/"models"/f"4-64-{seed}.npz"
        return lambda:(load_official(seed),digest(weights))
    if panel!="prospective":raise ValueError("unknown queue")
    weights=folder/"model.npz"
    def load():
        record=json.loads((folder/"training.json").read_bytes())
        checksum=digest(weights)
        P.require(record["sha256"]==checksum and record["status"]=="success" and record["attempt"]==1,
                  "wrong archived model")
        return external(weights),checksum
    return load


def audit_old(panel,seed,out,summary):
    seal=json.loads((OLD/"results"/panel/str(seed)/"seal.json").read_bytes())["production"]
    h=summary["header"]
    P.require(seal["weights"]==h["weights"] and seal["archive"]==summary["source"],"weight mismatch")
    P.require(seal["prior"]==h["accepted"] and seal["common"]["initial_sha256"]==h["initial"]
              and seal["common"]["mask_sha256"]==h["mask"],"baseline not identical")
    if summary["name"]!="frontier":
        body=P.load_packet(out)["ledger"]
        body.update(cohort=panel,seed=seed,policy="signal",model_sha256=h["weights"])
        old=seal["policies"]["signal"]
        if P.signature(body)!=old["sha256"]:
            # Schema versions of the frozen worker may omit the panel name.
            body.pop("cohort")
        P.require(P.signature(body)==old["sha256"],"signal ledger differs from frozen output")


def execute(panel,seed,folder,methods):
    tic=perf_counter()
    folder=Path(folder)/panel/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    record={"cohort":panel,"seed":seed,"methods":{}}
    load=source(panel,seed)
    for method in methods:
        output=folder/f"{method}.json.gz"
        if method=="frontier":
            rec,state,packet=P.cold(load,output,method,True)
        else:
            rec=P.cold(load,output,method)
        record["methods"][method]=rec
    # All timing and proof choices have now ended.
    for method,r in record["methods"].items():
        audit_old(panel,seed,folder/f"{method}.json.gz",r)
    if "reference" in methods and "optimized" in methods:
        P.require(record["methods"]["reference"]["raw_sha256"]==
                  record["methods"]["optimized"]["raw_sha256"],"nonidentical computation")
    if "frontier" in methods:
        failed,low,missing=history(panel,seed)
        detail=record["methods"]["frontier"]["verified"]
        record["check"]=audit_cells(load()[0],state,packet,failed,low,detail["claimed"],detail["ceiling"],missing)
        recovery=record["check"]["old_recovery"]
        P.require(len(recovery)==len(missing),"missing eligible rows")
        print(panel,seed,"direct",detail["claimed"],"strict",P.D-len(failed),
              "uncertain",detail["ceiling"]-detail["claimed"],
              "recovered",dict(Counter(v[1] for v in recovery.values())),flush=True)
    record["wall_s"]=perf_counter()-tic
    info=psutil.Process().memory_info()
    record["peak_bytes"]=getattr(info,"peak_wset",info.rss)
    P.write(folder/"audit.json",(json.dumps(record,indent=2)+"\n").encode("ascii"))
    print(panel,seed,{k:round(v["times"]["total"],3) for k,v in record["methods"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("--panel",choices=("official","prospective"),default="official")
    parser.add_argument("--methods",nargs="+",choices=("reference","optimized","frontier"),
                        default=("optimized","frontier"))
    parser.add_argument("--out",type=Path,required=True)
    x=parser.parse_args()
    execute(x.panel,x.seed,x.out,x.methods)
