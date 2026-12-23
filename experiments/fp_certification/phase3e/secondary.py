"""Separate, post-seal verification of historical mechanism controls."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

from pathlib import Path
import json
import time
import traceback
import gc
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import argparse
import numpy as np
import psutil
from .worker import ROOT,HERE,read,log,stamp,EXPECTED,load,frozen,lock,require


def study(job):
    from . import mechanism
    panel,seed=job
    p=ROOT/panel/str(seed)
    out=ROOT/"controls"/panel
    out.mkdir(exist_ok=True,parents=True)
    started=time.perf_counter()
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    try:
        hashes=read(ROOT/"controls"/"sources.json")
        require(all(lock.digest(HERE/name)==h for name,h in hashes.items()),"source digest changed")
        w,archive=load(panel,seed,p)
        common=read(p/"seal.json")["production"]
        require(archive==common["archive"],"changed weights")
        complete=read(p/"complete.json")
        for name in ("fail.npy","low.npy","seal.json"):
            require(lock.digest(p/name)==complete["files"][name],"changed "+name)
        failed,low=[np.load(p/name,allow_pickle=False) for name in ("fail.npy","low.npy")]
        a=mechanism.run(w,common["common"]["mask_sha256"],failed,low_ids=low)
        require(a["weight_sha256"]==common["weights"],"model digest changed")
        require(a["partitions"]["in"]["methods"]["F4"]["inputs"]+
                a["partitions"]["refine"]["methods"]["F4"]["inputs"]+
                sum(layer["accepted"] for layer in common["common"]["levels"])==common["prior"],
                "initial F4 coverage does not reproduce")
        if panel=="official" and seed in (123,17194,1951):
            old=read(HERE.parent/"phase3d"/"results"/f"paired-{seed}.json")
            for part,section in a["partitions"].items():
                for name,rec in section["methods"].items():
                    require(rec["inputs"]==old["comparison"][part]["methods"][name]["inputs"],
                            "development membership discrepancy")
                    if name!="R":
                        require(rec["matrix_sha256"]==old["results"][part]["methods"][name]["sha256"],
                                "development bounds changed")
        m=psutil.Process().memory_info()
        a.update(utc=stamp(),cohort=panel,seed=seed,version=EXPECTED,
                 peak_bytes=getattr(m,"peak_wset",m.rss),status="checked")
        require(a["peak_bytes"]<=4*1024**3 and time.perf_counter()-started<=300,"resource budget")
        log(out/f"{seed}.json",a)
        return panel,seed,"checked",round(time.perf_counter()-started,2)
    except Exception as exc:
        log(out/f"{seed}.isolated.json",dict(cohort=panel,seed=seed,status="isolated",
            reason=str(exc),error=traceback.format_exc()))
        return panel,seed,"isolated",str(exc)
    finally:
        gc.collect()


def main(workers):
    plan=frozen()
    queue=[(p,s) for p in ("official","prospective") for s in plan[p]]
    control=ROOT/"controls"
    control.mkdir(exist_ok=True)
    hashes={s:lock.digest(HERE/s) for s in ("mechanism.py","truth.py","secondary.py")}
    if not (control/"sources.json").exists():
        log(control/"sources.json",hashes)
    require(hashes==read(control/"sources.json"),"control implementation changed")
    live=set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while queue or live:
            while queue and len(live)<workers and psutil.virtual_memory().available>3200*1024**2:
                panel,s=queue[0]
                p=ROOT/panel/str(s)
                if (p/"quarantine.json").exists():
                    queue.pop(0)
                elif not (p/"complete.json").exists():
                    break
                else:
                    queue.pop(0)
                    if not (control/panel/f"{s}.json").exists() and not (control/panel/f"{s}.isolated.json").exists():
                        live.add(pool.submit(study,(panel,s)))
            if live:
                done,live=wait(live,timeout=2,return_when=FIRST_COMPLETED)
                for f in done:
                    print(*f.result(),flush=True)
            elif queue:
                time.sleep(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    main(p.parse_args().workers)
