"""Conservative resource monitor. A closed or failed seed is never replaced."""
from .config import OUT,TRAIN,now,folder,read,put,digest,require,background
from .freeze import verify
import psutil
import subprocess
import sys
import os
import time
import argparse


def proof_plan(doc):
    training=read(OUT/"training_summary.json")
    require([x["entry"] for x in training["records"]]==doc["enrollment"]["ordered"],"training order")
    for rec in training["records"]:
        tr=folder(TRAIN,rec["entry"])/"training.json"
        require(digest(tr)==rec["record"] and read(tr)["status"]==rec["status"],"attempt changed")
    return training["records"]


def run(max_jobs):
    background()
    doc=verify()
    require(1<=max_jobs<=doc["settings"]["process_cap"],"worker cap")
    entries=proof_plan(doc)
    queue=[]
    records={}
    for r in entries:
        row=r["entry"]
        p=folder(OUT/"proof",row)
        if r["status"]!="success":
            records[row["seed"]]=dict(entry=row,status="training_failed",training=r["record"])
            continue
        if (p/"status.json").is_file():
            status=read(p/"status.json")
            require(status["status"]=="passed" and status["entry"]==row and
                    status["audit"]==digest(p/"audit.json"),"isolated or changed model")
            records[row["seed"]]=status
            continue
        require(not (p/"attempt.json").exists(),"prior unfinished attempt")
        queue.append(row)
    live={}
    issue=None
    idle=time.perf_counter()
    total=len(entries)
    while queue or live:
        for path,(row,proc,log,t0) in list(live.items()):
            status=proc.poll()
            elapsed=time.perf_counter()-t0
            reason=None
            if status is None:
                try:
                    procs=[psutil.Process(proc.pid),*psutil.Process(proc.pid).children(recursive=True)]
                    rss=sum(x.memory_info().rss for x in procs)
                except psutil.Error:
                    continue
                if rss<doc["settings"]["memory_bytes"] and elapsed<doc["settings"]["model_s"]:continue
                reason="memory" if rss>=doc["settings"]["memory_bytes"] else "timeout"
                for item in reversed(procs):
                    try:item.terminate()
                    except psutil.Error:pass
                status=proc.wait()
            del live[path]
            log.close()
            ok=(not status and reason is None and elapsed<doc["settings"]["model_s"] and
                (path/"audit.json").is_file())
            if ok:
                result=read(path/"audit.json")
                ok=(result["entry"]==row and not result["dry"] and
                    result["peak_bytes"]<doc["settings"]["memory_bytes"])
            record=dict(status="passed" if ok else "isolated",entry=row,reason=reason,
                        exit=status,seconds=elapsed,utc=now(),log=digest(path/"stdout.log"))
            if ok:record.update(audit=digest(path/"audit.json"))
            else:queue.clear();issue=path
            put(path/"status.json",record)
            records[row["seed"]]=record
            print(len(records),total,row["shape"],row["seed"],record["status"],round(elapsed,1),flush=True)
        if live:idle=time.perf_counter()
        if queue and len(live)<max_jobs and not issue:
            row=queue[0]
            large=row["shape"]=="10-128"
            room=psutil.virtual_memory().available>=doc["settings"]["min_free"]
            if not live and not room:
                require(time.perf_counter()-idle<300,"insufficient memory to admit one worker")
            if room and (not large or len(live)<4):
                queue.pop(0)
                path=folder(OUT/"proof",row)
                path.mkdir(exist_ok=True,parents=True)
                require(not any(path.iterdir()),"prior proof output")
                put(path/"attempt.json",dict(entry=row,attempt=1,utc=now(),
                       training=digest(folder(TRAIN,row)/"training.json")))
                log=(path/"stdout.log").open("xb")
                flags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
                args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.trial.worker",
                      "--seed",str(row["seed"])]
                proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
                live[path]=row,proc,log,time.perf_counter()
        time.sleep(.25)
    require(not issue,f"isolation {issue}")
    verify()
    ordered=[records[r["entry"]["seed"]] for r in entries]
    final=dict(models=len(ordered),passed=sum(r["status"]=="passed" for r in ordered),records=ordered)
    dest=OUT/"measurement.json"
    if dest.exists():require(read(dest)==final,"completion drift")
    else:put(dest,final)
    print("MEASURED",final["passed"],final["models"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    run(p.parse_args().workers)
