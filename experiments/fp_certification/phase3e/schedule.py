"""Bounded concurrent models. Each worker is an isolated, single-threaded process."""
import argparse
import os
from pathlib import Path
from time import perf_counter,sleep
import subprocess
import sys
import psutil

from .worker import ROOT,HERE,stamp,frozen,log,read,lock


def schedule(limit):
    require_record=frozen()
    jobs=[(panel,s) for panel in ("official","prospective") for s in require_record[panel]]
    ROOT.mkdir(exist_ok=True,parents=True)
    if not (ROOT/"batch.json").exists():
        log(ROOT/"batch.json",dict(utc=stamp(),order=jobs,limit=limit,worker=lock.digest(HERE/"worker.py"),
                                   supervisor=lock.digest(Path(__file__)),environment=lock.environment()))
    batch=read(ROOT/"batch.json")
    if batch["worker"]!=lock.digest(HERE/"worker.py") or batch["limit"]!=limit:
        raise ValueError("batch settings changed")
    live={}
    queue=[]
    for panel,seed in jobs:
        p=ROOT/panel/str(seed)
        if (p/"complete.json").exists() or (p/"quarantine.json").exists():
            continue
        if (p/"started.json").exists():
            raise RuntimeError(f"unfinished attempt {p}")
        queue.append((panel,seed))
    successes=0
    while queue or live:
        for p,(proc,file,start,reader) in list(live.items()):
            code=proc.poll()
            if code is None and (p/"sealed.json").exists():
                continue
            if code is None:
                now=perf_counter()
                if (p/"started.json").exists():
                    if reader["begin"] is None:
                        reader["begin"]=read(p/"started.json")["clock"]
                    elapsed=now-reader["begin"]
                else:
                    elapsed=now-start
                try:
                    tree=[psutil.Process(proc.pid),*psutil.Process(proc.pid).children(recursive=True)]
                    mem=sum(x.memory_info().rss for x in tree if x.is_running())
                except psutil.Error:
                    continue
                reader["peak"]=max(reader["peak"],mem)
                if elapsed<300 and mem<4*1024**3:
                    continue
                if not (p/"quarantine.json").exists():
                    log(p/"quarantine.json",dict(utc=stamp(),stage="certification",kind="resource limit",
                                                elapsed=elapsed,peak=reader["peak"]))
                for x in reversed(tree):
                    try:
                        x.terminate()
                    except psutil.Error:
                        pass
                proc.wait()
                code=proc.returncode
            file.close()
            del live[p]
            if code or not (p/"complete.json").exists():
                if not (p/"quarantine.json").exists():
                    log(p/"quarantine.json",dict(utc=stamp(),stage="execution",kind="process exit",exit=code))
                print("ISOLATED",p,code,flush=True)
            else:
                successes+=1
                print("OK",p.parent.name,p.name,successes,flush=True)
            log(p/"resource.json",dict(supervisor_peak_bytes=reader["peak"],exit=code,
                                       elapsed_s=perf_counter()-start,utc=stamp()))
        if queue and len(live)<limit and psutil.virtual_memory().available>3500*1024**2:
            panel,seed=queue[0]
            p=ROOT/panel/str(seed)
            if panel=="prospective" and not (p/"training.json").exists():
                sleep(.3)
                continue
            queue.pop(0)
            p.mkdir(parents=True,exist_ok=True)
            file=(p/"worker.log").open("xb")
            cmd=[sys.executable,"-B","-m","experiments.fp_certification.phase3e.worker",panel,str(seed)]
            proc=subprocess.Popen(cmd,stdout=file,stderr=subprocess.STDOUT,
                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
            live[p]=(proc,file,perf_counter(),dict(begin=None,peak=0))
            print("start",panel,seed,flush=True)
        sleep(.28)
    print("queue complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--limit",type=int,default=18)
    schedule(p.parse_args().limit)
