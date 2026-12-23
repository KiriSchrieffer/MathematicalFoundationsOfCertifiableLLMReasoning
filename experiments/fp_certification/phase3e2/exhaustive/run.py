"""Run only the pinned historical cohorts. Each worker is single threaded."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
import traceback
import numpy as np
import psutil

from ...phase3c.checker import require, load_official
from ...phase3d2.fresh import external
from ..scale.engine import weights
from . import engine as e, audit
from .calibration import write

BASE = e.HERE.parents[1]
OLD = BASE/"phase3e"
SCALE = BASE/"phase3e2"/"results"/"scale_v1"
OUT = e.HERE/"results"/"v1"
ARCHIVE = "6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac"
CONFIG = "2d96a11c4e71ce9eacf8548ed5505195d1d317cd12b07b7963aa50647f88a56b"
FILES = ["__init__.py","strict.cpp","engine.py","audit.py","calibration.py","run.py",
         "../scale/engine.py","../scale/bench.py","../scale/certificate.py",
         "../../phase3c/arithmetic.py","../../phase3c/checker.py","../../phase3d2/fresh.py"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def raw(path, expected):
    data=Path(path).read_bytes()
    require(sha256(data).hexdigest()==expected,f"input drift {path}")
    return data


def plan():
    seal = json.loads(raw(OLD/"release.json",ARCHIVE))
    knobs = json.loads(raw(BASE/"phase3d2"/"freeze.json",seal["snapshot"]))["config"]["cohorts"]
    design = json.loads(raw(SCALE/"design.json",CONFIG))
    source = {p:e.digest(e.HERE/p) for p in FILES}
    jobs = []
    extra = {}
    for shape,seed,model in design["ordered"]:
        if shape not in ("4-64","5-64"):
            continue
        directory = SCALE/shape/str(seed)
        status = json.loads((directory/"status.json").read_bytes())
        require(status["status"]=="passed","unsealed model")
        summary = json.loads(raw(directory/"audit.json",status["audit"]))
        require(summary["shape"]==shape and summary["seed"]==seed and
                summary["header"]["source"]==model,"wrong scale task")
        record = dict(shape=shape,seed=seed,weight=model,audit=status["audit"],
                      seal=summary["digests"]["seal.json"],
                      samples=summary["digests"]["samples.json"],
                      certificate=summary["digests"]["certificate.gz"])
        extra[f"{shape}-{seed}"] = record
        if shape=="5-64":
            jobs.append(["five",seed])
    require(len(jobs)==10 and len(extra)==20,"scale support")
    for panel in ("official","prospective"):
        jobs.extend([[panel,seed] for seed in knobs[panel]])
    require(len(jobs)==193 and len({tuple(t) for t in jobs})==193,"historical model count")
    return dict(version="exhaustive-v1",sources=source,scale_design=CONFIG,archive=ARCHIVE,
                selection=extra,jobs=jobs,variant=e.VARIANT,strict_only=True,
                extra_low="only the ten archived official scale-v1 4-64 models",
                direct_mpfr="all reachable slots for all 20 archived scale-v1 4-64 and 5-64",
                probes="all archived scale-v1 samples plus deterministic corners and failure witnesses",
                dtype="<u4",thread_count=1,peak_limit=4*2**30)


def persist(path,data):
    with path.open("xb") as stream:
        with gzip.GzipFile(filename="",mode="wb",fileobj=stream,compresslevel=3,mtime=0) as packed:
            np.save(packed,data,allow_pickle=False)
    with gzip.open(path,"rb") as stream:
        read = np.load(stream,allow_pickle=False)
        require(stream.read(1)==b"" and data.dtype==read.dtype and np.array_equal(data,read),"save/reload")
    return dict(sha256=e.digest(path),bytes=path.stat().st_size,raw=sha256(data).hexdigest(),
                shape=list(data.shape),dtype=data.dtype.str)


def context(dll,info,setup):
    global LIB, PLAN, RELEASE
    require(e.digest(Path(dll))==info["binary"],"compiler target changed")
    LIB=e.bind(dll,info)
    PLAN=setup
    RELEASE = json.loads(raw(OLD/"release.json",ARCHIVE))
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def model(job):
    panel,seed = job
    start = perf_counter()
    stamp = utc()
    base = OUT/panel/str(seed)
    base.mkdir(parents=True,exist_ok=False)
    try:
        key = ("5-64-" if panel=="five" else "4-64-")+str(seed)
        selection = PLAN["selection"].get(key) if panel!="prospective" else None
        path = f"results/{panel}/{seed}/"
        def original(name):
            return raw(OLD/path/name, RELEASE["sha256"][path+name])
        if selection is not None:
            parent = SCALE/selection["shape"]/str(seed)
            seal = json.loads(raw(parent/"seal.json",selection["seal"]))
            w,source = weights(selection["shape"],seed)
            require(source==selection["weight"]==seal["header"]["source"],"not the sealed model")
        elif panel=="official":
            w=load_official(seed)
        else:
            original("model.npz")
            w=external(OLD/path/"model.npz")
        signature = sha256(json.dumps(w,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
        if selection is not None:
            require(signature==seal["header"]["weights"],"normalized weights")
        ready = perf_counter()
        cpustart = process_time()
        record = e.scan(LIB,w,strict_only=True)
        cpu_elapsed = process_time()-cpustart
        done = perf_counter()
        ids = record.pop("failed")
        require(record.pop("low") is None,"unexpected auxiliary ID table")
        saved = persist(base/"failed.npy.gz",ids)
        saved_s = perf_counter()-done
        n = len(ids)
        require(ids.dtype==np.uint32 and (not n or (int(ids[-1])<record["domain"] and
                np.all(ids[1:]>ids[:-1]))),"invalid failed IDs")
        record.update(cohort=panel,seed=seed,start=stamp,shape=[len(w["P"]),64,32],weight=signature,
                      failed=n,cpu_s=cpu_elapsed,load_s=ready-start,scan_call_s=done-ready,
                      failed_archive=saved,save_replay_s=saved_s)
        # The reference labels for 4-64, and the group decisions of scale-v1,
        # are opened only after the complete fresh failure set was persisted.
        if panel!="five":
            truth = json.loads(original("truth.json"))
            prior = np.load(BytesIO(original("fail.npy")),allow_pickle=False)
            require(truth["weight_sha256"]==signature and truth["strict"]==record["strict"]
                    and np.array_equal(prior,ids),"K4 historical mismatch")
            record.update(old_F0_exact=True, prior_failed_digest=truth["fail_sha256"],
                          old_seconds=truth["seconds"],old_workers=truth["workers"])
            if selection is not None:
                extra = e.scan(LIB,w,strict_only=False)
                require(np.array_equal(extra["failed"],ids) and np.array_equal(
                    extra["low"],np.load(BytesIO(original("low.npy")),allow_pickle=False)),"low audit")
                record.update(low_count=len(extra["low"]),low_replay_s=extra["elapsed_s"])
                del extra
        sample = []
        if selection is not None:
            extra, hist = audit.groups(w,source,raw(parent/"certificate.gz",selection["certificate"]),
                                       seal,ids)
            record.update(extra)
            record["group_archive"]=persist(base/"histogram.npy.gz",hist)
            del hist
            sample = [a[1] for a in json.loads(raw(parent/"samples.json",selection["samples"]))["rows"]]
        cases=audit.probes(len(w["P"]),ids,sample)
        record["independent"] = audit.numerical(LIB,w,ids,cases,selection is not None)
        memory=psutil.Process().memory_info()
        record.update(peak_bytes=int(getattr(memory,"peak_wset",memory.rss)),end=utc(),
                      job_s=perf_counter()-start)
        require(record["peak_bytes"]<PLAN["peak_limit"],"per-worker peak exceeded")
        write(base/"checked.json",record)
        return dict(cohort=panel,seed=seed,elapsed_s=record["elapsed_s"],checked=e.digest(base/"checked.json"),
                    failed=n,peak=record["peak_bytes"])
    except Exception:
        write(base/"error.json",dict(when=utc(),trace=traceback.format_exc()))
        raise


def run(workers):
    require(1<=workers<=5,"workers")
    design=plan()
    OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/"plan.json",design)
    started=perf_counter()
    machine=dict(python=sys.version,platform=platform.platform(),cpu=os.environ.get("PROCESSOR_IDENTIFIER"),
                 available=psutil.virtual_memory().available,logical=psutil.cpu_count(),
                 hardware=psutil.cpu_count(False),numpy=np.__version__,workers=workers,start=utc())
    with e.build() as lib:
        write(OUT/"build.json",dict(machine=machine,build=lib.build_info))
        require(plan()==design,"before compilation checks")
        queue = iter(design["jobs"])
        pending,rows=set(),[]
        with ProcessPoolExecutor(max_workers=workers,initializer=context,
                initargs=(lib._name,lib.build_info,design)) as pool:
            while True:
                while len(pending)<workers:
                    available=psutil.virtual_memory().available
                    if available<2*2**30 and pending:
                        break
                    require(available>=2**30,"insufficient free memory")
                    job=next(queue,None)
                    if job is None:
                        break
                    pending.add(pool.submit(model,job))
                if not pending:
                    break
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    row=future.result()
                    rows.append(row)
                    print(len(rows),row["cohort"],row["seed"],"F0",round(row["elapsed_s"],3),
                          "failed",row["failed"],"peak",row["peak"],flush=True)
    require(len(rows)==len(design["jobs"]) and plan()==design,"program drift or incomplete")
    write(OUT/"complete.json",dict(plan=e.digest(OUT/"plan.json"),build=e.digest(OUT/"build.json"),
          complete=utc(),wall_s=perf_counter()-started,results=rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    run(args.workers)
