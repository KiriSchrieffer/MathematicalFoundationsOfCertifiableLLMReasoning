"""Non-overwriting replay wrapper with explicit child-process output roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from time import perf_counter

import psutil
from . import engine as e, run as primary, reference
from .calibration import write
from ...phase3c.checker import require


def start_main(out, dll, meta, setup):
    primary.OUT=Path(out)
    primary.context(dll,meta,setup)


def start_reference(out, dll, signature):
    reference.OUT=Path(out)
    reference.init(dll,signature)


def replay(which, label, workers):
    require(re.fullmatch("replay_[a-zA-Z0-9_-]+",label) is not None,"new replay name")
    require(1<=workers<=5 and psutil.virtual_memory().available>3*2**30,"resources")
    base=(e.HERE/"results").resolve()
    out=base/label
    require(out.resolve().parent==base and not out.is_symlink(),"output root")
    out.mkdir(exist_ok=False)
    t=perf_counter()
    if which=="reference":
        plan=reference.roster()
        write(out/"plan.json",plan)
        with reference.compile_lib() as (dll,meta):
            write(out/"build.json",meta)
            with ProcessPoolExecutor(max_workers=workers,initializer=start_reference,
                      initargs=(str(out),str(dll),meta["binary"])) as pool:
                records=list(pool.map(reference.compute,plan["jobs"],chunksize=1))
        require(reference.roster()==plan,"reference source changes")
    else:
        plan=primary.plan()
        write(out/"plan.json",plan)
        jobs=plan["jobs"] if which=="primary" else [[panel,seed] for panel,seed in plan["jobs"]
                                                    if panel=="official" and seed==50]
        with e.build() as lib:
            write(out/"build.json",lib.build_info)
            with ProcessPoolExecutor(max_workers=workers,initializer=start_main,
                      initargs=(str(out),lib._name,lib.build_info,plan)) as pool:
                records=list(pool.map(primary.model,jobs,chunksize=1))
        require(primary.plan()==plan,"primary source changes")
        done=json.loads(primary.raw(primary.OUT/"complete.json",reference.BASE))
        originals={(r["cohort"],r["seed"]):r["checked"] for r in done["results"]}
        for panel,seed in jobs:
            path=Path(panel)/str(seed)/"checked.json"
            old=json.loads(primary.raw(primary.OUT/path,originals[panel,seed]))
            new=json.loads((out/path).read_bytes())
            for name in ("weight","strict","failed","target_ties","strict_wrong","groups"):
                require(old.get(name)==new.get(name),f"replay discrepancy on {name}")
            require(old["failed_archive"]["raw"]==new["failed_archive"]["raw"],"raw ID disagreement")
    write(out/"agreement.json",dict(mode=which,records=records,wall_s=perf_counter()-t))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("primary","reference","smoke"))
    parser.add_argument("folder")
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    replay(args.mode,args.folder,args.workers)
