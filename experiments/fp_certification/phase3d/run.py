"""Matched 4-64 experiment. Single-threaded integer DP, paired cold replay and warm timings."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import gc
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import psutil

from ..phase3c.checker import require, load_official
from . import engine, layout, tables, analysis, oracle
from .domains import SEEDS, PARTS

HERE = Path(__file__).resolve().parent
ALL = (*PARTS,"refine")
SOURCES = ("compare.cpp","coeff.py","tables.py","layout.py","domains.py","real.py",
           "engine.py","run.py","oracle.py","analysis.py","plan.md","../phase3c/checker.py",
           "../phase3c/arithmetic.py","../phase3c/propose.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes():
    return {p:digest(HERE/p) for p in SOURCES}


def canonical(obj):
    return json.dumps(obj, separators=(",",":"), sort_keys=True).encode("ascii")


def r_signs(seed, part, rows):
    f = f"real-refine-{seed}" if part=="refine" else f"real-{seed}"
    doc = json.loads(gzip.decompress((HERE/"results"/(f+".json.gz")).read_bytes()))
    for name,h in doc["sources"].items():
        require(digest(HERE/name)==h,"changed real baseline source")
    records = rows if part=="refine" else [g[:5] for g in rows]
    stats = doc["stats"][part]
    require(sha256(canonical(records)).hexdigest()==stats["groups_sha256"],"R domain")
    require(sha256(canonical(load_official(seed))).hexdigest()==stats["weight_sha256"],"R model")
    require(not stats["limit"] and not stats["unresolved"],"unresolved R")
    return doc[part]


def peak():
    info = psutil.Process().memory_info()
    return getattr(info,"peak_wset",info.rss)


def run(seed, dest):
    start = perf_counter()
    sources = hashes()
    dest.mkdir(parents=True, exist_ok=True)
    filename = dest/f"paired-{seed}.json"
    npz = dest/f"groups-{seed}.npz"
    if npz.exists() or filename.exists():
        raise FileExistsError("use a new output folder")
    evidence = {}
    results = {}
    source_times = []
    base = {}
    with engine.compiled() as (lib,build):
        for cycle in range(2):
            data, prep = tables.prepare(seed)
            source_times.append(prep)
            print(seed, "tables",cycle,prep,flush=True)
            for part in ALL:
                t = perf_counter()
                rows = layout.rows(seed,part)
                packed = engine.packed(rows)
                layout_s = perf_counter()-t
                if not cycle:
                    base[part] = rows
                    results[part] = dict(layout_sha256=sha256(canonical(rows)).hexdigest(),
                                         layout_s=[], methods={})
                else:
                    require(base[part]==rows, "changed layout")
                rec = results[part]
                rec["layout_s"].append(layout_s)
                matrices = {}
                order = np.random.default_rng([seed,ALL.index(part),cycle]).permutation(4)+1
                for method in order.tolist():
                    name = f"F{method}"
                    t = perf_counter()
                    mat = engine.measure(lib,data,packed,method)
                    floors = engine.minima(mat,packed)
                    payload = floors.astype("<i8",copy=False).tobytes()
                    matrix_hash = sha256(mat.tobytes()).hexdigest()
                    result = rec["methods"].setdefault(name,dict(section_s=[], warm_s=[],sha256=matrix_hash))
                    if not cycle:
                        evidence[part+name] = floors
                    else:
                        require(payload == evidence[part+name].tobytes() and matrix_hash==result["sha256"],
                                "independent cold reconstruction mismatch")
                    result["section_s"].append(perf_counter()-t)
                    matrices[method] = mat
                mat3,mat4 = matrices[3],matrices[4]
                require(all(np.array_equal(m[:,:2],mat3[:,:2]) for m in matrices.values()), "partition mismatch")
                require(np.all(mat4[:,2:]>=mat3[:,2:]), "joint domination failed")
                if not cycle:
                    rec["branches"] = int(mat3[:,1].sum())
                    evidence[part+"pop"] = mat3[:,:2].copy()
                    gap = evidence[part+"F4"]-evidence[part+"F3"]
                    # Both endpoints are downward. A difference > 200 ticks
                    # is well beyond the analytic bound for the two-floor error.
                    rec["tightness"] = dict(groups=len(rows),strictly_tighter=int((gap>0).sum()),
                        beyond_grid_error=int((gap>200).sum()), max_delta_ticks=int(gap.max()),
                        max_index=int(gap.argmax()), median_delta_ticks=float(np.median(gap)),
                        possible_border={f"F{i}":np.flatnonzero(np.abs(evidence[part+f"F{i}"])<=200).tolist()
                                         for i in (3,4)})
                    print(seed,part,[(m,int(mat3[evidence[part+m]>0,0].sum())) for m in ("F1","F2","F3","F4")],flush=True)
                else:
                    rec["oracle"] = oracle.check(data,seed,part,rows,np.stack([matrices[m] for m in range(1,5)]))
                    rng = np.random.default_rng([seed,ALL.index(part),20261222])
                    for repeat in range(6):
                        for method in (rng.permutation(4)+1).tolist():
                            t = perf_counter()
                            trial = engine.measure(lib,data,packed,method)
                            elapsed = perf_counter()-t
                            require(np.array_equal(trial,matrices[method]),"repeat mismatch")
                            if repeat:
                                rec["methods"][f"F{method}"]["warm_s"].append(elapsed)
                del matrices
            del data
            gc.collect()
    before = perf_counter()
    np.savez_compressed(npz,**evidence)
    with np.load(npz, allow_pickle=False) as f:
        require(all(np.array_equal(f[k],v) for k,v in evidence.items()),"archive mismatch")
    io_s = perf_counter()-before
    # The common tables are always charged in full even if the method reads a subset.
    # Wall time per paired proof includes two table constructions and two source reads.
    outcomes = {}
    for part in ALL:
        rec = results[part]
        flags = {"R":r_signs(seed,part,base[part])}
        for name,r in rec["methods"].items():
            r["paired_s"] = (sum(b["total"] for b in source_times)+sum(rec["layout_s"])
                              +sum(r["section_s"])+io_s)
            r["warm_median_s"] = median(r["warm_s"])
            require(r["paired_s"]<=300, "300 s budget exceeded, do not publish")
            flags[name]=(evidence[part+name]>0).astype(int)
        outcomes[part] = base[part],flags
    census = analysis.analyse(seed,outcomes)
    require(census["refine"]["omitted_inputs"]==0,"incomplete refinement")
    require(peak()<=4*1024**3,"memory budget exceeded, do not publish")
    require(sources==hashes(),"source changed")
    report = dict(seed=seed,sources=sources,compiler=build,python=platform.python_version(),
                  numpy=np.__version__, common=source_times, archive_s=io_s,peak_bytes=peak(),
                  budget_per_model_method_partition_s=300, memory_limit_bytes=4*1024**3,
                  npz_sha256=digest(npz),results=results,comparison=census,total_wall_s=perf_counter()-start)
    with filename.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(seed,"success",filename,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    run(args.seed,args.out)
