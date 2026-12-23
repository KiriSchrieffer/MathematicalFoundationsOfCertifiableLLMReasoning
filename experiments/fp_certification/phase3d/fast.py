"""Exploratory acceleration. No F0 labels. Compare flat and selective F4 on the same domain."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
import numpy as np

from ..phase3c.checker import require, load_official
from ..phase3c import exhaustive
from . import tables, engine, layout
from .coeff import coefficients
from .domains import SEEDS

HERE=Path(__file__).resolve().parent
PARTS=("in","out","full","refine")


def fast_data(lib,seed):
    """Second exponential path with independent MPFR intervals. No F0 enumeration."""
    start=perf_counter()
    w=load_official(seed)
    c=coefficients(w,tables.BITS)
    scores=c.pop("scores")
    t=perf_counter()
    arrays,checks=exhaustive.tables(lib,w)
    lut=arrays[3]
    rank=np.empty((64,193),np.int64)
    intervals=np.zeros((64,193,193,4),np.int64)
    for q in range(64):
        s=[x for layer in scores[q][:3] for x in layer]+[scores[q][3][q]]
        unique=sorted(set(s))
        index={a:p for p,a in enumerate(unique)}
        rank[q]=[index[a] for a in s]
        for p in range(index[s[-1]],len(unique)):
            row=lut[q,s.index(unique[p])]
            reachable=rank[q]<=p
            require(np.all((row>=0)==reachable) and np.all(row<=1),"unreachable table cell")
            # Each h is a binary32. A power-of-two shift in binary64 is exact here.
            shifted=row[reachable].astype(np.float64)*tables.Q
            intervals[q,p,reachable,0]=np.floor(shifted).astype(np.int64)
            intervals[q,p,reachable,1]=np.ceil(shifted).astype(np.int64)
    di=[]
    for p in (3,3,2,1):
        di.append([((2**24-1)**p*tables.Q)//2**(24*p),
                   -((-(2**24+1)**p*tables.Q)//2**(24*p))])
    di.append([0,-((-2**72*tables.Q)//(2**24-1)**3)])
    c.update(bounds=intervals, rank=rank,real=np.zeros((64,4,64,64),np.int64),delta=np.asarray(di,np.int64))
    for name in ("a","b","C","E"):
        require(c[name].min() >= -128*tables.Q and c[name].max() <= 128*tables.Q,"coefficient bound")
    require(all(0<=c[n].min()<=c[n].max()<=tables.Q for n in ("C","E")), "loss bound")
    return [c[name] for name in tables.NAMES],dict(coeff_s=t-start,exp_s=perf_counter()-t,
                                                    total=perf_counter()-start,**checks)


def trial(lib,data,rows,mode):
    # No F0 or prior group verdict enters the schedule.
    start=perf_counter()
    unresolved=None
    accepted=0
    elapsed=0.
    details={}
    covered={"in":set(),"refine":set()}
    schedule={"flat":["in","refine"],"outer":["in","out","refine"],
              "root":["full","in","out","refine"]}[mode]
    for part in schedule:
        current=rows[part]
        if part in ("in","out") and mode=="root":
            current=[g for g in current if g[:3] in unresolved]
        elif part=="refine" and mode!="flat":
            current=[g for g in current if g[:3] in unresolved]
        pack=engine.packed(current)
        t=perf_counter()
        mat=engine.measure(lib,data,pack,4)
        elapsed+=perf_counter()-t
        ok=engine.minima(mat,pack)>0
        accepted+=int(mat[ok,0].sum())
        details[part]=dict(groups=len(current),branches=int(mat[:,1].sum()),accepted=int(ok.sum()))
        if part in ("full","out"):
            unresolved={g[:3] for g,flag in zip(current,ok,strict=True) if not flag}
            parents={g[:3] for g,flag in zip(current,ok,strict=True) if flag}
            for sub in (("in","refine") if part=="full" else ("refine",)):
                covered[sub].update((g[:3],g[5],g[6]) for g in rows[sub] if g[:3] in parents)
        else:
            covered[part].update((g[:3],g[5],g[6]) for g,flag in zip(current,ok,strict=True) if flag)
    wall=perf_counter()-start
    return dict(accepted=accepted, stages=details, kernel_s=elapsed, wall_s=wall),covered


def run(lib,exp,meta,seed,dest):
    tick=perf_counter()
    rows={p:layout.rows(seed,p) for p in PARTS}
    layout_s=perf_counter()-tick
    data,times=fast_data(exp,seed)
    # Reconstruct each full table and compare every rival, including rejected groups.
    baseline=json.loads((HERE/"results"/f"paired-{seed}.json").read_text("utf8"))
    for part in PARTS:
        pack=engine.packed(rows[part])
        m=engine.measure(lib,data,pack,4)
        require(sha256(m.tobytes()).hexdigest()==baseline["results"][part]["methods"]["F4"]["sha256"],
                "MPFR and integer tables gave different group bounds")
    reference=None
    seen={}
    rng=np.random.default_rng([seed,20261222])
    for cycle in range(6):
        for schedule in rng.permutation(["flat","outer","root"]).tolist():
            record,cover=trial(lib,data,rows,schedule)
            if reference is None:
                reference=cover
            require(cover==reference, "unequal input sets across schedules")
            require(record["accepted"]==baseline["comparison"]["expanded"]["methods"]["F4"]["inputs"],
                    "unequal coverage")
            if cycle:
                seen.setdefault(schedule,[]).append(record)
    stats={}
    for name,records in seen.items():
        s=median(x["wall_s"] for x in records)
        stats[name]=dict(covered=records[0]["accepted"],stages=records[0]["stages"],
                         warm_wall_s=s,warm_kernel_s=median(x["kernel_s"] for x in records),
                         with_setup_estimate_s=layout_s+times["total"]+s, samples_s=[x["wall_s"] for x in records])
    report=dict(seed=seed,matched_all_bounds=True,exact_set_equality=True,build=meta,prep=times,
                layout_s=layout_s, schedules=stats,sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with (dest/f"fast-{seed}.json").open("x",encoding="utf8") as file:
        json.dump(report,file,indent=2)
    print(seed,times,{s:r["warm_wall_s"] for s,r in stats.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=SEEDS)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with engine.compiled() as (lib,_), tempfile.TemporaryDirectory() as directory:
        exp,meta=exhaustive.build(Path(directory))
        try:
            for s in args.seeds:
                run(lib,exp,meta,s,args.out)
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(exp._handle)
