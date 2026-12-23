"""Check each new terminal witness from original weight bits and the exact F4.

Phase 3E acceptance trees and historical geometry are held fixed. No action
reads F0 until all additional rectangles and exact lower directions are fixed.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import prod
from pathlib import Path
from collections import Counter
import argparse
import gzip
import json
from time import perf_counter
from .survey import (verify_sources,ARCHIVE,HERE,_read,_hash,_load,_id,DEVELOPMENT)
from .terminal import overlay_saved
from experiments.fp_certification.phase3c.checker import Kernel, require
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3d2.experiment import wire

BASE=HERE/"results"/"retrospective"


def check_rectangle(k,root,axes):
    """No matrix of pairs. Independently replay all axis minima."""
    require(all(set(a)<=set(r) for a,r in zip(axes,root,strict=True)),"non-subset proposal")
    q=axes[3][0]
    m=max(map(max,axes))
    require(len(axes[3])==1 and m==max(map(min,axes)),"query or target")
    scores=[[k.scores[q][i][t] for t in axis] for i,axis in enumerate(axes)]
    M=max(map(max,scores))
    require(max(map(min,scores))==M,"variable maximum")
    factored=[0]*63
    for i,axis in enumerate(axes):
        costs=[]
        for t in axis:
            h=fp.exp_neg(fp.rn(k.scores[q][i][t]-M))
            terms=[h*(a+b) for a,b in zip(k.alpha(q,m)[i],k.beta(m,i,t),strict=True)]
            costs.append(terms)
        lower=[min(col) for col in zip(*costs,strict=True)]
        factored=[x+y for x,y in zip(factored,lower,strict=True)]
    floors=[x>>k.drop for x in factored]
    require(min(floors)>0,"unprojected F4 certificate failed")
    return dict(maximum=M,min_ticks40=min(floors),rival_floors_hash=_hash(wire(floors)))


def historical(job):
    import numpy as np
    from io import BytesIO
    panel,seed=job
    release,_=verify_sources()
    detail=json.loads((BASE/f"{panel}-{seed}.json").read_bytes())
    proof=gzip.decompress((BASE/f"{panel}-{seed}.json.gz").read_bytes())
    require(_hash(proof)==detail["evidence_sha256"],"forecast provenance")
    data=json.loads(proof)
    base=f"results/{panel}/{seed}/"
    raw=gzip.decompress(_read(ARCHIVE/base/"signal.json.gz",release["sha256"][base+"signal.json.gz"]))
    trace=json.loads(raw)
    require(trace["seed"]==seed and trace["model_sha256"]==detail["weight_sha256"],"trace identity")
    tree=trace["records"]
    offered,stats=overlay_saved(tree,data)
    require(stats["new_inputs"]==detail["shadow_audit"]["signal_union_gain"],"geometry count mismatch")
    items=[]
    current=set()
    if offered:
        _,w,_,_=_load(panel,seed,release)
        k=Kernel(w)
        for row,axes in offered:
            evidence=check_rectangle(k,tree[row][2],axes)
            members=sorted(_id(x) for x in product(*axes))
            require(not current.intersection(members) and len(set(members))==len(members),"proposal overlap")
            current.update(members)
            items.append(dict(record=row,axes=axes,positive_members=members,**evidence))
        # No proposal may claim a previously accepted input.
        for record in tree:
            if record[4]:
                require(not any(_id(x) in current for x in product(*record[2])),"old acceptance overlap")
    require(len(current)==stats["new_inputs"],"wrong gain")
    decision_hash=_hash(wire(items))
    # Post-hoc membership audit
    def numbers(name):
        return np.load(BytesIO(_read(ARCHIVE/base/name,release["sha256"][base+name])),allow_pickle=False)
    require(not any(int(n) in current for n in numbers("fail.npy")),"F0 false acceptance")
    stats["new_low"]=sum(int(n) in current for n in numbers("low.npy"))
    stats["false_accepted"]=0
    return dict(panel=panel,seed=seed,stats=stats,decision_hash=decision_hash,rectangles=items)


def run(output,workers):
    release,config=verify_sources()
    jobs=[(panel,seed) for panel in ("official","prospective") for seed in config["config"]["cohorts"][panel]]
    tic=perf_counter()
    sources={n:_hash((HERE/n).read_bytes()) for n in ("postcheck.py","terminal.py","frontier.py")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(historical,jobs))
    require(all(_hash((HERE/n).read_bytes())==sig for n,sig in sources.items()),"source drift")
    result=dict(scope="Retrospective overlay on the frozen, inherited Phase 3E signal-H tree only.",
                elapsed_s=perf_counter()-tic,workers=workers,sources=sources,models=rows,totals={})
    for p in ("official","prospective","all"):
        items=[r for r in rows if r["panel"]==p or p=="all"]
        total=Counter()
        for r in items:
            total.update(r["stats"])
        result["totals"][p]=dict(total,models=len(items),models_improved=sum(int(x["stats"]["new_inputs"]>0) for x in items))
    print(result["totals"],flush=True)
    with output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=HERE/"results"/"postcheck.json")
    ap.add_argument("--workers",type=int,choices=(1,2,3,4),default=1)
    args=ap.parse_args()
    run(args.out,args.workers)
