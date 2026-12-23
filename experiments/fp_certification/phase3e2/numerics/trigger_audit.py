"""Frozen historical trigger-list ablation; never a prospective evaluation."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
import gzip
import json
import numpy as np

from ...phase3e.worker import ROOT,load,read,frozen
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2.experiment import wire
from ... import preflight as ref
from . import numeric, verify, prefix, signed, dual
from .performance import truncated

HERE=Path(__file__).resolve().parent
I=fp.ONE
CUTS=(0,8,16,24,31)
METHODS=("H","prefix","lattice","box","dual","focus","adaptive","H_prefix","H_dual","H_focused",
         "H_adaptive",*(str(i) for i in CUTS))


def cid(x):
    return ((x[0]*64+x[1])*64+x[2])*64+x[3]


def _pass_num(x):
    return x["accepted"]


def compare(w,rows,jobs):
    """Prepare the bound tables and select claims before consulting labels."""
    gen=numeric.Numeric(w)
    full=numeric.Numeric(w,bound=gen.base,mode="full")
    v=verify.Checker(w,bound=gen.base)
    result=[]
    for i,old in jobs:
        root,layer,axes,b,h,n,t,g=rows[i]
        require(not b and g>=-(1<<32) and t<16, "wrong trigger")
        rivals=[a["rival"] for a in old]
        require(gen.base.prove(axes,rivals)==old,"legacy H mismatch")
        chosen=gen.prove(axes,rivals)
        detail=full.prove(axes,rivals)
        require(v.verify(axes,rivals,chosen) and v.verify(axes,rivals,detail),"witness rejection")
        legacy=all(a["weighted"]>0 for a in old)
        require(legacy==bool(h),"historic decision")
        px=all(a["lattice_cut"]>=0 and max(a["prefix"],a["box"],a["lattice"])>0 for a in detail)
        decision=all(a["accepted"] for a in chosen)
        flags=dict(H=legacy,adaptive=decision,H_adaptive=legacy or decision,H_prefix=legacy or px)
        for name in ("lattice","prefix","box"):
            flags[name]=all(a[name]>0 for a in detail)
        flags["dual"]=all(a["dual"]["weighted"]>0 for a in detail)
        flags["focus"]=all((a.get("focus") or a["dual"])["weighted"]>0 for a in detail)
        flags["H_dual"]=legacy or flags["dual"]
        flags["H_focused"]=legacy or flags["focus"]
        cuts={}
        for k in CUTS:
            cuts[str(k)]=truncated(gen.base,axes,rivals,k)
            flags[str(k)]=min(cuts[str(k)])>0
        require(set(flags)==set(METHODS),"method")
        result.append(dict(index=i,depth=layer,n=n,flags=flags,cuts=cuts,claims=chosen,detail=detail))
    return result,gen.base


def run(job):
    panel,seed=job
    folder=ROOT/panel/str(seed)
    status=read(folder/"complete.json")
    raw=(folder/"signal.json.gz").read_bytes()
    require(sha256(raw).hexdigest()==status["files"]["signal.json.gz"],"signal hash")
    data=json.loads(gzip.decompress(raw))
    rows=data["records"]
    jobs=data["proofs"]
    require([i for i,r in enumerate(rows) if not r[3] and r[7]>=-(1<<32)]==[k for k,e in jobs],
            "changed trigger set")
    metrics={m:Counter() for m in METHODS}
    meta=dict(cohort=panel,seed=seed,selected=len(jobs),visits=sum(rows[i][5] for i,_ in jobs),
              signal_digest=status["files"]["signal.json.gz"],metrics=metrics)
    if not jobs:
        return meta
    w,sha=load(panel,seed,folder)
    require(sha256(wire(w)).hexdigest()==data["model_sha256"],"weight identity")
    claims,bound=compare(w,rows,jobs)
    # The decisions are fixed. F0 enters after this line only.
    failed=folder/"fail.npy"
    require(sha256(failed.read_bytes()).hexdigest()==status["files"]["fail.npy"],"failed digest")
    failure=set(np.load(failed,allow_pickle=False).tolist())
    values={}
    baseline={cid(x) for row in rows if row[3] for x in product(*row[2])}
    owners={m:{} for m in METHODS}
    for record in claims:
        index=record["index"]
        axes=rows[index][2]
        for x in product(*axes):
            t=cid(x)
            if t not in values:
                y=ref.forward(w,x)
                require(y==fp.forward(w,x),"forward mismatch")
                q=x[-1]
                s=[bound.s[q][i][a] for i,a in enumerate(x)]
                D=ref.total([ref.exp_negative(ref.rn(a-max(s))) for a in s])
                values[t]=y,D
                require((t in failure)==(y[max(x)]<=max(y[:max(x)]+y[max(x)+1:])),"F0 status")
            y,D=values[t]
            for j,entry in enumerate(record["detail"]):
                gap=y[max(x)]-y[entry["rival"]]
                limit=(gap*D<<40)//(I**2)
                require(entry["weighted"]<=limit and record["claims"][j]["weighted"]<=limit and
                        all(v[j]<=limit for v in record["cuts"].values()),"overstated weighted bound")
                require(max(entry[k] for k in ("lattice","prefix","box","lower"))*I<=gap<<40,
                        "overstated unweighted bound")
            for method,accepted in record["flags"].items():
                if accepted:
                    require(t not in failure,"coverage violation")
                    owners[method].setdefault(t,(index,rows[index][5]))
        for method,accepted in record["flags"].items():
            if accepted:
                metrics[method]["direct"]+=1
                metrics[method]["direct_multi"]+=int(rows[index][5]>1)
    previous=set(owners["H"])-baseline
    require(read(folder/"assessment.json")["policies"]["signal"]["levels"][-1]["gain"]==len(previous),
            "legacy coverage replay")
    for method,seen in owners.items():
        net=set(seen)-baseline
        change=net-previous
        metrics[method].update(net=len(net),more=len(change),lost=len(previous-net),
                    multi_more=sum(seen[t][1]>1 for t in change),
                    singleton_more=sum(seen[t][1]==1 for t in change),
                    new_multi_cells=len({seen[t][0] for t in change if seen[t][1]>1}))
    meta.update(weight=sha,comparisons=claims,new_ids={str(t):owners["H_adaptive"][t] for t in
        sorted(set(owners["H_adaptive"])-baseline-previous)},distinct=len(values))
    return meta


def main():
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    parser.add_argument("--output",type=Path,default=HERE/"results"/"triggers.json.gz")
    args=parser.parse_args()
    require(not args.output.exists(),"choose a fresh output")
    names=[Path(__file__),Path(__file__).with_name("performance.py"),*(Path(m.__file__) for m in
            (numeric,prefix,verify,dual,signed,fp,ref))]
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in names}
    plan=frozen()
    jobs=[(p,s) for p in ("official","prospective") for s in plan[p]]
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(run,jobs),1):
            results.append(row)
            if i%20==0:
                print(i,flush=True)
    require(hashes=={p.name:sha256(p.read_bytes()).hexdigest() for p in names},"source changed")
    summaries={}
    for label in ("official","prospective","total"):
        subset=[r for r in results if label=="total" or r["cohort"]==label]
        totals={k:sum(r.get(k,0) for r in subset) for k in ("selected","visits","distinct")}
        totals["methods"]={}
        for method in METHODS:
            a=Counter()
            for r in subset:
                a.update(r["metrics"][method])
            totals["methods"][method]=dict(a)
        summaries[label]=totals
    report=dict(scope="Post hoc historical signal trigger list on 183 known models. No new inference claim.",
                sources=hashes,summary=summaries,models=results)
    with args.output.open("xb") as f:
        f.write(gzip.compress(wire(report),mtime=0))
    print(summaries["total"],flush=True)


if __name__=="__main__":
    main()
