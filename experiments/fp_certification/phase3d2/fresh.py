"""From weight bits to a coverage bound, without consulting research ledgers, labels or F0.

Certificates here are reproducible transcripts. Verification recomputes the entire
decision tree from independently supplied weights, including the common baseline.
"""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import argparse
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path
from time import perf_counter
import json
import gzip

import numpy as np
from ..phase3c.arithmetic import exp_neg
from ..phase3c.checker import load_official, decode, require, validate
from . import cells, experiment, rebuild
from .experiment import wire, peak, ROOT
from .half import Bound


def external(path):
    with np.load(path,allow_pickle=False) as data:
        require(sorted(data.files)==sorted("EPQKVOU"),"model keys")
        w={}
        for key in data.files:
            raw=data[key]
            require(raw.ndim==2 and raw.dtype.str=="<f4","expected little-endian binary32")
            w[key]=[[decode(x) for x in row] for row in raw.view("<u4").tolist()]
    require(validate(w)==(4,64,32),"wrong dimensions")
    return w


def all_cells(roots,scores):
    for i,(g,lo,hi,count,depth,score) in enumerate(roots):
        if depth>=0:
            for _,ax,q,m,M in cells.root_cells([(g,lo,hi,count,depth,score)],scores):
                yield i,ax,q,m,M
        else:
            # A heuristic Cubic candidate may fail F4. Retain its entire domain.
            q,m,n,S,mode,cut,pattern=g
            require((mode,cut,pattern)==(0,-1,-1) and score<=0,"interior fallback")
            mass=0
            for low in combinations(range(3),n):
                axes=[S if r in low else [m] for r in range(3)]+[[q]]
                for ax,M in cells.pivots(axes,scores[q]):
                    mass+=prod(map(len,ax))
                    yield i,ax,q,m,M
            require(mass==count,"lost interior input")


def bundle(roots,c,w):
    start=[]
    unique={}
    for number,axes,q,m,M in all_cells(roots,c["scores"]):
        ids=[[unique.setdefault((q,m,M,i,t),len(unique)) for t in axis]
             for i,axis in enumerate(axes)]
        start.append((number,axes,ids,m))
    if not start:
        a=np.empty((0,64),np.int64)
        return (start,a,a,Bound(w))
    base,signal=cells.edge_table(list(unique),c)
    return (start,base,signal,Bound(w))


def count(rows,prior):
    """Sum over a prefix-free frontier. Do not expand any product in order to count."""
    levels=[]
    position=0
    btotal=htotal=prior
    inherited=[]
    for depth in range(cells.DEPTH+1):
        nxt=[]
        index=mass=0
        while position<len(rows) and rows[position][1]==depth:
            root,d,opts,b,h,n,lower,gate=rows[position]
            require(b<=h and b==int(lower>=cells.THRESHOLD) and n==prod(map(len,opts)), "bad rule")
            credit=(inherited[index//2] if depth else False)
            mass+=n
            btotal+=b*n
            htotal+=int(h and not credit)*n
            if not b and n>1 and depth<cells.DEPTH:
                nxt.append(bool(h or credit))
            position+=1
            index+=1
        require((depth or mass+prior==64**4) and (not depth or index==2*len(inherited)),
                "frontier accounting")
        require(prior<=btotal<=htotal<=64**4,"duplicate credit")
        inherited=nxt
        levels.append([index,mass,btotal,htotal])
    require(position==len(rows),"remaining rows")
    return levels


def build(w):
    exp_neg.cache_clear()
    roots,coeff,stats=rebuild.fresh(w)
    tick=perf_counter()
    inputs=bundle(roots,coeff,w)
    stats["edge_and_half_setup_s"]=perf_counter()-tick
    receipt=dict(weight_sha256=sha256(wire(w)).hexdigest(),root_sha256=sha256(wire(roots)).hexdigest(),
                 mask_sha256=stats["mask_sha256"],initial_sha256=stats["initial_sha256"],
                 prior=stats["certified"],policies={})
    for policy in experiment.POLICIES:
        data,times=experiment.evaluate(*inputs,policy)
        data.update(seed=None,policy=policy,model_sha256=receipt["weight_sha256"])
        levels=count(data["records"],stats["certified"])
        receipt["policies"][policy]=dict(levels=levels,records_sha256=sha256(wire(data)).hexdigest())
        stats[policy]=times
        del data
    return receipt,stats


def run(w):
    start=perf_counter()
    doc,timing=build(w)
    evidence=wire(doc)
    first=perf_counter()
    replay,second=build(w)
    require(wire(replay)==evidence,"fresh replay changed")
    done=perf_counter()
    require(done-start<=300 and peak()<=4*1024**3,"budget exceeded")
    return dict(evidence=doc,first=timing,second=second,peak_bytes=peak(),
                generation_s=first-start,replay_s=done-first,total_s=done-start)


def check_development(receipt,seed):
    # Called only after build and replay have returned. No archived masks or
    # past acceptance bits enter build(). Compare every decision and proof.
    from .forest import leaves
    old=json.loads((ROOT/"results"/f"pilot-{seed}.json").read_bytes())
    doc=receipt["evidence"]
    require(sha256(wire(leaves(seed))).hexdigest()==doc["root_sha256"],"archived leaf mismatch")
    for policy,r in doc["policies"].items():
        data=json.loads(gzip.decompress((ROOT/"results"/f"{policy}-{seed}.json.gz").read_bytes()))
        meta=old["policies"][policy]
        require(sha256(wire(data)).hexdigest()==meta["raw_digest"],"ledger digest")
        data["seed"]=None
        require(sha256(wire(data)).hexdigest()==r["records_sha256"],"decision or claim changed")
        require(r["levels"]==[[row[k] for k in ("groups","inspected","base_total","half_total")]
                               for row in meta["audit"]["levels"]],"counting mismatch")
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed",type=int)
    source.add_argument("--model",type=Path)
    parser.add_argument("--development-check",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),"choose a new output")
    weights=external(args.model) if args.model else load_official(args.seed)
    result=run(weights)
    if args.development_check:
        require(args.seed in experiment.SEEDS,"development only")
        result["development_match"]=check_development(result,args.seed)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2)
    print(result["evidence"]["policies"],result["total_s"],flush=True)
