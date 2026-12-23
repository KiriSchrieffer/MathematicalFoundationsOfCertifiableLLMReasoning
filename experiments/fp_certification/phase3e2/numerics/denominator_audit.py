"""Retrospective fixed-h counterfactuals on all 517 historical missed examples.

This script is a truth-side diagnostic after the old certificates were sealed.
Its output cannot enter any new search, forecast or certificate.
"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from itertools import product
import gzip
import json
import csv
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

from ... import preflight as ref
from ...phase3c import arithmetic as fp,checker
from ...phase3e.worker import ROOT,load
from ...phase3d2.experiment import wire
from . import denominator_states as gen,denominator_check as check

HERE=Path(__file__).resolve().parent
SAMPLE=HERE.parents[1]/"phase3e"/"report"/"missed_inputs.csv"
I=fp.ONE
require=checker.require


def associations(h,unordered):
    """All ordered or all permuted binary denominator sums on this *fixed* h."""
    @lru_cache(None)
    def visit(ids):
        if len(ids)==1:
            return {h[ids[0]]}
        sums=set()
        for mask in range(1,1<<len(ids),2):
            if mask+1==1<<len(ids):
                continue
            if not unordered and mask&(mask+1):
                continue
            left=tuple(k for i,k in enumerate(ids) if mask>>i&1)
            right=tuple(k for k in ids if k not in left)
            for a,b in product(visit(left),visit(right)):
                sums.add(fp.rn(a+b))
        return sums
    return visit(tuple(range(len(h))))


def evaluate(w,front,x,entry):
    r,s,v=front
    q=x[-1]
    m=max(x)
    sc=[s[q][i][t] for i,t in enumerate(x)]
    h=tuple(fp.exp_neg(fp.rn(z-max(sc))) for z in sc)
    S=sum(h)
    D=ref.total(h)
    lo,hi=gen.limits(h)
    require(lo<=S<=hi and lo<=D<=hi,"area")
    intervals=gen.candidates(h)
    require(check.verify(h,intervals),"partition")
    ordered=associations(h,False)
    any_order=associations(h,True)
    require(D in ordered and ordered<=any_order,"ordered cases")
    raw=gen.probabilities(h,D)
    tiers=dict(
        exact_sum={gen.probabilities(h,S)},
        rounded_once={gen.probabilities(h,fp.rn(S))},
        ordered={gen.probabilities(h,t) for t in ordered},
        permuted={gen.probabilities(h,t) for t in any_order},
        binary={p for p,z in intervals if check.contains_binary(h,p)},
        continuous={p for p,z in intervals})
    require(raw in tiers["binary"]<=tiers["continuous"] and
            tiers["exact_sum"]<=tiers["continuous"],"base state not represented")

    @lru_cache(None)
    def result(p):
        vals=[row[t] for row,t in zip(v,x,strict=True)]
        products=tuple(tuple(fp.rn(a*y,I) for y in col) for a,col in zip(p,vals))
        z=tuple(ref.total(col) for col in zip(*products))
        y=fp.add(r[q],fp.linear(z,w["O"]))
        out=fp.linear(y,w["U"])
        # Independently re-execute the terminal on the alternate p.
        direct=[ref.dot(p,col) for col in zip(*vals)]
        ry=ref.add(r[q],ref.linear(direct,w["O"]))
        require(list(z)==direct and ry==y and out==ref.linear(ry,w["U"]),"tail discrepancy")
        gap=out[m]-max(out[:m]+out[m+1:])
        return products,z,y,out,gap

    real=result(raw)
    require(real[3]==ref.forward(w,x)==fp.forward(w,x),"base assignment")
    require(F(real[4],I)==F(entry["exact_margin"]) and real[4]>0,"old margin disagreement")
    rows={}
    for key,collection in tiers.items():
        values=[result(p) for p in collection]
        margins=[a[4] for a in values]
        flags={label:int(any(t[i]!=real[i] for t in values)) for i,label in
               enumerate(("products","z","y","logits","gap"))}
        rows[key]=dict(flags,states=len(collection),p=int(any(p!=raw for p in collection)),
                 minimum=min(margins),maximum=max(margins),
                 strict_loss=int(min(margins)<0),tie=int(0 in margins),not_strict=int(min(margins)<=0))
    record=[]
    for vector,d in intervals:
        a,l,b,rgt=check.interval(h,vector)
        record.append(dict(probabilities=list(vector),low=str(a),include_low=l,high=str(b),
                           include_high=rgt,binary=vector in tiers["binary"],gap=result(vector)[4]))
    return dict(x=list(x),input_id=int(entry["input_id"]),target=m,group_size=int(entry["size"]),
                mixed=int(entry["contains_failure"]),h=list(h),left=D,exact=S,once=fp.rn(S),
                true_margin=real[4],ordered=sorted(ordered),permuted=sorted(any_order),
                ordered_outside=any(t<lo or t>hi for t in ordered),
                permuted_outside=any(t<lo or t>hi for t in any_order),
                patterns=rows,partition=record)


def study(job):
    panel,seed,entries=job
    w,sha=load(panel,seed,ROOT/panel/str(seed))
    front=fp.front(w)
    rows=[evaluate(w,front,tuple(int(entry[f"t{i}"]) for i in range(4)),entry) for entry in entries]
    return dict(cohort=panel,seed=seed,source=sha,weight=sha256(wire(w)).hexdigest(),records=rows)


def aggregate(group):
    counts=Counter(inputs=len(group))
    tiers=defaultdict(Counter)
    for row in group:
        counts["denominator_inexact"]+=int(row["left"]!=row["exact"])
        counts["order_effect"]+=int(len(row["ordered"])>1)
        counts["permutation_effect"]+=int(len(row["permuted"])>1)
        counts["ordered_outside"]+=int(row["ordered_outside"])
        counts["permuted_outside"]+=int(row["permuted_outside"])
        for k,v in row["patterns"].items():
            tiers[k].update({name:t for name,t in v.items() if name not in ("minimum","maximum")})
            tiers[k]["max_states"]=max(tiers[k]["max_states"],v["states"])
    return dict(counts=counts,tiers=dict(tiers))


def main():
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(1,2),default=1)
    parser.add_argument("--output",type=Path,default=HERE/"results"/"denominator_states.json.gz")
    args=parser.parse_args()
    require(not args.output.exists(),"new output location required")
    files=[Path(__file__),SAMPLE,*(Path(m.__file__) for m in (gen,check,ref,fp,checker))]
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    entries=defaultdict(list)
    with SAMPLE.open(encoding="utf-8-sig",newline="") as stream:
        for line in csv.DictReader(stream):
            entries[(line["cohort"],int(line["seed"]))].append(line)
    plan=[(a,b,c) for (a,b),c in entries.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        models=[]
        for i,item in enumerate(pool.map(study,plan),1):
            models.append(item)
            if i%10==0:print(i,flush=True)
    total=[r for model in models for r in model["records"]]
    require(len(total)==517 and len({(m["cohort"],m["seed"],r["input_id"]) for m in models
                          for r in m["records"]})==517,"incomplete old sample")
    groups=dict(all=total,mixed=[r for r in total if r["mixed"]],pure=[r for r in total if not r["mixed"]])
    for panel in ("official","prospective"):
        groups[panel]=[r for m in models if m["cohort"]==panel for r in m["records"]]
    summary={name:aggregate(seq) for name,seq in groups.items()}
    require(hashes=={p.name:sha256(p.read_bytes()).hexdigest() for p in files},"source changed")
    report=dict(scope="Historical 517 counterfactuals only. Alternate denominators need not be reachable.",
                unit=I,sources=hashes,summary=summary,models=models)
    with args.output.open("xb") as f:
        f.write(gzip.compress(wire(report),mtime=0))
    print(summary["all"])


if __name__=="__main__":
    main()
