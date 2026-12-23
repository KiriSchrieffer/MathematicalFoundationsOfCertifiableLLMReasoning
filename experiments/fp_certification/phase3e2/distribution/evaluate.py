"""Post-seal set comparisons. No training, candidate selection or family inference."""
from collections import Counter
from hashlib import sha256
import gzip
import json
import argparse
from pathlib import Path
from math import sqrt
from fractions import Fraction
from itertools import permutations,product
import psutil

from .ranks import inclusion,area,overlap,analyze
from ..trial.config import read,OUT,folder,require,digest,wire,write
from ..scripts.restore import ROOT,OLD
from ..scripts.rollup import csv_rows,csv_bytes
from ..scale import chosen

HERE=Path(__file__).resolve().parent


def radius(p,q,d):
    x,y=max(p,q),min(p,q)
    require(0<=x and 0<=y and x+y<=d,"invalid exclusive masses")
    if x==y:return dict(better="equal",threshold=1)
    return dict(better="first" if p>q else "second",threshold=None if y==0 else
                max(sqrt(x/y),d/(d-x+y)),unbounded_if_zero_opposite=not bool(y))


def check():
    cases=0
    for m in range(1,5):
        for n in (1,2,3,4):
            candidates=[]
            for order in permutations(range(m)):
                where={x:j for j,x in enumerate(order)}
                atoms=[max(where[t] for t in x) for x in product(range(m),repeat=n)]
                weights=[sum((1<<j) for j,k in enumerate(atoms) if k==i) for i in range(m)]
                for seq in product((0,1),repeat=m):
                    exact=sum(z for x,z in zip(seq,weights,strict=True) if x)
                    if m>3 and n>=3 and sum(seq)%2:continue
                    candidates.append(((order,seq),exact))
            for first,A in candidates:
                require(area(first,n)==A.bit_count(),"area")
                for second,B in candidates:
                    diff=inclusion(first,second,n)
                    require((diff is None)==(not (A&~B)),"inclusion")
                    require(overlap(first,second,n)==(A&B).bit_count(),"overlap")
                    if diff:
                        S={x:i for i,x in enumerate(first[0])}
                        T={x:i for i,x in enumerate(second[0])}
                        require(first[1][max(S[v] for v in diff)]==1 and
                                second[1][max(T[v] for v in diff)]==0,"counterexample")
                    cases+=1
    # Validate M3 using exact squared fractions and explicit feasibility.
    ratios=0
    for q in range(1,50):
        for p in range(q+1,101-q):
            c=100-p-q
            for k in (Fraction(1),Fraction(6,5),Fraction(3,2),Fraction(7,4),Fraction(2),Fraction(5),Fraction(10)):
                feasible=max(p/k,(100-k*c)/2)<=min(k*q,(100-c/k)/2)
                theorem=k*k*q>=p and k*(100-p+q)>=100
                require(feasible==theorem,"density critical point")
                ratios+=1
    return dict(ordered_pairs=cases,weight_thresholds=ratios)


def historical():
    for name,seed,old in chosen.design()["ordered"]:
        base=chosen.OUT/name/str(seed)
        meta=read(base/"status.json")
        require(meta["passed"] and meta["audit"]==digest(base/"audit.json"),"exploration status")
        require(read(base/"audit.json")["seal"]==digest(base/"seal.json"),"exploration seal")
        yield name,seed,base


def confirmation():
    for done in read(OUT/"measurement.json")["records"]:
        require(done["status"]=="passed","primary study unsuccessful")
        row=done["entry"]
        path=folder(OUT/"proof",row)
        require(digest(path/"audit.json")==done["audit"] and
                read(path/"audit.json")["digests"]["orders/seal.json"]==digest(path/"orders/seal.json"),
                "confirmation status")
        yield row["shape"],row["seed"],path/"orders"


def additional():
    from ..information import supplement
    for seed,key in read(supplement.OUT/"inventory.json"):
        f=supplement.OUT/str(seed)
        require(digest(f/"closed.json")==key,"supplement status")
        yield "4-64",seed,f/"ranks"


def result(mode):
    psutil.Process().cpu_affinity([19])
    jobs=({"public":historical,"confirm":confirmation,"additional":additional})[mode]
    rows=[]
    exposure={}
    samples=[]
    for shape,seed,path in jobs():
        record=read(path/"seal.json")
        rec=analyze(path,record)
        d=rec["data"]
        if mode=="additional":
            require(wire(rec)==wire(read(path/"inclusion.json")["replay"]),"set-level disagreement")
        domain=record["results"]["inputs"]
        out=dict(shape=shape,seed=seed,domain=domain,**{x:d.get(x,0) for x in (
             "initial","best","preserved","added","lost","roots","attainable","improved",
             "strict_preserved","nontrivial","nontrivial_certified","rejected_dominance")})
        rows.append(out)
        if rec["examples"]:samples.append(dict(shape=shape,seed=seed,roots=rec["examples"]))
        print(shape,seed,out["lost"],flush=True)
    for name in sorted(set(r["shape"] for r in rows)):
        batch=[x for x in rows if x["shape"]==name]
        acc={k:sum(x[k] for x in batch) for k in batch[0] if k not in ("shape","seed")}
        exposure[name]=dict(n=len(batch),totals=acc,reversal=radius(acc["added"],acc["lost"],acc["domain"]),
            models_with_loss=sum(x["lost"]>0 for x in batch),models_strictly_saved=sum(
                x["preserved"]>x["initial"] for x in batch))
    if mode=="public":
        old=csv_rows(OLD/"report"/"models.csv")
        vals=[(int(x["split_gain"]),int(x["split_loss"])) for x in old]
    elif mode=="confirm":
        old=csv_rows(OUT/"report"/"4-64.csv")
        vals=[(int(x["cut_gained"]),int(x["cut_lost"])) for x in old]
    else:vals=[]
    if vals:
        p,q=map(sum,zip(*vals))
        r=radius(p,q,64**4*len(vals))
        k=r["threshold"]
        if k is not None:
            r["unchanged_with_equal_model_weights"]=all(x<=64**4*k/(k+1) and y<=64**4/(k+1) for x,y in vals)
        exposure["signal_vs_middle"]=dict(n=len(vals),signal_only=p,middle_only=q,**r)
    return exposure,rows,samples


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--mode",choices=("public","confirm","additional"),required=True)
    args.add_argument("--save",action="store_true")
    opt=args.parse_args()
    data,rows,examples=result(opt.mode)
    if opt.mode=="public":data["algorithm_checks"]=check()
    for name,raw in (("summary.json",wire(data)),("models.csv",csv_bytes(rows)),
                     ("examples.json.gz",gzip.compress(wire(examples),mtime=0))):
        dest=HERE/opt.mode/name
        if opt.save:write(dest,raw)
        else:require(dest.read_bytes()==raw,"analysis drift")
    print({k:v.get("reversal") for k,v in data.items()})
