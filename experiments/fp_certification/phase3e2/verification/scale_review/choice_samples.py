"""Second, exact integer evaluation of the frozen SCALE samples.

Uses preflight arithmetic with memoized front end. No F0 data is used by
search, and no stress sample enters the uniform-frequency denominator.
"""
import json
from collections import Counter
from functools import lru_cache
from time import perf_counter
from .choice_replay import OUT,SCALE,read,require,receipt,plan,wire,save
from .... import preflight as f


def predictor(w):
    k=len(w["P"])
    d=len(w["Q"])
    scale=f.sqrt_int(d)
    @lru_cache(None)
    def r(i,t):return f.add(w["E"][t],w["P"][i])
    @lru_cache(None)
    def q(token):return f.linear(r(k-1,token),w["Q"])
    @lru_cache(None)
    def key(i,t):return f.linear(r(i,t),w["K"])
    @lru_cache(None)
    def val(i,t):return f.linear(r(i,t),w["V"])
    @lru_cache(None)
    def score(token,i,t):
        return f.rn(f.dot(q(token),key(i,t))*f.ONE,scale)
    exp=lru_cache(None)(f.exp_negative)
    def run(tokens):
        scores=[score(tokens[-1],i,t) for i,t in enumerate(tokens)]
        M=max(scores)
        h=[exp(f.rn(t-M)) for t in scores]
        total=f.total(h)
        z=f.linear([f.rn(x*f.ONE,total) for x in h],[val(i,t) for i,t in enumerate(tokens)])
        return f.linear(f.add(r(k-1,tokens[-1]),f.linear(z,w["O"])),w["U"])
    return run


def one(item):
    shape,seed,_=item
    w,seal,_,_=receipt(*item)
    path=SCALE/shape/str(seed)
    res=json.loads(read(path/"audit.json",json.loads(read(path/"status.json"))["audit"]))
    file=res["digests"]["samples.json"]
    trials=json.loads(read(path/"samples.json",file))
    observed=Counter()
    run=predictor(w)
    for group,x,_,_,j,gap in trials["rows"]:
        y=run(x)
        m=max(x)
        other=max((t for t in range(len(y)) if t!=m),key=y.__getitem__)
        require((other,y[m]-y[other])==(j,gap),"independent scalar graph disagrees")
        observed[group]+=1
        if group=="uniform":observed["positive"]+=int(gap>0)
    return dict(shape=shape,seed=seed,weights=seal["header"]["weights"],
                digest=file,n=len(trials["rows"]),counts=dict(observed))


if __name__=="__main__":
    start=perf_counter()
    out=[]
    for i,entry in enumerate(plan()):
        try:out.append(one(entry))
        except Exception as exc:
            with (OUT/"failures.jsonl").open("ab") as f0:f0.write(
                wire(dict(stage="samples",item=entry,error=repr(exc)))+b"\n")
            raise
        print(i+1,entry[:2],round(perf_counter()-start,2),flush=True)
    save(OUT/"second_samples.json",wire(dict(rows=out,all=sum(r["n"] for r in out))))
