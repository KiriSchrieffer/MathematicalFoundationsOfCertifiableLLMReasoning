"""Small genuine graphs. First emit proofs, then open a separate small truth oracle."""
from .batch import HERE,PHASE,put
from ..rankcheck.io import need,Weights
from ..rankcheck.native import runtime
from ..rankcheck.bounds import check_base
from ..rankcheck.extensions import check_extension
from ..rankcheck.api import verify
from ..rankcheck.exhibit import Request,allocate
from ..issuer.emit import pack,put as store,Network
from ..issuer.base import tools,Proposal
from ..issuer.refine import optimizer,issue_extensions,Budget
from itertools import permutations,product
from collections import Counter,defaultdict
from pathlib import Path
import tempfile,sys
import numpy as np


def make(k,v,d,kind):
    from ...phase3f1.templates import instance
    if kind=="directed":return instance(3,1)
    if kind=="signed":return instance(5,2)
    W={z:np.zeros(({"P":k,"E":v}.get(z,d),v if z=="U" else d),np.float32) for z in "EPQKVOU"}
    if kind=="tiny":
        W["E"][:,0]=1
        W["U"][0,-1]=2**-60
    return W


def emit(path,save):
    roster={}
    with tools() as shared,optimizer() as opt:
        for name in ("tie","tiny","directed","signed","limit"):
            W=make(4,6,8,"tie") if name=="limit" else make(3,4,16,name)
            raw=pack(W)
            loc=path/name
            store(loc/"model.f32",raw)
            net=Network(raw)
            base=Proposal(net,shared).run(loc/"interval.bnd")
            soft=Proposal(net,shared,soft=True).run(loc/"weaker.bnd")
            modes=["trace","min","sym","all","sufficient"]
            try:
                issue_extensions(base,opt,loc,modes)
                need(name!="limit","unearned limit pass")
            except Budget:
                need(name=="limit" and not list(loc.glob("*.x")),"partial claims")
                modes=[]
            roster[name]=dict(sha=net.raw,lower=base.lower,upper=base.upper,
                         soft_lower=soft.lower,soft_upper=soft.upper,modes=modes)
            for file in loc.iterdir():
                dst=PHASE/"examples"/name/file.name
                need(save or dst.exists(),"missing control")
                store(dst,file.read_bytes())
    return roster


def brute(model):
    k,v=model.k,model.v
    results={}
    for q in range(v):
        rows=np.asarray([(*x,q) for x in product(range(v),repeat=k-1)],np.uint8)
        scores=model.front(q).run(rows)
        domain=defaultdict(list)
        for word,y in zip(rows.tolist(),scores,strict=True):
            m=max(word)
            ok=y[m]>max(z for j,z in enumerate(y) if j!=m)
            lows=[t for t in word[:-1] if t!=m]
            domain[q,m,len(lows)].append((lows,bool(ok)))
        for key,items in domain.items():
            _,m,n=key
            if not n:
                results[key]=[int(items[0][1])]
                continue
            best=[0]*m
            for p in permutations(range(m)):
                tagged=[(max(p.index(a) for a in x),status) for x,status in items]
                for pattern in product([0,1],repeat=m):
                    if any(pattern[r] and not status for r,status in tagged):continue
                    count=sum(pattern[r] for r,_ in tagged)
                    bill=sum(a!=b for a,b in zip(pattern,pattern[1:]))
                    for j in range(bill,m):best[j]=max(best[j],count)
            results[key]=best
    return results


def actual_allocation(values):
    cap=sum(len(a)-1 for a in values.values())
    scores=[0]*(cap+1)
    # Convolve one root at a time in ascending total-cost order.
    for a in values.values():
        scores=[max(t+scores[i-j] for j,t in enumerate(a[:i+1])) for i in range(cap+1)]
    return scores


def test(path,name,expected,rt):
    wt=path/"model.f32"
    a=path/"interval.bnd"
    w=Weights(wt,expected["sha"])
    m,b=check_base(w,a,rt)
    true=brute(m)
    total=actual_allocation(true)
    stats=Counter()
    def oracle(key,L,U,D,raw,proof):
        t=true[key]
        need(len(L)==len(t)==len(U),"budget count")
        for lo,value,hi in zip(L,t,U,strict=True):
            need(D*lo<=value<=D*hi,"counterexample to T1")
            stats["enclosures"]+=1
    check_base(w,a,rt,oracle)
    # Independently convolve arbitrary per-root caps and replay the constructive
    # C3 witness at every rank budget on every small graph.
    for packet in [a,path/"weaker.bnd"]:
        bins=Counter()
        def inspect(key,L,U,D,raw,proof):
            bins[tuple(x*D for x in L),tuple(x*D for x in U)]+=1
            for j in range(len(L)):
                z=Request(key,j)
                z.visit(key,L,U,D,raw,proof)
                need(z.wanted["lower"]==D*L[j],"backtrace")
                stats["backtraces"]+=1
        check_base(w,packet,rt,inspect)
        for j,value in enumerate(total):
            payment=allocate(bins,j)
            need(payment["lower"]<=value<=payment["upper"],"shared budget enclosure")
            stats["sum_enclosures"]+=1
    check_base(w,path/"weaker.bnd",rt,oracle)
    target=[sum(t[min(i,len(t)-1)] for t in true.values()) for i in range(w.v-1)]
    for mode in expected["modes"]:
        ext=path/f"{mode}.x"
        def check(key,row,val,D):
            need([x*D for x in val]==true[key],"nonoptimal rank word")
            stats["root_witnesses"]+=len(val)
        result=check_extension(m,b,ext,mode,check)
        need(result["totals"][-1]==target,"global curve")
    if name in ("tiny","directed"):
        for B in range(len(total)):
            r=verify(wt,a,extension=path/"min.x",requirement="min",expected=w.sha,
                     total=B,backend=rt)
            g=r["shared_cut_budget"]
            need(g["lower"]==total[B]==g["upper"],"sum-cost reduction")
            stats["total_budgets"]+=1
    return dict(**stats,actual_uniform=target,minimum=(
             check_extension(m,b,path/"min.x","min")["totals"][3] if expected["modes"] else None),
             limit_returned=not bool(expected["modes"]))


def run(save):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        roster=emit(path,save)
        with runtime() as rt:
            for name,row in roster.items():
                row.update(test(path/name,name,row,rt))
    detail={}
    for key,row in roster.items():
        detail[key]={a:row.pop(a) for a in ("backtraces","sum_enclosures")}
        detail[key]["sum_exact"]=row.get("total_budgets",0)
        if key!="tiny":row.pop("total_budgets",None)
    put(HERE/"controls.json",roster,save)
    put(HERE/"budget_tests.json",detail,save)
    for k,t in roster.items():print(k,t["minimum"],t["actual_uniform"],t["enclosures"])


if __name__=="__main__":run("--save" in sys.argv)
