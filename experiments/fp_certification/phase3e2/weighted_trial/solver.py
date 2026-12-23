"""Restore generic full-symbol or two-child rules on the same S1 templates."""
from functools import lru_cache
from math import prod
from hashlib import sha256
from heapq import heappush,heappop
from struct import Struct
from time import perf_counter
from ..information import weighted,deploy
from ..information.gain_review import prime
from ..pairing import policy
from ..pipeline import require,signature
import numpy as np

ORDER=("Largest","Paired","Volume","Uniform","Weighted")
ACT=Struct("<IBB")


@lru_cache(None)
def action(dims,tag):
    n=prod(dims)
    first,last,flag=prime.move(n,tag)
    i=next(i for i,x in enumerate(dims) if first*x%n==0)
    return first,i,(first*dims[i])//n,flag


def volume(oracle,n,shape):
    available=[]
    serial=0
    residue=n*prod(shape)
    flagged=0
    def add(root,P,tag=False,init=False):
        nonlocal serial,residue
        tests=oracle(root,P)
        size=tuple(map(len,P))
        require(not (tests and init),"origin")
        if tests:residue-=prod(size)
        elif prod(size)>1:
            score,i,amount,flag=action(size,tag)
            heappush(available,(-score,serial,root,P,i,amount,flag,tag))
            serial+=1
    for root in range(n):add(root,tuple(tuple(range(x)) for x in shape),False,True)
    yield residue
    while available:
        _,_,idx,P,i,k,flag,current=heappop(available)
        flagged+=int(current)
        add(idx,P[:i]+(P[i][:k],)+P[i+1:])
        add(idx,P[:i]+(P[i][k:],)+P[i+1:],flag)
        yield residue
    oracle.flagged=flagged


def grid(table,shape,method):
    policy.plan.cache_clear()
    action.cache_clear()
    if method!="Volume":
        rec,blob,curve=policy.run(table,shape,method)
        return dict(rec,flagged=0),blob,curve
    tic=perf_counter()
    t=deploy.Tests(table,False)
    curve=np.fromiter(volume(t,len(table),shape),np.uint32)
    cost=len(curve)-1
    require(t.queries==len(table)+2*cost and len(t.actions)==cost*2,"bills")
    return dict(cuts=cost,rechecks=t.queries,directional_visits=t.work,
        terminal=int(curve[-1]),flagged=t.flagged,seconds=perf_counter()-tic),t.actions.tobytes(),curve


def lines(table,locations,shape,method):
    """The oracle alone can see row obstruction scores."""
    start=perf_counter()
    a,b=shape
    active=[]
    costs=[]
    visited=0
    for idx,rows in enumerate(table):
        minima=[min(right) for j,left,right in rows]
        visited+=b*len(rows)
        for x in range(a):
            visited+=len(rows)
            val=min(left[x]+k for (_,left,_),k in zip(rows,minima,strict=True))
            if val<16:
                active.append((idx,x))
                offset=locations[idx][-1]
                costs.append([1+offset+y for y in range(b)] if method=="Weighted" else [1]*b)
    log=bytearray()
    def reveal(root,symbols):
        nonlocal visited
        idx,x=active[root]
        visited+=len(table[idx])*len(symbols)
        bad=[y for y in symbols if min(left[x]+right[y] for j,left,right in table[idx])<16]
        token=max(bad)
        dirty=len(bad)>1
        log.extend(ACT.pack(root,token,dirty))
        return token,dirty
    gains=np.fromiter(weighted.anytime(costs,reveal),np.int64)
    return dict(cuts=len(gains)-1,initial_rows=len(table)*a,failed_rows=len(active),directional_visits=visited,
           terminal=int(gains[-1]),seconds=perf_counter()-start),bytes(log),gains
