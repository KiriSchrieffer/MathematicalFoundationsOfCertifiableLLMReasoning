"""Set-level dominance and overlap for existing validated orders. No F0 decisions."""
from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path
from time import perf_counter
from itertools import product
import numpy as np
from ..scale import chosen,choice
from ..pipeline import require,write,wire,signature


def inclusion(first,second,n):
    """Return None for inclusion, otherwise one distinguishing support."""
    old,yes=first
    other,block=second
    index={x:i for i,x in enumerate(other)}
    where=-1
    for a,passed in zip(old,yes,strict=True):
        z=index[a]
        if passed:
            if not block[z]:return (a,)
            if n>=2 and where>z:return (a,other[where])
        if not block[z]:where=max(where,z)
    return None


def area(order,n):
    return sum(i**n-(i-1)**n for i,x in enumerate(order[1],1) if x)


def overlap(one,other,n):
    """Count the common positive words by powers of prefix intersections."""
    A,x=one
    B,y=other
    m=len(A)
    rank={t:i for i,t in enumerate(B)}
    previous=[0]*m
    value=0
    powers=[z**n for z in range(m+1)]
    for i,t in enumerate(A):
        threshold=rank[t]
        if x[i]:
            last=0
            for j in range(threshold,m):
                c=previous[j]
                diff=powers[c+1]-powers[c]
                if y[j]:value+=diff-last
                last=diff
        for j in range(threshold,m):previous[j]+=1
    return value


def one_root(code,m,n,k):
    candidates=[(list(range(m)),code[2]),(code[3],code[4]),(code[5],code[6])]
    masses=[area(z,n) for z in candidates]
    winner=masses.index(max(masses))
    u=[a for a in code[1] if a>0]
    reach=[i+1 for i,x in enumerate(candidates[winner][1]) if x]
    upper=sum(x**n-(x-1)**n for x in u)
    require(masses[winner]<=upper,"invalid caps")
    certified=upper==masses[winner]
    if certified and n>1:require(reach==u,"position equality")
    fail=inclusion(candidates[0],candidates[winner],n)
    if certified:
        require(not fail and all(inclusion(cand,candidates[winner],n) is None for cand in candidates),
                "universal candidate lost a previous input")
    common=masses[0] if fail is None else overlap(candidates[0],candidates[winner],n)
    require((common<masses[0])==bool(fail) and 0<=common<=masses[winner],"intersection")
    if fail is None:retained=winner
    else:
        valid=[i for i,z in enumerate(candidates) if inclusion(candidates[0],z,n) is None]
        retained=max(valid,key=lambda i:masses[i])
    factor=comb(k-1,n)
    return dict(initial=masses[0]*factor,best=masses[winner]*factor,
                added=(masses[winner]-common)*factor,lost=(masses[0]-common)*factor,
                preserved=masses[retained]*factor,uniform_winner=winner,
                attainable=int(certified),improved=int(masses[winner]>masses[0]),
                strict_preserved=int(masses[retained]>masses[0]),counterexample=fail)


def analyze(folder,record):
    k,v,_=record["header"]["shape"]
    totals=Counter()
    sample=[]
    h=sha256()
    for q in range(v):
        a=chosen.row(folder,q,k,v)
        h.update(a)
        for m in range(q,v):
            initial=int(a[m,0,0,2])
            for key in ("initial","best","preserved"):totals[key]+=initial
            if not m:continue
            for n in range(1,k-int(m>q)):
                data=a[m,n,:m,:].T.tolist()
                ans=one_root(data,m,n,k)
                totals["roots"]+=1
                for key,z in ans.items():
                    if key not in ("counterexample","uniform_winner"):totals[key]+=z
                totals["rejected_dominance"]+=int(ans["counterexample"] is not None)
                if ans["counterexample"] and len(sample)<50:
                    sample.append(dict(q=q,m=m,n=n,**ans))
                if n>=2 and 0<sum(x>=0 for x in data[0])<m:
                    totals["nontrivial"]+=1
                    totals["nontrivial_certified"]+=ans["attainable"]
    require(record["content"]==h.hexdigest() and record["results"]["adaptive_full"]==totals["best"] and
            record["results"]["natural_full"]==totals["initial"] and
            totals["best"]==totals["initial"]+totals["added"]-totals["lost"] and
            totals["initial"]<=totals["preserved"]<=totals["best"],"aggregate consistency")
    return dict(data=dict(totals),examples=sample)


def solve(lib,load,path):
    t=perf_counter()
    raw=chosen.solve(lib,load,path)
    write(path/"seal.json",wire(raw))
    check=analyze(path,raw)
    result=dict(replay=check,seconds=perf_counter()-t,commitment=signature(raw))
    write(path/"inclusion.json",wire(result))
    return result


def verify_short(folder,failed):
    # All accepted sets are among these three candidates.
    # No labels are used while computing or selecting those orders.
    for q in range(64):
        part=failed[(failed&63)==q].tolist()
        if not part:continue
        a=chosen.row(folder,q,4,64)
        cache={}
        for x in part:
            prefix=[x>>18,(x>>12)&63,(x>>6)&63]
            m=max([*prefix,q])
            tokens=[t for t in prefix if t<m]
            n=len(tokens)
            if (m,n) not in cache:
                c=a[m,n,:max(m,1),:].T.tolist()
                cache[m,n]=[(None,c[2]),({t:i for i,t in enumerate(c[3])},c[4]),
                              ({t:i for i,t in enumerate(c[5])},c[6])]
            for order,bits in cache[m,n]:
                pos=0 if not n else max(tokens) if order is None else max(order[t] for t in tokens)
                require(bits[pos]==0,"nonpositive member of accepted rank")
    return len(failed)
