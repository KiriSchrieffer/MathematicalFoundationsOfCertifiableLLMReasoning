"""Small adversarial transcripts, exact allocation, and larger random cross-checks."""
from random import Random
from collections import Counter
from itertools import combinations_with_replacement,product
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from . import weighted as w,weighted_fast as f
from ..pipeline import require,wire,write
import psutil,sys


def enumerate_bounds(roots,s):
    h=len(roots)
    result=[sum(map(sum,roots))]*(h+1)
    for alloc in product(*(range(1,len(x)+1) for x in roots)):
        if sum(alloc)>s:continue
        left=sorted((sum(sorted(r)[:len(r)-n]) for n,r in zip(alloc,roots,strict=True)),reverse=True)
        for e in range(h+1):result[e]=min(result[e],sum(left[:e]))
    return result


def inspect(rows,s,exact,stats):
    h=len(rows)
    weak=w.curve(rows,s)
    quick=f.curve(rows,s)
    require([(m,t) for m,t,z in weak]==quick,"sweep or dual witness")
    slopes=[x-y for (x,t),(y,z) in zip(quick[1:],quick)]
    require(slopes==sorted(slopes,reverse=True) and all(x>=0 for x in slopes),"concavity")
    if exact:
        require(enumerate_bounds(rows,s)==[m for m,t in quick],"finite allocation")
        for e,tup in enumerate(weak):
            require(w.replay(rows,s,e+s-h,*tup),"replay")
            stats["thresholds"]+=1
    return quick


def hidden(rows,s,values,stats):
    """Every choice of marked set; all consistent responses, not just one pivot."""
    h=len(rows)
    costs=[sum(map(sum,rows))]*(sum(map(len,rows))-h+1)
    def enumerate_responses(markers,past):
        def ask(i,ids):
            nonlocal count
            opts=[t for t in ids if markers[i]>>t&1]
            require(opts,"probe in a clean component")
            if count<len(past):k=past[count]
            else:
                k=opts[0]
                branches.extend(past+[x] for x in opts[1:])
                past.append(k)
            count+=1
            return k,len(opts)>1
        count=0
        seq=list(w.anytime(rows,ask))
        stats["traces"]+=1
        for b in range(len(costs)):costs[b]=min(costs[b],seq[min(b,len(seq)-1)])
    for masks in product(*(range(1,1<<len(row)) for row in rows)):
        if sum(x.bit_count() for x in masks)>s:continue
        branches=[[]]
        stats["placements"]+=1
        while branches:enumerate_responses(masks,branches.pop())
    for b,cost in enumerate(costs):
        require(cost==values[min(h,max(0,b+h-s))][0],"wrong worst response")
        stats["verified_budgets"]+=1


def run():
    psutil.Process().cpu_affinity([13])
    rng=Random(207027)
    stats=Counter()
    ledger=sha256()
    for i in range(520):
        h=rng.randint(1,4)
        rows=[[rng.randint(0,11) for _ in range(rng.randint(1,4))] for j in range(h)]
        n=sum(map(len,rows))
        for s in sorted({h,rng.randint(h,n),n}):
            values=inspect(rows,s,True,stats)
            ledger.update(wire([rows,s,values]))
            if n<=8:hidden(rows,s,values,stats)
            stats["small"]+=1
    for i in range(180):
        h=rng.randint(3,18)
        x=1<<rng.choice([0,15,75,150])
        rows=[[rng.randint(0,70)*x+rng.randint(0,1) for _ in range(rng.randint(1,12))] for j in range(h)]
        s=rng.randint(h,sum(map(len,rows))+10)
        values=inspect(rows,s,False,stats)
        ledger.update(wire([rows,s,values]))
        stats["medium"]+=1
    for i in range(3):
        m=1<<(5+i*3)
        vals=[[rng.randrange(1,2**51) for j in range(10)] for _ in range(m)]
        s=3*m
        p=f.curve(vals,s)
        require(p[-1][0]==sum(sum(r) for r in vals)-sum(max(r) for r in vals)
               -sum(sorted([x for r in vals for x in sorted(r)[:-1]],reverse=True)[:s-m]),"saturation")
        for e,ans in enumerate(p):
            if e:require(ans[0]>=p[e-1][0],"budget")
            if e>=2:require(2*p[e-1][0]>=ans[0]+p[e-2][0],"slope")
        stats["large_items"]+=10*m
        ledger.update(wire(p))
    return dict(checks=dict(stats),digest=ledger.hexdigest())


if __name__=="__main__":
    a=Path(__file__).with_name("weighted.json")
    output=run()
    if "--save" in sys.argv:write(a,wire(output))
    else:require(a.read_bytes()==wire(output),"weighted regression")
    print(output)
