"""Point-level possible-world audit, independent of both rank DPs.

Bit 1 in a truth table means a NONPOSITIVE concrete input. A question
reveals the true status of exactly one point. Every allowed completion
is listed, rather than inferred from the two extreme completions.
"""
from itertools import permutations,product
from functools import lru_cache
from collections import Counter
from .base import receipt,need
import sys


def parts(x):
    while x:
        i=x&-x
        yield i
        x-=i


def sub(x):
    y=x
    while True:
        yield y
        if not y:break
        y=(y-1)&x


def root(m,n,positions):
    points=[(p,word) for p in range(positions) for word in product(range(m),repeat=n)]
    bytype={}
    for i,(_,w) in enumerate(points):
        typ=sum(1<<a for a in set(w))
        bytype[typ]=bytype.get(typ,0)|(1<<i)
    language={}
    for perm in permutations(range(m)):
        groups=[0]*m
        for i,(_,w) in enumerate(points):groups[max(perm.index(v) for v in w)]|=1<<i
        for z in product([0,1],repeat=m):
            b=sum(i!=j for i,j in zip(z,z[1:]))
            A=sum(t for t,v in zip(groups,z,strict=True) if v)
            language[A]=min(language.get(A,m),b)
    return bytype,language,len(points)


def audit(m,n,positions,examples):
    types,rules,N=root(m,n,positions)
    V=(1<<N)-1
    truth=[]
    for t in range(V+1):
        scores=[0]*m
        for A,k in rules.items():
            if not A&t:scores[k]=max(scores[k],A.bit_count())
        truth.append(tuple(max(scores[:b+1]) for b in range(m)))
    count=Counter()
    # Uniformity of a subcube is assessed by checking every completion.
    @lru_cache(None)
    def constant(known_bad,free):
        count["distinct_knowledge_states"]+=1
        return len({truth[known_bad|a] for a in sub(free)})==1
    # Optimal worst-case number of adaptive questions, generally different from a certificate.
    @lru_cache(None)
    def minimax(bad,free):
        if constant(bad,free):return 0
        return 1+min(max(minimax(bad,free^x),minimax(bad|x,free^x)) for x in parts(free))
    for t in range(V+1):
        costs=[0]*(V+1)
        for f in range(V+1):
            count["labelled_worlds"]+=1
            bad=t&~f
            z=constant(bad,f)
            need(z==(truth[bad]==truth[bad|f]),"incorrect exact stopping")
            if not z:costs[f]=1+min(costs[f^x] for x in parts(f))
            value=costs[f]
            count["minimum_points_total"]+=value
            used=0
            # Necessary information via intervention on one uncertain support.
            neg=[]
            pos=[]
            for typ,P in types.items():
                if P&bad or not (P&f):continue
                if P&t:
                    neg.append(P&t&f)
                    if truth[t&~P]!=truth[t]:used+=1
                else:
                    pos.append(P&f)
                    if truth[t|P]!=truth[t]:used+=(P&f).bit_count()
            # Compute both one-sided minima independently at the support level.
            negcost=min(mask.bit_count() for mask in range(1<<len(neg))
                       if truth[bad|sum(neg[i] for i in range(len(neg)) if mask>>i&1)]==truth[t])
            poscost=min(a.bit_count() for a in (
                    sum(pos[i] for i in range(len(pos)) if mask>>i&1) for mask in range(1<<len(pos)))
                       if truth[(bad|f)&~a]==truth[t])
            need(used<=value==negcost+poscost<=minimax(bad,f),"P2 cost decomposition")
            trace=dict(m=m,n=n,positions=positions,actual_bad=t,unrevealed=f,values=truth[t],
                       sensitivity=used,offline=value,adaptive_worst=minimax(bad,f))
            if value<minimax(bad,f):
                count["offline_below_worst_search"]+=1
                examples.setdefault("search",trace)
            if value>used:
                count["sensitivity_not_tight"]+=1
                examples.setdefault("sensitivity",trace)
            if value and (not z):
                # Starting from a full transcript, try dropping each known tag.
                left=0
                for x in parts(f):
                    if constant(t&~(left|x),left|x):left|=x
                kept=f^left
                need(kept.bit_count()>=value and constant(t&~left,left),"pruning")
                if kept.bit_count()>value:
                    count["irredundant_not_minimum"]+=1
                    examples.setdefault("pruning",dict(**trace,greedy=kept,
                       optimal=next(f^s for s in sub(f) if (f^s).bit_count()==value and constant(t&~s,s))))
    return dict(m=m,n=n,positions=positions,members=N,metrics=dict(count),
                all_unknown_cost=minimax(0,V))


def run(save):
    witnesses={}
    results=[]
    for m,n,d in ((1,1,1),(2,1,1),(2,2,1),(3,1,2),(2,3,1),(2,2,2),(3,2,1)):
        results.append(audit(m,n,d,witnesses))
    totals=sum((Counter(x["metrics"]) for x in results),Counter())
    need(len(witnesses)==3,"find all advertised counterexamples")
    obj=dict(summary=dict(totals),panels=results,examples=witnesses)
    receipt("information.json",obj,save)
    print(totals,witnesses)


if __name__=="__main__":run("--save" in sys.argv)
